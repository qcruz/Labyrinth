"""
Test three activation speedup strategies independently.
Measures time cost and TextPred accuracy for each.

1. Pre-computed sparse sampling (no iteration over full neighbor set)
2. Activation caching (reuse if context unchanged)
3. Lazy activation (only activate when compact state is requested)

~5 min runtime.
"""

import os
import sys
import time
import math
import random as _random
import torch
import torch.nn.functional as F
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.training.checkpoint import load_checkpoint
from src.environments.text_prediction import TextPredictionEnv


def log(msg):
    print(msg, flush=True)


# ── Baseline measurement ──

def eval_textpred(wm, an, n_eps=10, label=""):
    """Run TextPred episodes, return avg step time and accuracy."""
    env = TextPredictionEnv(difficulty=1)
    env.set_tools(wm, an=an)

    step_times = []
    correct = total = 0
    for ep in range(n_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            t0 = time.perf_counter()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()
            step_times.append(time.perf_counter() - t0)
            obs, reward, done, info = env.step(action)
            if "content_selected" in info:
                total += 1
                if info.get("correct"):
                    correct += 1

    acc = correct / max(total, 1)
    avg_ms = sum(step_times) / len(step_times) * 1000
    total_s = sum(step_times)
    log(f"  {label:>25s}: {avg_ms:.2f}ms/step  acc={acc:.0%}  "
        f"({len(step_times)} steps, {total_s:.1f}s total)")
    return avg_ms, acc


# ── Optimization 1: Pre-computed sparse sampling ──

def patch_precomputed_sampling(wm):
    """Replace _get_top_neighbors with pre-computed random sampling.

    Instead of iterating all N neighbors and computing exp/random for each,
    calculate how many would pass the thinning, then randomly sample that
    many from the remaining neighbors.
    """
    original_fn = wm._get_top_neighbors.__func__

    def _get_top_neighbors_fast(self, node_id, full=False):
        nb_ids = self._neighbors.get(node_id, set())
        n_neighbors = len(nb_ids)
        neighbors = []

        if full or n_neighbors <= self._nb_thin_threshold:
            # Small neighbor set — evaluate all
            for nb_id in nb_ids:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))
        else:
            threshold = self._nb_thin_threshold
            scale = self._nb_thin_scale
            remainder = n_neighbors - threshold

            # Expected number that would pass thinning:
            # sum(exp(-(i)/scale) for i in range(1, remainder+1))
            # ≈ scale * (1 - exp(-remainder/scale))
            n_sample = int(scale * (1.0 - math.exp(-remainder / scale)))
            n_sample = max(n_sample, 10)  # floor

            # Convert to list for indexing
            nb_list = list(nb_ids)

            # First `threshold` neighbors: evaluate all
            for nb_id in nb_list[:threshold]:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))

            # Remaining: random sample of n_sample
            if remainder > n_sample:
                sampled = _random.sample(nb_list[threshold:], n_sample)
            else:
                sampled = nb_list[threshold:]
            for nb_id in sampled:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))

        neighbors.sort(key=lambda x: -x[1])
        return neighbors[:self.top_k_neighbors]

    import types
    wm._get_top_neighbors = types.MethodType(_get_top_neighbors_fast, wm)
    return original_fn


def unpatch(wm, original_fn):
    import types
    wm._get_top_neighbors = types.MethodType(original_fn, wm)


# ── Optimization 2: Activation caching ──

def patch_activation_cache(wm):
    """Cache activation results — reuse if same token IDs are observed."""
    original_activate = wm.activate.__func__
    original_observe = wm.observe_tokens.__func__
    wm._activation_cache_key = None

    def observe_tokens_cached(self, tokens, read_only=False):
        if not read_only:
            self.observe_sequence(tokens)
        token_ids = tuple(self.vocab[t] for t in tokens if t in self.vocab)

        # Only re-activate if token IDs changed
        if token_ids != self._activation_cache_key:
            self._activation_cache_key = token_ids
            self.activate(list(token_ids))

    def reset_memory_cached(self):
        if self._session_start_seq is not None:
            self.end_session()
        self._activated_ids = []
        self._activation_scores = {}
        self._activation_cache_key = None

    import types
    wm.observe_tokens = types.MethodType(observe_tokens_cached, wm)
    original_reset = wm.reset_memory.__func__
    wm.reset_memory = types.MethodType(reset_memory_cached, wm)
    return original_observe, original_activate, original_reset


def unpatch_cache(wm, originals):
    import types
    original_observe, original_activate, original_reset = originals
    wm.observe_tokens = types.MethodType(original_observe, wm)
    wm.reset_memory = types.MethodType(original_reset, wm)
    if hasattr(wm, '_activation_cache_key'):
        del wm._activation_cache_key


# ── Optimization 3: Lazy activation ──

def patch_lazy_activation(wm):
    """Defer activation until compact state is actually requested.

    observe_tokens just records the token IDs. activate() runs
    only when get_compact_state_structured is called.
    """
    original_observe = wm.observe_tokens.__func__
    original_compact = wm.get_compact_state_structured.__func__
    wm._pending_token_ids = None
    wm._lazy_activated = False

    def observe_tokens_lazy(self, tokens, read_only=False):
        if not read_only:
            self.observe_sequence(tokens)
        token_ids = [self.vocab[t] for t in tokens if t in self.vocab]
        # Just store — don't activate yet
        self._pending_token_ids = token_ids
        self._lazy_activated = False

    def get_compact_state_lazy(self, option_tokens=None, context_tokens=None):
        # Activate now if needed
        if not self._lazy_activated and self._pending_token_ids is not None:
            self.activate(self._pending_token_ids)
            self._lazy_activated = True
            self._pending_token_ids = None
        return original_compact(self, option_tokens, context_tokens)

    def reset_memory_lazy(self):
        if self._session_start_seq is not None:
            self.end_session()
        self._activated_ids = []
        self._activation_scores = {}
        self._pending_token_ids = None
        self._lazy_activated = False

    import types
    wm.observe_tokens = types.MethodType(observe_tokens_lazy, wm)
    wm.get_compact_state_structured = types.MethodType(get_compact_state_lazy, wm)
    original_reset = wm.reset_memory.__func__
    wm.reset_memory = types.MethodType(reset_memory_lazy, wm)
    return original_observe, original_compact, original_reset


def unpatch_lazy(wm, originals):
    import types
    original_observe, original_compact, original_reset = originals
    wm.observe_tokens = types.MethodType(original_observe, wm)
    wm.get_compact_state_structured = types.MethodType(original_compact, wm)
    wm.reset_memory = types.MethodType(original_reset, wm)
    for attr in ('_pending_token_ids', '_lazy_activated'):
        if hasattr(wm, attr):
            delattr(wm, attr)


# ── Combined: all three ──

def patch_all(wm):
    """Apply all three optimizations together."""
    orig_neighbors = patch_precomputed_sampling(wm)
    # Cache + lazy combined: cache checks token IDs, lazy defers activation
    wm._activation_cache_key = None
    wm._pending_token_ids = None
    wm._lazy_activated = False

    original_observe = wm.observe_tokens.__func__
    original_compact = wm.get_compact_state_structured.__func__
    original_reset = wm.reset_memory.__func__

    def observe_tokens_all(self, tokens, read_only=False):
        if not read_only:
            self.observe_sequence(tokens)
        token_ids = tuple(self.vocab[t] for t in tokens if t in self.vocab)
        if token_ids != self._activation_cache_key:
            self._pending_token_ids = token_ids
            self._lazy_activated = False
        # else: cache hit, no work needed

    def get_compact_state_all(self, option_tokens=None, context_tokens=None):
        if not self._lazy_activated and self._pending_token_ids is not None:
            self._activation_cache_key = self._pending_token_ids
            self.activate(list(self._pending_token_ids))
            self._lazy_activated = True
            self._pending_token_ids = None
        return original_compact(self, option_tokens, context_tokens)

    def reset_memory_all(self):
        if self._session_start_seq is not None:
            self.end_session()
        self._activated_ids = []
        self._activation_scores = {}
        self._activation_cache_key = None
        self._pending_token_ids = None
        self._lazy_activated = False

    import types
    wm.observe_tokens = types.MethodType(observe_tokens_all, wm)
    wm.get_compact_state_structured = types.MethodType(get_compact_state_all, wm)
    wm.reset_memory = types.MethodType(reset_memory_all, wm)
    return orig_neighbors, original_observe, original_compact, original_reset


def unpatch_all(wm, originals):
    import types
    orig_neighbors, original_observe, original_compact, original_reset = originals
    unpatch(wm, orig_neighbors)
    wm.observe_tokens = types.MethodType(original_observe, wm)
    wm.get_compact_state_structured = types.MethodType(original_compact, wm)
    wm.reset_memory = types.MethodType(original_reset, wm)
    for attr in ('_activation_cache_key', '_pending_token_ids', '_lazy_activated'):
        if hasattr(wm, attr):
            delattr(wm, attr)


def main():
    log("=" * 65)
    log("  ACTIVATION SPEEDUP TEST — TextPred at 45K WM")
    log("=" * 65)

    _random.seed(42); torch.manual_seed(42)

    # Load
    log("\nLoading checkpoint + leading WM...")
    result = load_checkpoint("checkpoints/leading_model.pt")
    an = result["an"]; an.eval()
    state = torch.load("checkpoints/leading_wm.pt", weights_only=False, map_location="cpu")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.load_state_dict(state["world_model"])
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    N_EPS = 10

    # ── Baseline ──
    log(f"\n{'─' * 65}")
    log(f"  BASELINE ({N_EPS} eps)")
    log(f"{'─' * 65}")
    base_ms, base_acc = eval_textpred(wm, an, N_EPS, "Baseline")

    # ── 1. Pre-computed sparse sampling ──
    log(f"\n{'─' * 65}")
    log(f"  OPT 1: Pre-computed sparse sampling")
    log(f"{'─' * 65}")
    orig = patch_precomputed_sampling(wm)
    opt1_ms, opt1_acc = eval_textpred(wm, an, N_EPS, "Sparse sampling")
    unpatch(wm, orig)

    # ── 2. Activation caching ──
    log(f"\n{'─' * 65}")
    log(f"  OPT 2: Activation caching")
    log(f"{'─' * 65}")
    origs = patch_activation_cache(wm)
    opt2_ms, opt2_acc = eval_textpred(wm, an, N_EPS, "Activation cache")
    unpatch_cache(wm, origs)

    # ── 3. Lazy activation ──
    log(f"\n{'─' * 65}")
    log(f"  OPT 3: Lazy activation")
    log(f"{'─' * 65}")
    origs = patch_lazy_activation(wm)
    opt3_ms, opt3_acc = eval_textpred(wm, an, N_EPS, "Lazy activation")
    unpatch_lazy(wm, origs)

    # ── Combined ──
    log(f"\n{'─' * 65}")
    log(f"  ALL THREE COMBINED")
    log(f"{'─' * 65}")
    origs = patch_all(wm)
    comb_ms, comb_acc = eval_textpred(wm, an, N_EPS, "All combined")
    unpatch_all(wm, origs)

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log(f"  SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Method':<28s} {'ms/step':>8s} {'Speedup':>8s} {'Acc':>6s} {'Δacc':>6s}")
    log(f"  {'─' * 58}")
    for name, ms, acc in [
        ("Baseline", base_ms, base_acc),
        ("1. Sparse sampling", opt1_ms, opt1_acc),
        ("2. Activation cache", opt2_ms, opt2_acc),
        ("3. Lazy activation", opt3_ms, opt3_acc),
        ("All combined", comb_ms, comb_acc),
    ]:
        speedup = base_ms / ms if ms > 0 else 0
        delta = acc - base_acc
        log(f"  {name:<28s} {ms:>7.2f}  {speedup:>7.2f}x  {acc:>5.0%}  {delta:>+5.0%}")

    log(f"\n{'=' * 65}")


if __name__ == "__main__":
    main()
