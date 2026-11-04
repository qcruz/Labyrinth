#!/usr/bin/env python3
"""Test 3 WM performance optimization approaches.

Loads v13 checkpoint, runs eval on 3 domains (TokenMath, Memory, FactsQA)
with each approach. Measures accuracy and timing.

Approaches:
  1. Cache: skip get_compact_state_structured if context unchanged
  3. Aggressive thinning: lower neighbor threshold from 50 to 20
  4. Sampled edges: cap neighbor iteration in multihop/pivot to N edges
"""

import sys, os, time, random, torch, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_an, collect_episodes
from scripts.train_incremental import build_wm_enriched, ENABLED_CONTROLS
from src.environments.token_math import TokenMathEnv
from src.environments.memory_test import MemoryTestEnv
from src.environments.facts_qa import FactsQAEnv

CKPT = "checkpoints/incremental_v13.pt"
DOMAINS = [
    ("TokenMath", TokenMathEnv, 1),
    ("Memory", MemoryTestEnv, 1),
    ("FactsQA", FactsQAEnv, 1),
]
BATCH = 5  # episodes per domain


def make_domains(wm, an):
    domains = []
    for name, cls, diff in DOMAINS:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an)
        env._enabled_controls = set(ENABLED_CONTROLS)
        domains.append((name, env))
    return domains


def run_eval(label, wm, an):
    """Run 3 domains, return {name: (acc, time, nodes, edges)}."""
    domains = make_domains(wm, an)
    results = {}
    for name, env in domains:
        diag_before = wm.get_diagnostics()
        t0 = time.time()
        steps, acc, counts, combos, subs = collect_episodes(wm, an, env, batch_size=BATCH)
        elapsed = time.time() - t0
        diag_after = wm.get_diagnostics()
        results[name] = {
            "acc": acc,
            "time": elapsed,
            "nodes_before": diag_before["total_nodes"],
            "edges_before": diag_before["total_edges"],
            "nodes_after": diag_after["total_nodes"],
            "edges_after": diag_after["total_edges"],
        }
        print(f"  {label:12s} | {name:10s}: acc={acc:.0%}  time={elapsed:.1f}s  "
              f"edges={diag_before['total_edges']}→{diag_after['total_edges']}")
    return results


def main():
    random.seed(42)
    torch.manual_seed(42)

    # ── Baseline ──
    print("=== BASELINE (current code, live observation) ===")
    wm = build_wm_enriched()
    an = build_an(wm)
    if os.path.exists(CKPT):
        ckpt = torch.load(CKPT, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        print(f"  Loaded checkpoint epoch {ckpt['epoch']}")
    baseline = run_eval("baseline", wm, an)

    # ── Approach 1: Cache ──
    # Skip get_compact_state_structured if context_tokens haven't changed.
    # Monkey-patch the WM to cache results keyed by context hash.
    print("\n=== APPROACH 1: Cache (skip if context unchanged) ===")
    random.seed(42)
    torch.manual_seed(42)
    wm1 = build_wm_enriched()
    an1 = build_an(wm1)
    if os.path.exists(CKPT):
        an1.load_state_dict(ckpt["an_state"])

    _original_structured = wm1.get_compact_state_structured.__func__
    _cache = {}
    _cache_hits = [0]
    _cache_misses = [0]

    def cached_structured(self, option_tokens=None, context_tokens=None,
                          context_weights=None):
        # Build cache key from context + option tokens
        ctx_key = tuple(context_tokens) if context_tokens else ()
        opt_key = tuple(tuple(o) for o in option_tokens) if option_tokens else ()
        key = (ctx_key, opt_key)
        if key in _cache:
            _cache_hits[0] += 1
            return _cache[key]
        _cache_misses[0] += 1
        result = _original_structured(self, option_tokens=option_tokens,
                                      context_tokens=context_tokens,
                                      context_weights=context_weights)
        # Cache detached copies
        ctx_t, opt_t = result
        cached = (ctx_t.detach().clone(),
                  opt_t.detach().clone() if opt_t is not None else None)
        _cache[key] = cached
        # Cap cache size
        if len(_cache) > 5000:
            # Remove oldest half
            keys = list(_cache.keys())
            for k in keys[:2500]:
                del _cache[k]
        return cached

    import types
    wm1.get_compact_state_structured = types.MethodType(cached_structured, wm1)

    approach1 = run_eval("cache", wm1, an1)
    print(f"  Cache hits={_cache_hits[0]} misses={_cache_misses[0]} "
          f"ratio={_cache_hits[0]/max(1, _cache_hits[0]+_cache_misses[0]):.1%}")

    # ── Approach 3: Aggressive thinning ──
    # Lower threshold from 50 to 20, scale from 50 to 20
    print("\n=== APPROACH 3: Aggressive thinning (threshold=20, scale=20) ===")
    random.seed(42)
    torch.manual_seed(42)
    wm3 = build_wm_enriched()
    an3 = build_an(wm3)
    if os.path.exists(CKPT):
        an3.load_state_dict(ckpt["an_state"])

    wm3._nb_thin_threshold = 20
    wm3._nb_thin_scale = 20.0

    approach3 = run_eval("thin20", wm3, an3)

    # ── Approach 4: Sampled edges ──
    # Cap neighbor sets in multihop_recency and find_pivot_candidates
    # to max 30 neighbors per context token (random sample if more)
    print("\n=== APPROACH 4: Sampled edges (max 30 neighbors per ctx token) ===")
    random.seed(42)
    torch.manual_seed(42)
    wm4 = build_wm_enriched()
    an4 = build_an(wm4)
    if os.path.exists(CKPT):
        an4.load_state_dict(ckpt["an_state"])

    # Monkey-patch _neighbors to return capped sets
    _original_neighbors = wm4._neighbors
    _max_nb = 30

    class CappedNeighborDict:
        """Wrapper that caps neighbor set size via random sampling."""
        def __init__(self, original, max_size):
            self._original = original
            self._max_size = max_size

        def get(self, key, default=None):
            result = self._original.get(key, default)
            if result is not None and len(result) > self._max_size:
                return set(random.sample(list(result), self._max_size))
            return result

        def __getitem__(self, key):
            result = self._original[key]
            if len(result) > self._max_size:
                return set(random.sample(list(result), self._max_size))
            return result

        def __contains__(self, key):
            return key in self._original

        def __len__(self):
            return len(self._original)

    wm4._neighbors = CappedNeighborDict(_original_neighbors, _max_nb)

    approach4 = run_eval("sample30", wm4, an4)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Approach':12s} | {'Domain':10s} | {'Acc':>5s} | {'Time':>6s} | {'Edges':>12s}")
    print("-" * 70)
    for label, results in [("baseline", baseline), ("cache", approach1),
                           ("thin20", approach3), ("sample30", approach4)]:
        for name in ["TokenMath", "Memory", "FactsQA"]:
            r = results[name]
            print(f"{label:12s} | {name:10s} | {r['acc']:4.0%} | {r['time']:5.1f}s | "
                  f"{r['edges_before']}→{r['edges_after']}")


if __name__ == "__main__":
    main()
