"""
Binary Comparison Architecture Test — Option A vs Option C

Option A: `compare` control token. AN selects two tokens, WM returns a
comparison vector (shared sequences, neighbor overlap, edge weight ratio).
The comparison result enriches the context for subsequent decisions.

Option C: Reference-anchored. AN does `retrieve` which populates a
reference buffer. Options then get scored against BOTH context AND
reference, producing differential channels the AN can learn from.

Baseline: Standard 13-channel model (no comparison).

All three conditions train on equivalence tasks + TokenMath for 20 rounds,
then evaluate at small and large WM scales.

~5-8 min runtime.
"""

import os
import random
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.tools.text_corpus import load_corpus


def log(msg):
    print(msg, flush=True)


# ── WM extensions ──

def compare_tokens(wm, tokens_a: list[str], tokens_b: list[str]) -> list[float]:
    """Compare two token sequences via WM signals.

    Returns a fixed-size comparison vector:
    [shared_seq_frac, neighbor_overlap, edge_strength, positional_match,
     seq_cooc_score, pivot_reachable]
    """
    ids_a = [wm.vocab[t] for t in tokens_a if t in wm.vocab]
    ids_b = [wm.vocab[t] for t in tokens_b if t in wm.vocab]
    if not ids_a or not ids_b:
        return [0.0] * 6

    # 1. Shared sequence fraction: what fraction of A's sequences also contain B?
    seqs_a = set()
    for tid in ids_a:
        seqs_a |= wm._token_sequences.get(tid, set())
    seqs_b = set()
    for tid in ids_b:
        seqs_b |= wm._token_sequences.get(tid, set())
    shared_seqs = len(seqs_a & seqs_b)
    shared_frac = shared_seqs / max(len(seqs_a | seqs_b), 1)

    # 2. Neighbor overlap: fraction of shared 1-hop neighbors
    nb_a = set()
    for tid in ids_a:
        nb_a |= wm._neighbors.get(tid, set())
    nb_b = set()
    for tid in ids_b:
        nb_b |= wm._neighbors.get(tid, set())
    nb_overlap = len(nb_a & nb_b) / max(len(nb_a | nb_b), 1)

    # 3. Direct edge strength between A and B tokens
    max_edge = 0.0
    for a_id in ids_a:
        for b_id in ids_b:
            e1 = wm._edges.get((a_id, b_id))
            e2 = wm._edges.get((b_id, a_id))
            w = max((e1["weight"] if e1 else 0.0), (e2["weight"] if e2 else 0.0))
            max_edge = max(max_edge, w)

    # 4. Positional match: do A and B appear in same sequences at expected positions?
    # (e.g., for "3+3" and "6": does 6 appear at position len(A) in A's sequences?)
    pos_match = 0.0
    if seqs_a:
        target_pos = len(tokens_a)  # expected position of B after A
        for b_id in ids_b:
            pos_seqs = wm._token_pos_sequences.get((b_id, target_pos), set())
            hits = len(pos_seqs & seqs_a)
            pos_match = max(pos_match, hits / len(seqs_a))

    # 5. Sequence co-occurrence: B tokens in A's sequence set
    cooc = wm.compute_sequence_cooccurrence(tokens_a, [[t] for t in tokens_b])
    cooc_score = max(cooc) if cooc else 0.0

    # 6. Pivot reachable: can we reach B from A via pivots?
    pivots = wm.find_pivot_candidates(tokens_a, k=5)
    pivot_reach = 0.0
    for p_token, p_conf in pivots:
        if p_token in tokens_b:
            pivot_reach = max(pivot_reach, p_conf)

    return [shared_frac, nb_overlap, max_edge, pos_match, cooc_score, pivot_reach]


def get_reference_channels(wm, reference_tokens: list[str],
                           option_tokens: list[list[str]]) -> torch.Tensor:
    """Compute differential channels: each option scored against the reference.

    Returns (N, 3) tensor: [ref_blended, ref_match_cnt, ref_seq_cooc]
    """
    if not reference_tokens:
        return torch.zeros(len(option_tokens), 3)

    # Score options against reference as if reference were the context
    rich = wm.query_token_relevance_rich(
        [o[0] if o else "" for o in option_tokens],
        context_tokens=reference_tokens)
    ref_blended = torch.tensor(rich["blended"], dtype=torch.float32)
    ref_match = torch.tensor(rich["match_count"], dtype=torch.float32)

    ref_cooc = wm.compute_sequence_cooccurrence(reference_tokens, option_tokens)
    ref_cooc_t = torch.tensor(ref_cooc, dtype=torch.float32)

    # Normalize
    if ref_blended.max() > 0:
        ref_blended = ref_blended / (ref_blended.max() + 1e-8)
    if ref_match.max() > 0:
        ref_match = ref_match / (ref_match.max() + 1e-8)

    return torch.stack([ref_blended, ref_match, ref_cooc_t], dim=-1)


# ── Equivalence environment ──

class EquivalenceEnv:
    """Simple equivalence task: given expression A, find the equivalent value.

    Tasks: "3+3 = ?" with options [6, 7, 5, 8, 4]
           "France has_capital ?" with options [Paris, London, Berlin, Rome, Madrid]
    """

    def __init__(self, wm, task_type="math"):
        self.wm = wm
        self.task_type = task_type
        self.context = []
        self.options = []
        self.correct_idx = 0
        self.done = False

    def reset(self):
        self.done = False
        self.wm.reset_memory()
        if self.task_type == "math":
            a = random.randint(0, 10)
            b = random.randint(0, 10)
            answer = a + b
            self.context = [str(a), "+", str(b), "=", "?"]
            self.correct_idx = random.randint(0, 4)
            self.options = []
            used = {answer}
            for i in range(5):
                if i == self.correct_idx:
                    self.options.append([str(answer)])
                else:
                    w = answer
                    for _ in range(50):
                        w = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                        if w not in used:
                            break
                    used.add(w)
                    self.options.append([str(w)])
        else:  # facts
            facts = [
                (["France", "has_capital"], "Paris"),
                (["Germany", "has_capital"], "Berlin"),
                (["Italy", "has_capital"], "Rome"),
                (["Spain", "has_capital"], "Madrid"),
                (["Japan", "has_capital"], "Tokyo"),
            ]
            fact = random.choice(facts)
            self.context = fact[0] + ["?"]
            all_answers = [f[1] for f in facts]
            self.correct_idx = random.randint(0, 4)
            self.options = []
            used = {fact[1]}
            for i in range(5):
                if i == self.correct_idx:
                    self.options.append([fact[1]])
                else:
                    candidates = [a for a in all_answers if a not in used]
                    if candidates:
                        pick = random.choice(candidates)
                        used.add(pick)
                        self.options.append([pick])
                    else:
                        self.options.append(["unknown"])

        # Feed context to WM
        self.wm.observe_tokens(self.context, read_only=True)

    def get_state(self):
        return self.wm.get_compact_state_structured(
            self.options, context_tokens=self.context)


# ── Training infrastructure ──

def build_wm(scale, corpus_seqs=None):
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    wm.register_control_tokens(["retrieve", "optionState", "generate",
                                 "review", "submit", "absorb", "skip", "compare"])
    if scale != "small" and corpus_seqs:
        n = 200 if scale == "large" else 800
        for seq in corpus_seqs[:n]:
            wm.observe_sequence(seq[:30])
    return wm


def build_an(input_size, num_signals, context_size):
    return TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=context_size,
        num_signals=num_signals,
        component_splits=None)


def train_and_eval(condition, wm_small, wm_large, rounds=20, train_eps=5, eval_eps=30):
    """Train and evaluate one condition."""

    # Determine input dimensions based on condition
    if condition == "baseline":
        num_signals = wm_small.compact_num_signals()  # 13
    elif condition == "option_a":
        num_signals = wm_small.compact_num_signals() + 6  # +6 compare channels
    elif condition == "option_c":
        num_signals = wm_small.compact_num_signals() + 3  # +3 reference channels

    ctx_size = wm_small.compact_context_size()
    an = build_an(wm_small.compact_output_size(5), num_signals, ctx_size)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    # ── Training ──
    for round_i in range(rounds):
        all_steps = []
        for wm in [wm_small, wm_large]:
            for task_type in ["math", "facts"]:
                env = EquivalenceEnv(wm, task_type)
                for _ in range(train_eps):
                    env.reset()
                    ctx_t, opt_t = env.get_state()

                    # Augment based on condition
                    if condition == "option_a":
                        # Compare context sequence against each option
                        compare_vecs = []
                        for opt in env.options:
                            cv = compare_tokens(wm, env.context, opt)
                            compare_vecs.append(cv)
                        compare_t = torch.tensor(compare_vecs, dtype=torch.float32)
                        opt_t = torch.cat([opt_t, compare_t], dim=-1)

                    elif condition == "option_c":
                        # Use first context token as reference (simulating retrieve)
                        ref_tokens = [t for t in env.context
                                     if t not in ("?", "=") and t in wm.vocab][:2]
                        ref_channels = get_reference_channels(wm, ref_tokens, env.options)
                        opt_t = torch.cat([opt_t, ref_channels], dim=-1)

                    with torch.no_grad():
                        logits, value = an((ctx_t, opt_t))
                        dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                        action = dist.sample()

                    correct = (action.item() == env.correct_idx)
                    reward = 2.0 if correct else -1.0

                    all_steps.append((
                        ctx_t.clone(), opt_t.clone(), action.item(),
                        dist.log_prob(action).item(), reward, value.item(),
                        1.0 if correct else 0.0
                    ))

        # PPO update
        if all_steps:
            _ppo_update(an, all_steps, optimizer)

    # ── Evaluation ──
    results = {}
    for scale, wm in [("small", wm_small), ("large", wm_large)]:
        for task_type in ["math", "facts"]:
            correct = 0
            for _ in range(eval_eps):
                env = EquivalenceEnv(wm, task_type)
                env.reset()
                ctx_t, opt_t = env.get_state()

                if condition == "option_a":
                    compare_vecs = []
                    for opt in env.options:
                        cv = compare_tokens(wm, env.context, opt)
                        compare_vecs.append(cv)
                    compare_t = torch.tensor(compare_vecs, dtype=torch.float32)
                    opt_t = torch.cat([opt_t, compare_t], dim=-1)
                elif condition == "option_c":
                    ref_tokens = [t for t in env.context
                                 if t not in ("?", "=") and t in wm.vocab][:2]
                    ref_channels = get_reference_channels(wm, ref_tokens, env.options)
                    opt_t = torch.cat([opt_t, ref_channels], dim=-1)

                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                    action = F.softmax(logits, dim=-1).argmax().item()
                if action == env.correct_idx:
                    correct += 1

            results[f"{scale}_{task_type}"] = correct / eval_eps

    return results


def _ppo_update(an, all_steps, optimizer):
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    all_rewards = torch.tensor([s[4] for s in all_steps])
    rew_mean, rew_std = all_rewards.mean(), all_rewards.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_n = 0
        for width, steps in by_width.items():
            ctx_b = torch.stack([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - rew_mean) / rew_std
            ret_b = torch.tensor([s[4] for s in steps])  # simple: reward as return
            corr_b = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            d = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = d.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)
            ppo = (-torch.min(ratio * adv_b,
                              torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                   + 0.5 * F.smooth_l1_loss(v, ret_b)
                   - 0.05 * d.entropy().mean())
            bce = F.binary_cross_entropy(conf, corr_b)
            batch_loss = ppo + 0.5 * bce
            total_loss = total_loss + batch_loss * len(steps)
            total_n += len(steps)

        if total_n > 0:
            avg_loss = total_loss / total_n
            optimizer.zero_grad()
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main():
    log("=" * 65)
    log("  BINARY COMPARISON ARCHITECTURE TEST")
    log("  Baseline vs Option A (compare) vs Option C (reference)")
    log("  20 rounds training, eval at small + large WM")
    log("=" * 65)

    random.seed(42); torch.manual_seed(42)

    log("\nLoading corpus...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 10]
    random.shuffle(corpus_seqs)

    log("Building WMs...")
    wm_small = build_wm("small")
    wm_large = build_wm("large", corpus_seqs)
    diag_s = wm_small.get_diagnostics()
    diag_l = wm_large.get_diagnostics()
    log(f"  small: {diag_s['total_nodes']} nodes, {diag_s['total_edges']} edges")
    log(f"  large: {diag_l['total_nodes']} nodes, {diag_l['total_edges']} edges")

    # Test comparison signal quality first
    log("\n── Signal quality check (6+3=? at large WM) ──")
    ctx = ["6", "+", "3", "=", "?"]
    opts = [["7"], ["8"], ["6"], ["10"], ["9"]]
    for i, opt in enumerate(opts):
        cv = compare_tokens(wm_large, ctx, opt)
        tag = " << correct" if opt[0] == "9" else ""
        log(f"  compare({ctx} vs {opt[0]}): "
            f"shared={cv[0]:.3f} nb_ovlp={cv[1]:.3f} edge={cv[2]:.3f} "
            f"pos={cv[3]:.3f} cooc={cv[4]:.3f} pivot={cv[5]:.3f}{tag}")

    log(f"\n  Reference channels (ref=['6','+','3']):")
    ref_ch = get_reference_channels(wm_large, ["6", "+", "3"], opts)
    for i, opt in enumerate(opts):
        tag = " << correct" if opt[0] == "9" else ""
        log(f"  {opt[0]:>4}: ref_blend={ref_ch[i,0]:.3f} ref_match={ref_ch[i,1]:.3f} "
            f"ref_cooc={ref_ch[i,2]:.3f}{tag}")

    # Run all three conditions
    conditions = ["baseline", "option_a", "option_c"]
    all_results = {}

    for cond in conditions:
        log(f"\n── {cond.upper()} ──")
        t0 = time.time()
        # Reset seeds for fair comparison
        random.seed(42); torch.manual_seed(42)
        results = train_and_eval(cond, wm_small, wm_large, rounds=20, train_eps=5)
        elapsed = time.time() - t0
        all_results[cond] = results
        for key, acc in sorted(results.items()):
            log(f"  {key}: {acc:.0%}")
        log(f"  Time: {elapsed:.1f}s")

    # Summary
    log(f"\n{'=' * 65}")
    log("  SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'':>20} {'Baseline':>10} {'Option A':>10} {'Option C':>10}")
    for key in sorted(all_results["baseline"].keys()):
        b = all_results["baseline"][key]
        a = all_results["option_a"][key]
        c = all_results["option_c"][key]
        best = max(b, a, c)
        log(f"  {key:>20} {b:>9.0%} {a:>9.0%} {c:>9.0%}"
            f"  {'A' if a == best and a > b else 'C' if c == best and c > b else ''}")

    log(f"\n{'=' * 65}")
    log("  DONE")
    log(f"{'=' * 65}")


if __name__ == "__main__":
    main()
