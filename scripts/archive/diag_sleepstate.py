#!/usr/bin/env python3
"""Diagnostic: Does sleepstate_consolidate improve WM scoring accuracy?

Tests 5 domains before and after sleepstate on the enriched WM.
No training — pure signal quality measurement.
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_an
from scripts.train_incremental import build_wm_enriched
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.memory_test import MemoryTestEnv

CKPT_PATH = "checkpoints/incremental_v16.pt"
PROBLEMS_PER_DOMAIN = 50


def score_domain(wm, an, env, n_problems, do_absorb=False):
    """Run n problems through WM scorer, return accuracy."""
    correct = 0
    for _ in range(n_problems):
        env.reset()

        if do_absorb:
            # Absorb context into WM (simulates what the AN would do)
            content = list(env.context_tokens)
            if content:
                wm.observe_sequence(content, weight_multiplier=0.7)

        ctx = list(env.context_tokens)
        candidates = list(env._answer_options)
        correct_idx = env._answer_correct_idx

        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        cand_set = set(candidates)
        scoring_ctx = [t for t in ctx if t not in cand_set]

        ctx_t, opt_t = wm.get_compact_state_structured(
            opt_tokens, context_tokens=scoring_ctx)

        if opt_t is not None and opt_t.numel() > 0:
            wm_channels = opt_t[:, :15]
            ch_min = wm_channels.min(dim=0, keepdim=True).values
            ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
            norm_channels = (wm_channels - ch_min) / ch_range

            with torch.no_grad():
                mlp_scores = an.scoring_head(norm_channels).squeeze(-1)
            selected_idx = mlp_scores.argmax().item()
        else:
            selected_idx = 0

        if selected_idx == correct_idx:
            correct += 1

    return correct / n_problems


def run_all(wm, an, label):
    """Score all domains and print results."""
    results = {}

    for name, cls, do_absorb in [
        ("TokenMath", TokenMathEnv, False),
        ("FactsQA", FactsQAEnv, False),
        ("Category", CategoryMembershipEnv, False),
        ("Sequence", SequenceCompletionEnv, False),
        ("Memory", MemoryTestEnv, True),
    ]:
        try:
            env = cls(difficulty=1)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an)
        env._enabled_controls = {"optionState", "submit"}

        acc = score_domain(wm, an, env, PROBLEMS_PER_DOMAIN, do_absorb=do_absorb)
        results[name] = acc

    print(f"\n  [{label}]")
    for name, acc in results.items():
        pp = (acc - 0.20) * 100
        print(f"    {name:>12s}: {acc:.1%}  (pp above random: {pp:+.0f})")
    return results


def main():
    random.seed(42)
    torch.manual_seed(42)

    wm = build_wm_enriched()
    an = build_an(wm)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        print(f"Loaded checkpoint (epoch {ckpt['epoch']})")
    else:
        print("No checkpoint found — using fresh AN")

    diag = wm.get_diagnostics()
    print(f"WM before: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # BEFORE sleepstate
    before = run_all(wm, an, "BEFORE sleepstate")

    # Run sleepstate
    print(f"\nRunning sleepstate_consolidate...")
    stats = wm.sleepstate_consolidate(max_new_edges=5000, discount=0.3,
                                       min_edge_weight=0.5, max_neighbors_sample=50)
    print(f"  New edges: {stats['new_edges_created']}")
    print(f"  Strengthened: {stats['edges_strengthened']}")
    print(f"  Pivots examined: {stats['pivots_examined']}")

    diag2 = wm.get_diagnostics()
    print(f"WM after: {diag2['total_nodes']} nodes, {diag2['total_edges']} edges")

    # Reset seed for same problems
    random.seed(42)
    torch.manual_seed(42)

    # AFTER sleepstate
    after = run_all(wm, an, "AFTER sleepstate")

    # Comparison
    print(f"\n  [COMPARISON]")
    print(f"  {'Domain':>12s}  {'Before':>8s}  {'After':>8s}  {'Delta':>8s}")
    for name in before:
        b = before[name]
        a = after[name]
        delta = (a - b) * 100
        print(f"  {name:>12s}  {b:>7.1%}  {a:>7.1%}  {delta:>+7.1f}pp")

    # Run a second round of sleepstate to see diminishing returns
    print(f"\nRunning sleepstate round 2...")
    stats2 = wm.sleepstate_consolidate(max_new_edges=5000, discount=0.3,
                                        min_edge_weight=0.5, max_neighbors_sample=50)
    print(f"  New edges: {stats2['new_edges_created']}")
    print(f"  Strengthened: {stats2['edges_strengthened']}")

    diag3 = wm.get_diagnostics()
    print(f"WM after round 2: {diag3['total_nodes']} nodes, {diag3['total_edges']} edges")

    random.seed(42)
    torch.manual_seed(42)
    after2 = run_all(wm, an, "AFTER sleepstate x2")

    print(f"\n  [FULL COMPARISON]")
    print(f"  {'Domain':>12s}  {'Before':>8s}  {'After1':>8s}  {'After2':>8s}  {'Total Δ':>8s}")
    for name in before:
        b = before[name]
        a1 = after[name]
        a2 = after2[name]
        delta = (a2 - b) * 100
        print(f"  {name:>12s}  {b:>7.1%}  {a1:>7.1%}  {a2:>7.1%}  {delta:>+7.1f}pp")


if __name__ == "__main__":
    main()
