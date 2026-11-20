#!/usr/bin/env python3
"""Channel Signal A/B Test — compare baseline vs baseline+candidate channel.

Runs N epochs on a test domain with the candidate channel active in slot 25,
then N epochs without it (baseline). Compares accuracy to measure impact.

Usage:
    python3 -u scripts/test_channel_ab.py [--epochs N] [--candidates N]
"""

import sys, os, time, random, torch, argparse
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update,
)
from scripts.train_incremental import build_wm_enriched
from src.environments.word_relations import WordRelationsEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.token_math import TokenMathEnv
from src.tools.text_gen import TextGenTool
from src.world_model.channel_candidates import generate_candidates

CKPT_BASE = "checkpoints/incremental_v17.pt"
ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review",
                    "evaluate", "absorb", "retrieve", "generate"}


def load_model():
    """Build WM+AN, load base checkpoint."""
    wm = build_wm_enriched()
    an = build_an(wm)

    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)

    if os.path.exists(CKPT_BASE):
        ckpt = torch.load(CKPT_BASE, weights_only=False)
        state = ckpt["an_state"]
        sh_key = "scoring_head.0.weight"
        op_key = "option_proj.weight"
        needs_migrate = False
        if sh_key in state and state[sh_key].shape[1] != an.num_wm_channels:
            for k in list(state):
                if k.startswith("scoring_head"):
                    del state[k]
            needs_migrate = True
        if op_key in state and state[op_key].shape[1] != 27:
            for k in list(state):
                if k.startswith("option_proj"):
                    del state[k]
            needs_migrate = True
        if needs_migrate:
            an.load_state_dict(state, strict=False)
            print(f"  Migrated to {an.num_wm_channels}ch scoring + 27ch option_proj")
        else:
            an.load_state_dict(state)
        if not needs_migrate:
            try:
                optimizer.load_state_dict(ckpt["opt_state"])
            except (ValueError, KeyError):
                pass
            if "cw_opt_state" in ckpt:
                try:
                    cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
                except (ValueError, KeyError):
                    pass
        else:
            print("  Optimizers reinitialized (layer shape changed)")
        print(f"  Loaded base checkpoint (epoch {ckpt['epoch']})")

    return wm, an, optimizer, cw_optimizer


def run_epochs(wm, an, optimizer, cw_optimizer, domains, n_epochs):
    """Run N training epochs, return per-domain accuracy lists."""
    accs = {name: [] for name, _ in domains}
    for ep in range(n_epochs):
        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            accs[name].append(acc)
    return accs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3,
                        help="Epochs per condition (baseline and candidate)")
    parser.add_argument("--candidates", type=int, default=3,
                        help="Number of candidates to test")
    args = parser.parse_args()

    print(f"Channel A/B Test: {args.epochs} epochs/condition, "
          f"{args.candidates} candidates\n")

    # Generate candidate pool
    candidates = generate_candidates(max_candidates=args.candidates, seed=42)
    print(f"Candidates to test:")
    for label, _ in candidates:
        print(f"  {label}")
    print()

    # Test domains
    test_domains_spec = [
        ("WordRel_D3", WordRelationsEnv, 3),
        ("TokenMath_D1", TokenMathEnv, 1),
    ]

    results = []

    for ci, (cand_label, cand_fn) in enumerate(candidates):
        print(f"{'='*60}")
        print(f"Testing candidate {ci+1}/{len(candidates)}: {cand_label}")
        print(f"{'='*60}")

        # ── Baseline run (no candidate) ──
        print(f"\n  [BASELINE] {args.epochs} epochs...")
        wm, an, opt, cw_opt = load_model()
        domains = []
        for name, cls, diff in test_domains_spec:
            env = cls(difficulty=diff)
            env.set_tools(wm, an=an)
            env._enabled_controls = set(ENABLED_CONTROLS)
            domains.append((name, env))

        wm.clear_candidate_channel()
        t0 = time.time()
        base_accs = run_epochs(wm, an, opt, cw_opt, domains, args.epochs)
        base_time = time.time() - t0

        for name, vals in base_accs.items():
            avg = sum(vals) / len(vals)
            print(f"    {name}: {' → '.join(f'{v:.0%}' for v in vals)}  "
                  f"avg={avg:.1%}")

        # ── Candidate run (with candidate channel) ──
        print(f"\n  [CANDIDATE: {cand_label}] {args.epochs} epochs...")
        wm2, an2, opt2, cw_opt2 = load_model()
        domains2 = []
        for name, cls, diff in test_domains_spec:
            env = cls(difficulty=diff)
            env.set_tools(wm2, an=an2)
            env._enabled_controls = set(ENABLED_CONTROLS)
            domains2.append((name, env))

        wm2.set_candidate_channel(cand_label, cand_fn)
        t0 = time.time()
        cand_accs = run_epochs(wm2, an2, opt2, cw_opt2, domains2, args.epochs)
        cand_time = time.time() - t0

        for name, vals in cand_accs.items():
            avg = sum(vals) / len(vals)
            print(f"    {name}: {' → '.join(f'{v:.0%}' for v in vals)}  "
                  f"avg={avg:.1%}")

        # ── Compare ──
        print(f"\n  COMPARISON:")
        for name in base_accs:
            b_avg = sum(base_accs[name]) / len(base_accs[name])
            c_avg = sum(cand_accs[name]) / len(cand_accs[name])
            delta = c_avg - b_avg
            marker = "+" if delta > 0.02 else ("-" if delta < -0.02 else "=")
            print(f"    {name}: base={b_avg:.1%}  cand={c_avg:.1%}  "
                  f"Δ={delta:+.1%} {marker}")
            results.append({
                "candidate": cand_label,
                "domain": name,
                "baseline": b_avg,
                "candidate_acc": c_avg,
                "delta": delta,
            })

        print(f"  Time: base={base_time:.0f}s  cand={cand_time:.0f}s")

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"{'Candidate':<25} {'Domain':<15} {'Base':>6} {'Cand':>6} {'Delta':>7}")
    print(f"{'-'*60}")
    for r in results:
        print(f"{r['candidate']:<25} {r['domain']:<15} "
              f"{r['baseline']:>5.1%} {r['candidate_acc']:>5.1%} "
              f"{r['delta']:>+6.1%}")


if __name__ == "__main__":
    main()
