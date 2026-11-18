#!/usr/bin/env python3
"""Diagnostic: WikiComp solo training — isolate learning behavior.

Trains WikiComp D1 alone for 30 epochs with detailed per-epoch output.
Compares with FactsQA D1 on same AN to identify structural differences.

Usage: python3 -u scripts/diag_wikicomp_solo.py
"""

import sys, os, time, random, torch
import torch.nn.functional as F
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update,
)
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.facts_qa import FactsQAEnv

EPOCHS = 30
BATCH_SIZE = 8
USE_ACTIVATED = True

def main():
    print("=" * 70)
    print("WikiComp D1 Solo Training — Diagnostic")
    print("=" * 70)

    # Build WM
    wm = build_wm()
    print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges")

    # Build fresh AN + scoring AN
    an = build_an(wm, use_activated=USE_ACTIVATED)
    scoring_an = build_an(wm, use_activated=USE_ACTIVATED)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scoring_optimizer = torch.optim.Adam(scoring_an.parameters(), lr=1e-3)

    # Build envs
    wiki_env = WikiCompletionEnv(difficulty=1, max_rounds=20)
    wiki_env.set_tools(wm, an=an)
    wiki_env._scoring_an = scoring_an
    wiki_env._use_activated = USE_ACTIVATED
    wiki_env._enabled_controls = {
        "«optionState»", "«submit»", "«retrieve»", "«generate»",
        "«review»", "«absorb»", "«skip»",
    }

    facts_env = FactsQAEnv(difficulty=1, max_rounds=20)
    facts_env.set_tools(wm, an=an)
    facts_env._scoring_an = scoring_an
    facts_env._use_activated = USE_ACTIVATED
    facts_env._enabled_controls = wiki_env._enabled_controls

    wiki_running = 0.0
    facts_running = 0.0
    alpha = 0.3

    print(f"\n{'Ep':>3} | {'Wiki Acc':>8} {'Wiki RA':>8} {'Wiki Ctrl':>30} | {'Facts Acc':>9} {'Facts RA':>8}")
    print("-" * 100)

    for ep in range(1, EPOCHS + 1):
        # Train on WikiComp
        t0 = time.time()
        wiki_steps, wiki_acc, wiki_ctrl, wiki_combos, wiki_subs = collect_episodes(
            wm, an, wiki_env, batch_size=BATCH_SIZE, use_activated=USE_ACTIVATED)
        ppo_update(an, wiki_steps, optimizer, entropy_coeff=0.08,
                   submit_samples=wiki_subs,
                   scoring_an=scoring_an, scoring_optimizer=scoring_optimizer)
        wiki_dt = time.time() - t0

        # Update running avg
        if ep == 1:
            wiki_running = wiki_acc
        else:
            wiki_running = wiki_running * (1 - alpha) + wiki_acc * alpha

        # Eval on FactsQA (no training, just measure)
        t1 = time.time()
        facts_steps, facts_acc, facts_ctrl, _, facts_subs = collect_episodes(
            wm, an, facts_env, batch_size=BATCH_SIZE, use_activated=USE_ACTIVATED)
        # Also train scoring AN on facts submit samples (fair comparison)
        ppo_update(an, facts_steps, optimizer, entropy_coeff=0.08,
                   submit_samples=facts_subs,
                   scoring_an=scoring_an, scoring_optimizer=scoring_optimizer)
        facts_dt = time.time() - t1

        if ep == 1:
            facts_running = facts_acc
        else:
            facts_running = facts_running * (1 - alpha) + facts_acc * alpha

        # Format control counts
        wiki_ctrl_str = " ".join(f"{k.strip('«»')}={v}" for k, v in sorted(wiki_ctrl.items()))
        facts_ctrl_str = " ".join(f"{k.strip('«»')}={v}" for k, v in sorted(facts_ctrl.items()))

        print(f"{ep:3d} | {wiki_acc:7.0%} {wiki_running:8.3f} {wiki_ctrl_str:>30} | {facts_acc:8.0%} {facts_running:8.3f}  ({wiki_dt:.0f}s/{facts_dt:.0f}s)")

        # Every 10 epochs, print submit sample stats
        if ep % 10 == 0:
            print(f"      Wiki submit samples: {len(wiki_subs)}, Facts submit samples: {len(facts_subs)}")
            if wiki_subs:
                widths = [s[1].shape[0] for s in wiki_subs]
                print(f"      Wiki option widths: {Counter(widths)}")
            if facts_subs:
                widths = [s[1].shape[0] for s in facts_subs]
                print(f"      Facts option widths: {Counter(widths)}")

    print("\n" + "=" * 70)
    print(f"Final WikiComp RA: {wiki_running:.3f} (threshold to escalate: 0.60)")
    print(f"Final FactsQA RA:  {facts_running:.3f} (threshold to escalate: 0.60)")
    print(f"Gap: {facts_running - wiki_running:+.3f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
