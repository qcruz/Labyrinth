#!/usr/bin/env python3
"""Diagnostic: What control patterns does the AN use on TokenMath?

Runs 5 episodes with the v15 checkpoint and traces control token usage.
"""

import sys, os, random, torch
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_wm, build_an, collect_episodes
from scripts.train_incremental import build_wm_enriched
from src.environments.token_math import TokenMathEnv

CKPT_PATH = "checkpoints/incremental_v15.pt"

def main():
    random.seed(42)
    torch.manual_seed(42)

    wm = build_wm_enriched()
    an = build_an(wm)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        print(f"Loaded checkpoint (epoch {ckpt['epoch']})")

    env = TokenMathEnv(difficulty=1)
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "submit", "decompose", "review", "evaluate", "absorb"}

    # Run collection and check accuracy + control usage
    steps, acc, counts, combos, sub_samples = collect_episodes(wm, an, env, batch_size=5)

    print(f"\nAccuracy: {acc:.1%}")
    print(f"\nControl usage:")
    for ctrl, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {ctrl}: {count}")

    print(f"\nTop 10 control combos:")
    for combo, count in combos.most_common(10):
        print(f"  {count:5d}  {combo}")

    print(f"\nTotal steps: {len(steps)}")
    print(f"Submit samples: {len(sub_samples)}")


if __name__ == "__main__":
    main()
