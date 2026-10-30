#!/usr/bin/env python3
"""Incremental TokenMath D1 test — 10 epochs per run, saves/resumes.

Usage: python3 -u scripts/test_tokenmath_incremental.py
       (run repeatedly to add 10 more epochs each time)
"""

import sys, os, time, random, torch
import torch.nn.functional as F
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update, evaluate, print_eval,
)
from src.environments.token_math import TokenMathEnv

CKPT_PATH = "checkpoints/tokenmath_test.pt"
EPOCHS_PER_RUN = 10


def main():
    random.seed(42); torch.manual_seed(42)
    wm = build_wm()
    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    start_epoch = 0

    # Resume if checkpoint exists
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed from epoch {start_epoch}")
    else:
        print("Starting fresh")

    env = TokenMathEnv(difficulty=1)
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "submit"}
    domains = [("TokenMathD1", env)]

    end_epoch = start_epoch + EPOCHS_PER_RUN
    t0 = time.time()
    for ep in range(start_epoch, end_epoch):
        steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
        ppo_update(an, steps, optimizer, entropy_coeff=0.15)
        print(f"  ep {ep+1:3d}: acc={acc:.0%} controls={dict(counts)} [{time.time()-t0:.0f}s]", flush=True)

    # Save checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "epoch": end_epoch,
    }, CKPT_PATH)
    print(f"\nSaved checkpoint at epoch {end_epoch}")

    # Eval (skip during iteration — greedy can hang on early checkpoints)
    if "--eval" in sys.argv:
        results = evaluate(wm, an, domains, num_eps=3)
        print_eval(results, f"TokenMath eval (epoch {end_epoch})")


if __name__ == "__main__":
    main()
