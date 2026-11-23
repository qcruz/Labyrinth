#!/usr/bin/env python3
"""Rebuild the World Model in the current checkpoint.

Called by the dashboard 'Build WM Checkpoint' button via serve.py.
Builds a fresh enriched WM, runs sleepstate to trim it to training
size, and replaces ONLY the wm_state in the existing checkpoint —
AN weights, optimizer state, epoch, training progress are all preserved.

If no checkpoint exists, creates one with fresh ANs.
"""

import sys, os, json, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_incremental import (
    CKPT_PATH, HISTORY_PATH, build_wm_enriched,
)
from scripts.train_focused import build_an

def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building enriched WM...")
    wm = build_wm_enriched()
    diag = wm.get_diagnostics()
    print(f"  Pre-sleepstate: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Run sleepstate to trim — matches training params
    wm.forget_pressure = 1.0
    wm.forget_target_edges = 100000
    wm.forget_target_nodes = 20000
    sleep_stats = wm.sleepstate(consolidate=True, decompose=True,
                                 recompose=True,
                                 forget=True, forget_chance=1.0,
                                 verbose=False)
    diag = wm.get_diagnostics()
    removed = sleep_stats.get('edges_removed', 0)
    print(f"  Post-sleepstate: {diag['total_nodes']} nodes, {diag['total_edges']} edges (removed {removed})")

    os.makedirs("checkpoints", exist_ok=True)

    # Load existing checkpoint if present — preserve AN state
    if os.path.exists(CKPT_PATH):
        print(f"Loading existing checkpoint from {CKPT_PATH}...")
        ckpt = torch.load(CKPT_PATH, weights_only=False, map_location="cpu")
        ckpt["wm_state"] = wm.state_dict()
        ckpt["running_avgs"] = {}
        ckpt["episode_counts"] = {}
        ckpt["domain_levels"] = {}
        ckpt["epoch"] = 0
        torch.save(ckpt, CKPT_PATH)
        print(f"Replaced WM in checkpoint (preserved AN weights, reset epoch/avgs)")
    else:
        # No checkpoint — create fresh with new ANs
        print("No existing checkpoint — building fresh AN + scoring AN...")
        an = build_an(wm)
        scoring_an = build_an(wm)
        torch.save({
            "an_state": an.state_dict(),
            "opt_state": torch.optim.Adam(an.parameters(), lr=5e-4).state_dict(),
            "scoring_an_state": scoring_an.state_dict(),
            "scoring_opt_state": torch.optim.Adam(scoring_an.parameters(), lr=3e-4).state_dict(),
            "wm_state": wm.state_dict(),
            "epoch": 0,
            "running_avgs": {},
            "domain_levels": {},
            "episode_counts": {},
            "rotate_idx": 0,
            "overall_accuracy": 0.0,
        }, CKPT_PATH)
        print(f"Saved fresh checkpoint to {CKPT_PATH}")

    # Clear dashboard training history
    if os.path.exists(HISTORY_PATH):
        os.remove(HISTORY_PATH)
        print(f"Cleared training history ({HISTORY_PATH})")

    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print("Done.")


if __name__ == "__main__":
    main()
