#!/usr/bin/env python3
"""Create a fresh checkpoint with the standard preloaded WM.

Called by the dashboard 'New Checkpoint' button via serve.py.
Clears training history, builds enriched WM, saves fresh AN + scoring AN
to the configured CKPT_PATH so the next training run starts clean.
"""

import sys, os, json, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_incremental import (
    CKPT_PATH, HISTORY_PATH, build_wm_enriched,
)
from scripts.train_focused import build_an

USE_ACTIVATED = True


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building enriched WM...")
    wm = build_wm_enriched()

    # Enable pct_diff_only_mode — only percentile diff channels + ctrl_id + activation_rank
    wm.pct_diff_only_mode = True

    print("Building fresh AN + scoring AN...")
    an = build_an(wm, use_activated=USE_ACTIVATED)
    scoring_an = build_an(wm, use_activated=USE_ACTIVATED)

    os.makedirs("checkpoints", exist_ok=True)

    # Save fresh checkpoint
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": torch.optim.Adam(an.parameters(), lr=5e-4).state_dict(),
        "scoring_an_state": scoring_an.state_dict(),
        "scoring_opt_state": torch.optim.Adam(scoring_an.parameters(), lr=1e-3).state_dict(),
        "wm_state": wm.state_dict(),
        "epoch": 0,
        "running_avgs": {},
        "domain_levels": {},
        "episode_counts": {},
        "rotate_idx": 0,
        "overall_accuracy": 0.0,
    }, CKPT_PATH)
    print(f"Saved fresh checkpoint to {CKPT_PATH}")

    # Clear history
    with open(HISTORY_PATH, "w") as f:
        json.dump([], f)
    print(f"Cleared {HISTORY_PATH}")

    print("Done.")


if __name__ == "__main__":
    main()
