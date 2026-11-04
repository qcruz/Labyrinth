#!/usr/bin/env python3
"""Diagnostic: What does the scoring pipeline see for TokenMath problems?

Generates 20 TokenMath D1 problems, runs them through the WM scoring
pipeline, and prints per-option channel values + MLP scores.
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_wm, build_an
from scripts.train_incremental import build_wm_enriched
from src.environments.token_math import TokenMathEnv

CKPT_PATH = "checkpoints/incremental_v15.pt"

def main():
    random.seed(99)
    torch.manual_seed(99)

    wm = build_wm_enriched()
    an = build_an(wm)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        print(f"Loaded checkpoint (epoch {ckpt['epoch']})")

    env = TokenMathEnv(difficulty=1)
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "submit", "decompose", "review", "evaluate", "absorb"}

    ch_names = [
        "blended", "outside", "match_ct", "affinity",
        "unpos", "nb_overlap", "edge_rec", "multihop_rec", "pivot_aff",
        "opt_cov", "abs_aff", "familiarity", "seq_cooc", "slide_win"
    ]

    correct_count = 0
    total = 20

    for trial in range(total):
        env.reset()
        ctx = list(env.context_tokens)  # e.g. ["7", "+", "3", "=", "?"]
        candidates = list(env._answer_options)
        correct_idx = env._answer_correct_idx

        # Get WM signals
        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        cand_set = set(candidates)
        scoring_ctx = [t for t in ctx if t not in cand_set]

        ctx_t, opt_t = wm.get_compact_state_structured(
            opt_tokens, context_tokens=scoring_ctx)

        # Raw sliding window scores (before normalization in get_compact_state)
        full_ctx = scoring_ctx + [t for ts in opt_tokens for t in ts]
        sw_raw = wm.compute_sliding_window_signal(full_ctx, opt_tokens)

        # Normalized channels from opt_t
        if opt_t is not None and opt_t.numel() > 0:
            wm_channels = opt_t[:, :14]
            ch_min = wm_channels.min(dim=0, keepdim=True).values
            ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
            norm_channels = (wm_channels - ch_min) / ch_range

            with torch.no_grad():
                mlp_scores = an.scoring_head(norm_channels).squeeze(-1)

            selected_idx = mlp_scores.argmax().item()
        else:
            selected_idx = 0
            norm_channels = None
            mlp_scores = None

        is_correct = (selected_idx == correct_idx)
        if is_correct:
            correct_count += 1

        mark = "OK" if is_correct else "WRONG"
        print(f"\n{'='*70}")
        print(f"Trial {trial+1}: {' '.join(ctx)}  correct={candidates[correct_idx]}  selected={candidates[selected_idx]}  [{mark}]")
        print(f"Options: {candidates}")
        print(f"SW raw:  {[f'{s:+.3f}' for s in sw_raw]}")

        if norm_channels is not None:
            print(f"\nPer-option normalized channels (14ch):")
            for oi, cand in enumerate(candidates):
                marker = " <-- correct" if oi == correct_idx else ""
                marker += " <-- selected" if oi == selected_idx else ""
                vals = norm_channels[oi].tolist()
                print(f"  [{oi}] {cand:>5s}: {' '.join(f'{v:.2f}' for v in vals)}{marker}")
            print(f"  Channel names: {' '.join(f'{n:>7s}' for n in ch_names)}")

            if mlp_scores is not None:
                print(f"  MLP scores: {[f'{s:.4f}' for s in mlp_scores.tolist()]}")

                # Show which channels have variance (discriminating)
                ch_var = norm_channels.var(dim=0)
                discriminating = [(ch_names[i], ch_var[i].item()) for i in range(14) if ch_var[i].item() > 0.01]
                print(f"  Discriminating channels: {discriminating}")

    print(f"\n{'='*70}")
    print(f"Accuracy: {correct_count}/{total} = {correct_count/total:.0%}")
    print(f"Random baseline: 20%")


if __name__ == "__main__":
    main()
