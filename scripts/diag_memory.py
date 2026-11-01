#!/usr/bin/env python3
"""Diagnostic: Trace WM channel signals for Memory D1 problems.

Shows what the scoring MLP sees before and after absorb.
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_wm, build_an
from scripts.train_incremental import build_wm_enriched
from src.environments.memory_test import MemoryTestEnv, _make_d1_query, WORD_POOL

CKPT_PATH = "checkpoints/incremental_v15.pt"

CH_NAMES = [
    "blended", "outside", "match_ct", "affinity",
    "unpos", "nb_overlap", "edge_rec", "multihop_rec", "pivot_aff",
    "opt_cov", "abs_aff", "familiarity", "seq_cooc", "slide_win"
]

def show_signals(wm, an, ctx, candidates, correct_idx, label):
    opt_tokens = [[c] for c in candidates]
    cand_set = set(candidates)
    scoring_ctx = [t for t in ctx if t not in cand_set]

    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=scoring_ctx)

    if opt_t is not None and opt_t.numel() > 0:
        wm_channels = opt_t[:, :14]
        ch_min = wm_channels.min(dim=0, keepdim=True).values
        ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
        norm_channels = (wm_channels - ch_min) / ch_range

        with torch.no_grad():
            mlp_scores = an.scoring_head(norm_channels).squeeze(-1)
        selected_idx = mlp_scores.argmax().item()

        print(f"\n  [{label}] scoring_ctx: {scoring_ctx}")
        print(f"  Options: {candidates}  correct={candidates[correct_idx]}  selected={candidates[selected_idx]}")

        # Show raw (unnormalized) channels for correct vs selected
        print(f"\n  Raw channels (before norm):")
        for oi in [correct_idx, selected_idx]:
            if oi == correct_idx and oi == selected_idx:
                tag = "CORRECT+SELECTED"
            elif oi == correct_idx:
                tag = "CORRECT"
            else:
                tag = "SELECTED"
            raw = wm_channels[oi].tolist()
            print(f"    [{tag}] {candidates[oi]:>10s}: {' '.join(f'{v:+.3f}' for v in raw)}")

        print(f"\n  Normalized channels:")
        for oi, cand in enumerate(candidates):
            marker = ""
            if oi == correct_idx: marker += " <-- correct"
            if oi == selected_idx: marker += " <-- selected"
            vals = norm_channels[oi].tolist()
            # Only show channels with any variance
            print(f"    [{oi}] {cand:>10s}: {' '.join(f'{v:.2f}' for v in vals)}{marker}")
        print(f"    {'':>14s}  {' '.join(f'{n:>5s}' for n in CH_NAMES)}")
        print(f"  MLP scores: {[f'{s:.4f}' for s in mlp_scores.tolist()]}")

        # Which channels discriminate?
        ch_var = norm_channels.var(dim=0)
        disc = [(CH_NAMES[i], f"{ch_var[i].item():.4f}") for i in range(14) if ch_var[i].item() > 0.001]
        print(f"  Discriminating: {disc}")

        return selected_idx == correct_idx
    return False


def main():
    random.seed(77)
    torch.manual_seed(77)

    wm = build_wm_enriched()
    an = build_an(wm)

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        print(f"Loaded checkpoint (epoch {ckpt['epoch']})")

    correct_before = 0
    correct_after = 0
    total = 10

    for trial in range(total):
        # Generate D1 problem
        seq_len = random.randint(3, 4)
        pool = list(WORD_POOL)
        random.shuffle(pool)
        sequence = pool[:seq_len]
        query_tokens, correct_answer, distractor_pool = _make_d1_query(sequence)
        context = list(sequence) + query_tokens

        # Build answer options
        correct_idx = random.randint(0, 4)
        distractors = [w for w in distractor_pool if w != correct_answer]
        random.shuffle(distractors)
        candidates = []
        for i in range(5):
            if i == correct_idx:
                candidates.append(correct_answer)
            else:
                candidates.append(distractors.pop())

        print(f"\n{'='*70}")
        print(f"Trial {trial+1}: sequence={sequence}")
        print(f"Question: {' '.join(query_tokens)}  answer={correct_answer}")

        # Check vocab presence
        in_vocab = [t for t in sequence if t in wm.vocab]
        not_in_vocab = [t for t in sequence if t not in wm.vocab]
        print(f"In WM vocab: {in_vocab}, NOT in vocab: {not_in_vocab}")

        # BEFORE absorb
        ok = show_signals(wm, an, context, candidates, correct_idx, "BEFORE absorb")
        if ok: correct_before += 1

        # DO absorb (what the AN would do)
        conf = 0.7  # typical confidence
        wm.observe_sequence(context, weight_multiplier=conf)

        # AFTER absorb
        ok = show_signals(wm, an, context, candidates, correct_idx, "AFTER absorb")
        if ok: correct_after += 1

        # Also check sliding window specifically
        scoring_ctx = [t for t in context if t not in set(candidates)]
        opt_tokens = [[c] for c in candidates]
        sw = wm.compute_sliding_window_signal(scoring_ctx, opt_tokens)
        print(f"\n  Sliding window after absorb: {[f'{s:+.3f}' for s in sw]}")

    print(f"\n{'='*70}")
    print(f"Before absorb: {correct_before}/{total} = {correct_before/total:.0%}")
    print(f"After absorb:  {correct_after}/{total} = {correct_after/total:.0%}")


if __name__ == "__main__":
    main()
