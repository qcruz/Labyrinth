#!/usr/bin/env python3
"""Diagnostic: dump MLP scoring channel values for stuck domains.

For each domain (Sequence, TokenMath, Equiv, Memory), runs a few rounds
and prints:
  1. Per-option channel values (all 15 channels)
  2. Which channel(s) discriminate the correct answer
  3. MLP weights and per-channel contribution to final score
  4. Whether the MLP picks the correct answer

Goal: determine if the sliding window (ch13/14) fires correctly and
whether graph-channel noise overrides it.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from scripts.train_focused import build_wm, build_an
from scripts.train_incremental import build_wm_enriched
from src.environments.token_math import TokenMathEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.memory_test import MemoryTestEnv

CHANNEL_NAMES = [
    "blended", "outside", "match_ct", "affinity",
    "unpos", "nb_overlap", "edge_rec", "multihop_rec", "pivot_aff",
    "opt_cov", "abs_aff", "familiarity", "seq_cooc",
    "seq_fwd", "seq_bwd",
]

CKPT_PATH = "checkpoints/incremental_v17.pt"


def load_checkpoint(wm, an):
    """Load AN weights from checkpoint if available."""
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        if "an_state" in ckpt:
            an.load_state_dict(ckpt["an_state"])
            print(f"Loaded AN from {CKPT_PATH} (epoch {ckpt.get('epoch', '?')})")
        else:
            print(f"Checkpoint has no an_state, using fresh AN")
    else:
        print(f"No checkpoint at {CKPT_PATH}, using fresh AN")


def dump_mlp_weights(an):
    """Print the scoring MLP weights."""
    print("\n" + "=" * 70)
    print("SCORING MLP WEIGHTS")
    print("=" * 70)

    layer1 = an.scoring_head[0]  # Linear(15, 32)
    layer2 = an.scoring_head[2]  # Linear(32, 1)

    # Effective contribution of each input channel to final score
    # For ReLU network: approximate with W2 @ ReLU(W1), but exact requires
    # knowing activations. Instead, show the L1 norm of each input channel's
    # column through the network as a proxy for importance.
    w1 = layer1.weight.data  # (32, 15)
    b1 = layer1.bias.data    # (32,)
    w2 = layer2.weight.data  # (1, 32)

    # Channel importance: L1 norm of W2 * W1[:, ch] (how much each input
    # channel can influence the output through the hidden layer)
    importance = torch.zeros(15)
    for ch in range(15):
        # Each input channel ch feeds into hidden via w1[:, ch]
        # Hidden feeds into output via w2[0, :]
        # Importance ~ |w2| * |w1[:, ch]| (element-wise, then sum)
        importance[ch] = (w2[0, :].abs() * w1[:, ch].abs()).sum().item()

    # Normalize to relative importance
    imp_total = importance.sum() + 1e-8
    print(f"\n{'Channel':<15} {'Importance':>10} {'Relative':>10}")
    print("-" * 37)
    for i, name in enumerate(CHANNEL_NAMES):
        print(f"{name:<15} {importance[i]:10.4f} {importance[i]/imp_total:10.1%}")

    print(f"\nTop 3: {', '.join(CHANNEL_NAMES[i] for i in importance.topk(3).indices.tolist())}")
    print(f"Bot 3: {', '.join(CHANNEL_NAMES[i] for i in importance.topk(3, largest=False).indices.tolist())}")


def diagnose_domain(env, wm, an, domain_name, num_rounds=5):
    """Run rounds and dump channel values + MLP scoring."""
    print(f"\n{'=' * 70}")
    print(f"DOMAIN: {domain_name}")
    print(f"{'=' * 70}")

    env.set_tools(wm, an=an)
    env.reset()

    correct_count = 0
    total_count = 0

    for r in range(num_rounds):
        # Get the question context
        ctx = list(env.context_tokens)
        candidates, correct_idx = env._get_content_options()
        correct_answer = candidates[correct_idx]

        # Compute WM channels (same as _do_submit)
        # Use raw context without filtering — diagnostic doesn't go through
        # optionState so candidates aren't appended to context_tokens.
        # This matches the fixed _do_submit which trims appended candidates
        # from the end instead of set-filtering.
        opt_tokens = [t.split() if ' ' in t else [t] for t in candidates]
        scoring_ctx = list(ctx)

        wm.clear_context_activation()
        wm.activate_context(scoring_ctx)
        ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

        if opt_t is None or opt_t.numel() == 0:
            print(f"\n  Round {r+1}: NO WM signal (opt_t empty)")
            env._new_round() if hasattr(env, '_new_round') else None
            continue

        wm_channels = opt_t[:, :15]

        # Per-channel min-max normalization (same as _do_submit)
        ch_min = wm_channels.min(dim=0, keepdim=True).values
        ch_range = wm_channels.max(dim=0, keepdim=True).values - ch_min + 1e-8
        norm_channels = (wm_channels - ch_min) / ch_range

        # MLP scoring
        with torch.no_grad():
            scores = an.scoring_head(norm_channels).squeeze(-1)
        selected_idx = scores.argmax().item()
        mlp_correct = (selected_idx == correct_idx)
        correct_count += int(mlp_correct)
        total_count += 1

        # Print round details
        print(f"\n  Round {r+1}: ctx={' '.join(scoring_ctx[:10])}{'...' if len(scoring_ctx) > 10 else ''}")
        print(f"  Correct: [{correct_idx}] '{correct_answer}'  |  MLP picked: [{selected_idx}] '{candidates[selected_idx]}'  {'OK' if mlp_correct else 'WRONG'}")
        print(f"  MLP scores: {[f'{s:.3f}' for s in scores.tolist()]}")

        # Channel breakdown for correct vs selected
        print(f"\n  {'Channel':<13} {'Correct':>8} {'Selected':>8} {'Delta':>8} | Raw range across options")
        print(f"  {'-'*13} {'-'*8} {'-'*8} {'-'*8}   {'-'*30}")
        for ch in range(15):
            raw_vals = wm_channels[:, ch].tolist()
            raw_min, raw_max = min(raw_vals), max(raw_vals)
            raw_spread = raw_max - raw_min

            nc = norm_channels[correct_idx, ch].item()
            ns = norm_channels[selected_idx, ch].item()
            delta = nc - ns

            # Flag channels that strongly favor the correct answer
            flag = ""
            if delta > 0.5:
                flag = " <-- DISCRIMINATES"
            elif delta < -0.5:
                flag = " <-- ANTI (favors wrong)"

            print(f"  {CHANNEL_NAMES[ch]:<13} {nc:8.3f} {ns:8.3f} {delta:+8.3f}   "
                  f"[{raw_min:.3f} - {raw_max:.3f}] spread={raw_spread:.3f}{flag}")

        # Advance to next round
        if hasattr(env, '_new_round'):
            env._new_round()

    acc = correct_count / max(total_count, 1)
    print(f"\n  Domain accuracy: {correct_count}/{total_count} = {acc:.0%}")
    return acc


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm_enriched()
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    print("Building AN...")
    an = build_an(wm)
    load_checkpoint(wm, an)

    # Dump MLP weights first
    dump_mlp_weights(an)

    # Diagnose each stuck domain
    domains = [
        ("Sequence D1", SequenceCompletionEnv(difficulty=1)),
        ("TokenMath D1", TokenMathEnv(difficulty=1)),
        ("Equiv D1", EquivalenceProofEnv(difficulty=1)),
        ("Memory D1 (new: ordered)", MemoryTestEnv(difficulty=1)),
    ]

    results = {}
    for name, env in domains:
        acc = diagnose_domain(env, wm, an, name, num_rounds=5)
        results[name] = acc

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    for name, acc in results.items():
        print(f"  {name:<30} {acc:.0%}")

    print("\nKey questions answered:")
    print("  1. Does ch13 (seq_fwd) discriminate correct answer? Check DISCRIMINATES flags")
    print("  2. Do graph channels override? Check ANTI flags on non-seq channels")
    print("  3. Is MLP weighting ch13? Check importance table above")


if __name__ == "__main__":
    main()
