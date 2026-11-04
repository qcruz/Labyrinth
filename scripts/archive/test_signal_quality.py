#!/usr/bin/env python3
"""Diagnostic: WM signal quality on d2 content options.

Question: When the intermediate value IS in context, does the WM give
a clearly stronger/different signal on the correct answer option?

This removes the AN entirely and looks at raw WM signals.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences,
)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def analyze_signals(wm, context, options, correct_idx, label=""):
    """Analyze per-channel WM signals for content options."""
    opt_tokens = [[t] for t in options]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context)

    # opt_t shape: [num_options, num_channels]
    n_channels = opt_t.shape[1]
    correct_sig = opt_t[correct_idx]

    # For each channel, is the correct option the max? min? how does it rank?
    correct_is_max = 0
    correct_is_min = 0
    channel_details = []

    for ch in range(n_channels):
        vals = opt_t[:, ch]
        c_val = correct_sig[ch].item()
        max_val = vals.max().item()
        min_val = vals.min().item()
        mean_val = vals.mean().item()
        rank = (vals > c_val).sum().item()  # 0 = highest

        if c_val == max_val and max_val != min_val:
            correct_is_max += 1
        if c_val == min_val and max_val != min_val:
            correct_is_min += 1

        channel_details.append({
            "ch": ch, "correct": c_val, "mean": mean_val,
            "max": max_val, "min": min_val, "rank": rank,
            "spread": max_val - min_val
        })

    return {
        "opt_t": opt_t,
        "correct_is_max_channels": correct_is_max,
        "correct_is_min_channels": correct_is_min,
        "channel_details": channel_details,
        "n_channels": n_channels,
    }


def main():
    random.seed(42)
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    wm.register_control_tokens(ALL_CONTROL_TOKENS)

    env = EquivalenceProofEnv(difficulty=2, max_rounds=1, max_steps_per_round=10,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm)

    n_trials = 50

    # Track per-channel "correct is argmax" rates across conditions
    ch_names = None
    baseline_argmax_counts = None
    enriched_argmax_counts = None

    baseline_argmax_pick = 0
    enriched_argmax_pick = 0

    for trial in range(n_trials):
        env.reset()
        wm.reset_memory()

        context = list(env.context_tokens)
        options = list(env._answer_options)
        correct_idx = env._answer_correct_idx
        intermediate = env._intermediate_value

        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        # Baseline signals
        b_stats = analyze_signals(wm, context, options, correct_idx, "baseline")

        if baseline_argmax_counts is None:
            n_ch = b_stats["n_channels"]
            baseline_argmax_counts = [0] * n_ch
            enriched_argmax_counts = [0] * n_ch

        for cd in b_stats["channel_details"]:
            if cd["rank"] == 0 and cd["spread"] > 0.001:
                baseline_argmax_counts[cd["ch"]] += 1

        # Simple heuristic: pick the option with highest mean signal across channels
        b_mean_per_opt = b_stats["opt_t"].mean(dim=1)
        if b_mean_per_opt.argmax().item() == correct_idx:
            baseline_argmax_pick += 1

        # Enriched: add intermediate to context
        if intermediate is not None:
            enriched_ctx = context + [str(intermediate)]
        else:
            enriched_ctx = context

        e_stats = analyze_signals(wm, enriched_ctx, options, correct_idx, "enriched")

        for cd in e_stats["channel_details"]:
            if cd["rank"] == 0 and cd["spread"] > 0.001:
                enriched_argmax_counts[cd["ch"]] += 1

        e_mean_per_opt = e_stats["opt_t"].mean(dim=1)
        if e_mean_per_opt.argmax().item() == correct_idx:
            enriched_argmax_pick += 1

        # Print detailed signal comparison for first 5
        if trial < 5:
            print(f"\n{'='*70}")
            print(f"Trial {trial+1}: {' '.join(context[:7])}")
            print(f"  Answer: {options[correct_idx]} (idx {correct_idx}), "
                  f"Intermediate: {intermediate}")
            print(f"  Options: {options}")
            print(f"\n  Raw signals per option (baseline context):")
            for i, opt in enumerate(options):
                sig = b_stats["opt_t"][i]
                marker = " <-- CORRECT" if i == correct_idx else ""
                vals = " ".join(f"{v:.3f}" for v in sig.tolist())
                print(f"    {opt:>4}: [{vals}]{marker}")

            print(f"\n  Raw signals per option (with intermediate '{intermediate}' in context):")
            for i, opt in enumerate(options):
                sig = e_stats["opt_t"][i]
                marker = " <-- CORRECT" if i == correct_idx else ""
                vals = " ".join(f"{v:.3f}" for v in sig.tolist())
                print(f"    {opt:>4}: [{vals}]{marker}")

            print(f"\n  Correct-is-argmax channels: baseline={b_stats['correct_is_max_channels']}, "
                  f"enriched={e_stats['correct_is_max_channels']}")

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY ({n_trials} trials)")
    print(f"{'='*70}")

    print(f"\nPer-channel 'correct option is argmax' rate:")
    print(f"  {'Ch':>3} {'Baseline':>10} {'Enriched':>10} {'Delta':>10}")
    for ch in range(len(baseline_argmax_counts)):
        b_rate = baseline_argmax_counts[ch] / n_trials
        e_rate = enriched_argmax_counts[ch] / n_trials
        delta = e_rate - b_rate
        marker = " ***" if abs(delta) > 0.1 else ""
        print(f"  {ch:3d} {b_rate:10.1%} {e_rate:10.1%} {delta:+10.1%}{marker}")

    print(f"\nMean-signal argmax picks correct:")
    print(f"  Baseline: {baseline_argmax_pick}/{n_trials} = {baseline_argmax_pick/n_trials:.1%}")
    print(f"  Enriched: {enriched_argmax_pick}/{n_trials} = {enriched_argmax_pick/n_trials:.1%}")

    # Key question: is there ANY channel where the correct option consistently stands out?
    print(f"\nChannels where correct is argmax >40% of the time:")
    for ch in range(len(baseline_argmax_counts)):
        b_rate = baseline_argmax_counts[ch] / n_trials
        e_rate = enriched_argmax_counts[ch] / n_trials
        if b_rate > 0.4 or e_rate > 0.4:
            print(f"  Ch {ch}: baseline={b_rate:.1%}, enriched={e_rate:.1%}")

    any_good = any(c / n_trials > 0.4 for c in enriched_argmax_counts)
    if not any_good:
        print("  (none)")
        print("\n  >> NO channel reliably discriminates the correct d2 answer.")
        print("  >> The WM signals don't contain enough information for d2.")
    else:
        print("\n  >> Some channels DO discriminate — the AN should be able to learn this.")


if __name__ == "__main__":
    main()
