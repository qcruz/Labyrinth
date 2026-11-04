#!/usr/bin/env python3
"""Diagnostic: does decompose-enriched context actually help content selection?

For each d2 problem:
  1. Generate the problem (baseline context)
  2. Get WM compact state for content options → record signal quality
  3. Manually drive decompose on the LHS sub-expression
  4. Get WM compact state again with enriched context → compare

Measures:
  - WM signal discriminability (correct option signal vs distractors)
  - Whether argmax of AN logits picks correct answer
  - Whether the intermediate value appears in decompose results
"""

import sys, os, random, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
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


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def get_signal_stats(wm, context_tokens, answer_options, correct_idx):
    """Get WM compact state for content options and return signal quality metrics."""
    opt_tokens = [[t] for t in answer_options]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context_tokens)

    # opt_t shape: [num_options, num_channels]
    # Compare correct option signal vs distractor mean
    correct_signal = opt_t[correct_idx]
    distractor_mask = torch.ones(len(answer_options), dtype=torch.bool)
    distractor_mask[correct_idx] = False
    distractor_signals = opt_t[distractor_mask]
    distractor_mean = distractor_signals.mean(dim=0)

    # Per-channel difference (correct - distractor mean)
    diff = correct_signal - distractor_mean

    # Overall discriminability: L2 norm of difference
    discriminability = diff.norm().item()

    # Signal magnitude on correct option
    correct_magnitude = correct_signal.norm().item()

    return {
        "ctx_t": ctx_t,
        "opt_t": opt_t,
        "correct_signal": correct_signal,
        "distractor_mean": distractor_mean,
        "per_channel_diff": diff,
        "discriminability": discriminability,
        "correct_magnitude": correct_magnitude,
    }


def run_decompose(wm, context_tokens, working_buffer):
    """Manually drive decompose: sliding window over context, pivot-search each chunk."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return context_tokens, working_buffer, [], False

    window = min(3, len(content))
    all_results = []
    intermediate_found = False
    exclude = set(context_tokens) | set(working_buffer) | set(ALL_CONTROL_TOKENS)

    # Try ALL chunks (not just 5) for diagnostic purposes
    for i in range(len(content) - window + 1):
        chunk = content[i:i + window]
        try:
            pivots = wm.find_pivot_candidates(chunk, k=5)
        except Exception:
            continue

        for token, score in pivots:
            if token not in exclude:
                all_results.append((token, score, chunk))
                exclude.add(token)

    # Add results to context
    new_tokens = [t for t, s, c in all_results[:5]]
    enriched_context = context_tokens + new_tokens if new_tokens else context_tokens
    enriched_buffer = working_buffer + new_tokens

    return enriched_context, enriched_buffer, all_results, len(new_tokens) > 0


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    wm.register_control_tokens(ALL_CONTROL_TOKENS)

    env = EquivalenceProofEnv(difficulty=2, max_rounds=1, max_steps_per_round=10,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm, an=an)

    n_trials = 100
    baseline_correct = 0
    enriched_correct = 0
    baseline_discrim_sum = 0.0
    enriched_discrim_sum = 0.0
    decompose_surfaced = 0
    intermediate_in_results = 0

    print(f"\nRunning {n_trials} d2 problems: baseline vs decompose-enriched context\n")
    print(f"{'#':>3} {'Problem':<25} {'Answer':>6} {'Inter':>5} "
          f"{'B-disc':>7} {'E-disc':>7} {'B-pick':>6} {'E-pick':>6} {'Decomp results'}")
    print("-" * 110)

    for trial in range(n_trials):
        env.reset()
        wm.reset_memory()

        # Get problem state
        context = list(env.context_tokens)
        answer_options = list(env._answer_options)
        correct_idx = env._answer_correct_idx
        correct_answer = env.correct_answer
        intermediate = env._intermediate_value

        # Feed problem tokens to WM
        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        # === BASELINE: WM signals without decompose ===
        baseline_stats = get_signal_stats(wm, context, answer_options, correct_idx)

        # AN pick on baseline
        with torch.no_grad():
            logits_b, _ = an((baseline_stats["ctx_t"], baseline_stats["opt_t"]))
            pick_b = logits_b.argmax().item()

        # === ENRICHED: run decompose, then get WM signals ===
        enriched_ctx, enriched_buf, decomp_results, found_anything = \
            run_decompose(wm, context, list(env.working_buffer))

        enriched_stats = get_signal_stats(wm, enriched_ctx, answer_options, correct_idx)

        # AN pick on enriched
        with torch.no_grad():
            logits_e, _ = an((enriched_stats["ctx_t"], enriched_stats["opt_t"]))
            pick_e = logits_e.argmax().item()

        # Check if intermediate was surfaced
        inter_str = str(intermediate) if intermediate is not None else None
        inter_found = inter_str is not None and any(
            t == inter_str for t, s, c in decomp_results)

        # Tally
        if pick_b == correct_idx:
            baseline_correct += 1
        if pick_e == correct_idx:
            enriched_correct += 1
        baseline_discrim_sum += baseline_stats["discriminability"]
        enriched_discrim_sum += enriched_stats["discriminability"]
        if found_anything:
            decompose_surfaced += 1
        if inter_found:
            intermediate_in_results += 1

        # Print details for first 30 and every 10th after
        if trial < 30 or trial % 10 == 0:
            prob_str = " ".join(context[:7])
            result_tokens = [f"{t}({s:.2f})" for t, s, c in decomp_results[:3]]
            b_mark = "Y" if pick_b == correct_idx else "N"
            e_mark = "Y" if pick_e == correct_idx else "N"
            inter_mark = str(intermediate) if intermediate else "-"
            print(f"{trial+1:3d} {prob_str:<25} {correct_answer:>6} {inter_mark:>5} "
                  f"{baseline_stats['discriminability']:>7.3f} "
                  f"{enriched_stats['discriminability']:>7.3f} "
                  f"{b_mark:>6} {e_mark:>6}  {' '.join(result_tokens)}")

    print("-" * 110)
    print(f"\nResults ({n_trials} trials):")
    print(f"  Baseline accuracy:   {baseline_correct}/{n_trials} = {baseline_correct/n_trials:.1%}")
    print(f"  Enriched accuracy:   {enriched_correct}/{n_trials} = {enriched_correct/n_trials:.1%}")
    print(f"  Baseline avg discrim: {baseline_discrim_sum/n_trials:.4f}")
    print(f"  Enriched avg discrim: {enriched_discrim_sum/n_trials:.4f}")
    print(f"  Decompose surfaced tokens: {decompose_surfaced}/{n_trials}")
    print(f"  Intermediate in results:   {intermediate_in_results}/{n_trials}")

    delta_acc = (enriched_correct - baseline_correct) / n_trials
    delta_disc = (enriched_discrim_sum - baseline_discrim_sum) / n_trials
    print(f"\n  Delta accuracy:       {delta_acc:+.1%}")
    print(f"  Delta discriminability: {delta_disc:+.4f}")

    if delta_acc > 0.05:
        print("\n  >> Decompose context HELPS content selection")
    elif delta_acc < -0.05:
        print("\n  >> Decompose context HURTS content selection")
    else:
        print("\n  >> Decompose context has MINIMAL effect on content selection")


if __name__ == "__main__":
    main()
