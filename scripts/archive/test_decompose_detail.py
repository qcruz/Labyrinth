#!/usr/bin/env python3
"""Detailed breakdown of decompose on d2 problems.

For each problem, show:
  - Original context tokens
  - Each sliding window chunk
  - Pivot results per chunk
  - Final enriched context
  - Whether decompose surfaced the intermediate
  - WM signal comparison before/after on each answer option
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

    n_problems = 10

    for trial in range(n_problems):
        env.reset()
        wm.reset_memory()

        context = list(env.context_tokens)
        options = list(env._answer_options)
        correct_idx = env._answer_correct_idx
        correct_answer = env.correct_answer
        intermediate = env._intermediate_value
        working = list(env.working_buffer)

        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        print(f"\n{'='*80}")
        print(f"Problem {trial+1}: {' '.join(context)}")
        print(f"  Correct answer: {correct_answer} (option idx {correct_idx})")
        print(f"  Intermediate value: {intermediate}")
        print(f"  Answer options: {options}")
        print(f"  Working buffer: {working}")

        # Get baseline WM signals
        opt_tokens_list = [[t] for t in options]
        ctx_t_base, opt_t_base = wm.get_compact_state_structured(
            opt_tokens_list, context_tokens=context)

        print(f"\n  --- Baseline WM signals (ch 0-6) ---")
        for i, opt in enumerate(options):
            sig = opt_t_base[i][:7]
            marker = " <-- CORRECT" if i == correct_idx else ""
            vals = " ".join(f"{v:.3f}" for v in sig.tolist())
            print(f"    {opt:>5}: [{vals}]{marker}")

        # Now run decompose step by step
        content = [t for t in context if t and t not in ALL_CONTROL_TOKENS]
        print(f"\n  --- Decompose walkthrough ---")
        print(f"  Content tokens (non-control): {content}")

        window = min(3, len(content))
        all_new = []
        exclude = set(context) | set(working) | set(ALL_CONTROL_TOKENS)

        for i in range(len(content) - window + 1):
            chunk = content[i:i + window]
            try:
                pivots = wm.find_pivot_candidates(chunk, k=5)
            except Exception:
                pivots = []

            new_for_chunk = []
            for token, score in pivots:
                in_exclude = token in exclude
                new_for_chunk.append((token, score, not in_exclude))
                if not in_exclude:
                    all_new.append(token)
                    exclude.add(token)

            chunk_str = " ".join(chunk)
            print(f"\n  Chunk [{chunk_str}]:")
            if not pivots:
                print(f"    (no pivots found)")
            for token, score, is_new in new_for_chunk:
                status = "NEW" if is_new else "already in context"
                print(f"    -> {token:>6} (score {score:.3f}) [{status}]")

        # Show enriched context
        enriched_context = context + all_new[:5]
        print(f"\n  --- Enriched context ---")
        print(f"  Original: {context}")
        print(f"  Added:    {all_new[:5]}")
        print(f"  Full:     {enriched_context}")

        # Check intermediate
        inter_str = str(intermediate) if intermediate is not None else None
        if inter_str and inter_str in all_new:
            print(f"  ** Intermediate '{intermediate}' WAS surfaced by decompose")
        elif inter_str:
            print(f"  ** Intermediate '{intermediate}' was NOT surfaced")

        # Enriched WM signals
        ctx_t_enr, opt_t_enr = wm.get_compact_state_structured(
            opt_tokens_list, context_tokens=enriched_context)

        print(f"\n  --- Enriched WM signals (ch 0-6) ---")
        for i, opt in enumerate(options):
            sig = opt_t_enr[i][:7]
            marker = " <-- CORRECT" if i == correct_idx else ""
            vals = " ".join(f"{v:.3f}" for v in sig.tolist())
            print(f"    {opt:>5}: [{vals}]{marker}")

        # Signal delta
        print(f"\n  --- Signal delta (enriched - baseline, correct option) ---")
        delta = opt_t_enr[correct_idx] - opt_t_base[correct_idx]
        for ch in range(min(14, delta.shape[0])):
            d = delta[ch].item()
            if abs(d) > 0.001:
                print(f"    Ch {ch:2d}: {d:+.4f}")

    print(f"\n{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
