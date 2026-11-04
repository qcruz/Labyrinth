#!/usr/bin/env python3
"""Two-pass decompose: does a second pass on enriched context surface the answer?

Pass 1: decompose on original context → surfaces intermediate
Pass 2: decompose on enriched context → should combine intermediate with RHS operands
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


def decompose_pass(wm, context_tokens, working_buffer, pass_label=""):
    """Run decompose on ALL sliding window chunks, return enriched context."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return context_tokens, working_buffer, []

    window = min(3, len(content))
    steps = []
    ctx = list(context_tokens)
    buf = list(working_buffer)
    exclude = set(ctx) | set(buf) | set(ALL_CONTROL_TOKENS)

    for i in range(len(content) - window + 1):
        chunk = content[i:i + window]
        try:
            pivots = wm.find_pivot_candidates(chunk, k=5)
        except Exception:
            pivots = []

        new_tokens = []
        for token, score in pivots:
            if token not in exclude:
                new_tokens.append((token, score))
                exclude.add(token)
            if len(new_tokens) >= 3:
                break

        if new_tokens:
            added = [t for t, s in new_tokens]
            ctx = ctx + added
            buf = buf + added

        steps.append({
            "chunk": chunk,
            "chunk_str": " ".join(chunk),
            "new_tokens": new_tokens,
        })

    return ctx, buf, steps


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

    n_trials = 100
    # After pass 1
    p1_answer = 0
    p1_near = 0
    p1_intermediate = 0
    # After pass 2
    p2_answer = 0
    p2_near = 0
    p2_new_answer = 0  # found in pass 2 but not pass 1

    detail_count = 15

    for trial in range(n_trials):
        random.seed(trial + 100)
        env.reset()
        wm.reset_memory()

        context = list(env.context_tokens)
        options = list(env._answer_options)
        correct_idx = env._answer_correct_idx
        correct_answer = env.correct_answer
        intermediate = env._intermediate_value
        working = list(env.working_buffer)
        answer_str = str(correct_answer)

        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        # Pass 1
        ctx1, buf1, steps1 = decompose_pass(wm, context, working, "Pass 1")
        surfaced1 = set()
        for step in steps1:
            for t, s in step["new_tokens"]:
                surfaced1.add(t)

        has_answer_1 = answer_str in surfaced1
        has_near_1 = any(
            t.lstrip('-').isdigit() and abs(int(t) - correct_answer) <= 1
            for t in surfaced1 if t.lstrip('-').isdigit()
        )
        has_inter_1 = intermediate is not None and str(intermediate) in surfaced1

        if has_answer_1: p1_answer += 1
        if has_near_1: p1_near += 1
        if has_inter_1: p1_intermediate += 1

        # Pass 2: decompose on enriched context
        ctx2, buf2, steps2 = decompose_pass(wm, ctx1, buf1, "Pass 2")
        surfaced2 = set()
        for step in steps2:
            for t, s in step["new_tokens"]:
                surfaced2.add(t)

        all_surfaced = surfaced1 | surfaced2
        has_answer_2 = answer_str in all_surfaced
        has_near_2 = any(
            t.lstrip('-').isdigit() and abs(int(t) - correct_answer) <= 1
            for t in all_surfaced if t.lstrip('-').isdigit()
        )

        if has_answer_2: p2_answer += 1
        if has_near_2: p2_near += 1
        if has_answer_2 and not has_answer_1: p2_new_answer += 1

        if trial < detail_count:
            print(f"\n{'='*80}")
            print(f"Problem {trial+1}: {' '.join(context)}")
            print(f"  Answer: {correct_answer}, Intermediate: {intermediate}, Options: {options}")

            print(f"\n  PASS 1 (original context):")
            for step in steps1:
                added = [f"{t}({s:.2f})" for t, s in step["new_tokens"]]
                if added:
                    print(f"    [{step['chunk_str']}] → {' '.join(added)}")
            print(f"    Context after P1: {ctx1}")
            print(f"    Surfaced: {sorted(surfaced1)}")
            p1_mark = "ANSWER" if has_answer_1 else ("intermediate" if has_inter_1 else "nothing")
            print(f"    >> {p1_mark}")

            print(f"\n  PASS 2 (enriched context):")
            p2_productive = [s for s in steps2 if s["new_tokens"]]
            if not p2_productive:
                print(f"    (no new tokens from pass 2)")
            for step in p2_productive:
                added = [f"{t}({s:.2f})" for t, s in step["new_tokens"]]
                print(f"    [{step['chunk_str']}] → {' '.join(added)}")
            print(f"    Context after P2: {ctx2}")
            print(f"    New in P2: {sorted(surfaced2)}")
            if has_answer_2 and not has_answer_1:
                print(f"    >> ANSWER '{answer_str}' FOUND IN PASS 2!")
            elif has_answer_2:
                print(f"    >> answer already found in pass 1")
            elif has_near_2:
                print(f"    >> near-answer (±1) present")
            else:
                print(f"    >> answer still not surfaced")

    print(f"\n{'='*80}")
    print(f"SUMMARY ({n_trials} trials)")
    print(f"{'='*80}")
    print(f"                        Pass 1    Pass 1+2    Delta")
    print(f"  Answer surfaced:    {p1_answer:4d}/{n_trials}    {p2_answer:4d}/{n_trials}    +{p2_new_answer}")
    print(f"  Answer ±1:          {p1_near:4d}/{n_trials}    {p2_near:4d}/{n_trials}")
    print(f"  Intermediate (P1):  {p1_intermediate:4d}/{n_trials}")
    print(f"\n  Pass 2 newly found {p2_new_answer} answers that pass 1 missed.")
    total_rate = p2_answer / n_trials
    print(f"  Combined answer surface rate: {total_rate:.0%}")


if __name__ == "__main__":
    main()
