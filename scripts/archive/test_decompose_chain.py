#!/usr/bin/env python3
"""Decompose as attention: combinatorial recombination of context tokens.

Now decompose generates all pairs and triples from context, pivot-searches
each combination. Tests whether this surfaces the correct answer.

Multi-pass: each pass adds tokens, expanding what the next pass can combine.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from itertools import combinations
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


def decompose_pass(wm, context_tokens, working_buffer):
    """One pass of combinatorial decompose on context tokens."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return context_tokens, working_buffer, []

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    if len(combos) > 30:
        combos = random.sample(combos, 30)

    exclude = set(context_tokens) | set(working_buffer) | set(ALL_CONTROL_TOKENS)
    new_tokens = []
    all_pivots = []

    for combo in combos:
        try:
            pivots = wm.find_pivot_candidates(list(combo), k=3)
        except Exception:
            continue
        for token, score in pivots:
            all_pivots.append((token, score, list(combo)))
            if token not in exclude:
                new_tokens.append((token, score, list(combo)))
                exclude.add(token)
        if len(new_tokens) >= 5:
            break

    ctx = list(context_tokens)
    buf = list(working_buffer)
    added = [t for t, s, c in new_tokens]
    if added:
        ctx = ctx + added
        buf = buf + added

    return ctx, buf, new_tokens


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
    # Track per-pass cumulative stats
    max_passes = 3
    stats = {p: {"answer": 0, "near": 0, "inter": 0} for p in range(1, max_passes + 1)}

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

        printing = trial < detail_count
        if printing:
            print(f"\n{'='*80}")
            print(f"Problem {trial+1}: {' '.join(context)}")
            print(f"  Answer: {correct_answer}, Intermediate: {intermediate}")
            print(f"  Options: {options} (correct idx {correct_idx})")

        ctx = list(context)
        buf = list(working)
        all_surfaced = set()

        for p in range(1, max_passes + 1):
            ctx, buf, new_tokens = decompose_pass(wm, ctx, buf)
            pass_surfaced = set(t for t, s, c in new_tokens)
            all_surfaced |= pass_surfaced

            if printing:
                print(f"\n  Pass {p} — context has {len([t for t in ctx if t not in ALL_CONTROL_TOKENS])} content tokens")
                if new_tokens:
                    for t, s, c in new_tokens:
                        combo_str = " + ".join(c)
                        marker = ""
                        if t == answer_str:
                            marker = " <<< ANSWER"
                        elif t == str(intermediate):
                            marker = " <<< INTERMEDIATE"
                        print(f"    [{combo_str}] → {t} ({s:.3f}){marker}")
                else:
                    print(f"    (nothing new)")
                print(f"    Context: {ctx}")

            has_answer = answer_str in all_surfaced
            has_near = any(
                t.lstrip('-').isdigit() and abs(int(t) - correct_answer) <= 1
                for t in all_surfaced if t.lstrip('-').isdigit()
            )
            has_inter = intermediate is not None and str(intermediate) in all_surfaced

            if has_answer: stats[p]["answer"] += 1
            if has_near: stats[p]["near"] += 1
            if has_inter: stats[p]["inter"] += 1

        if printing:
            print(f"    All surfaced: {sorted(all_surfaced)}")
            if answer_str in all_surfaced:
                print(f"    >> ANSWER FOUND")
            elif str(intermediate) in all_surfaced:
                print(f"    >> intermediate only")
            else:
                print(f"    >> nothing useful")

    print(f"\n{'='*80}")
    print(f"SUMMARY ({n_trials} trials) — Combinatorial decompose")
    print(f"{'='*80}")
    print(f"{'':>20} {'Pass 1':>10} {'Pass 2':>10} {'Pass 3':>10}")
    print(f"  Answer surfaced:  {stats[1]['answer']:>8}/{n_trials}  {stats[2]['answer']:>8}/{n_trials}  {stats[3]['answer']:>8}/{n_trials}")
    print(f"  Answer ±1:        {stats[1]['near']:>8}/{n_trials}  {stats[2]['near']:>8}/{n_trials}  {stats[3]['near']:>8}/{n_trials}")
    print(f"  Intermediate:     {stats[1]['inter']:>8}/{n_trials}  {stats[2]['inter']:>8}/{n_trials}  {stats[3]['inter']:>8}/{n_trials}")


if __name__ == "__main__":
    main()
