#!/usr/bin/env python3
"""Detailed trace: what the AN sees at each step, with signal quality on
both answer options AND context tokens.

Shows exactly what information is available at each decision point,
and what a context-scanning submit would see vs the current option-picking submit.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from itertools import combinations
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
    an = TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())
    return an


def get_token_signals(wm, context_tokens, tokens_to_evaluate):
    """Get WM signals for each token evaluated against context."""
    opt_tokens = [[t] for t in tokens_to_evaluate]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context_tokens)
    return ctx_t, opt_t


def print_token_signals(wm, context, tokens, label, correct_answer=None,
                        ch_names=None):
    """Print WM signal summary for tokens evaluated against context."""
    if not ch_names:
        ch_names = ["blend", "recncy", "freq", "edge_w", "neigh", "mhop",
                    "pivot", "actsp", "conf", "decay", "ndeg", "prank",
                    "seqco", "ctrlid"]

    ctx_t, opt_t = get_token_signals(wm, context, tokens)

    # Mean signal magnitude per token
    print(f"\n  [{label}] Signals for {len(tokens)} tokens against context:")
    print(f"  Context: {context}")
    print(f"  {'Token':>8}  {'magnitude':>9}  {'blend':>6} {'neigh':>6} "
          f"{'pivot':>6} {'seqco':>6}  note")

    correct_str = str(correct_answer) if correct_answer is not None else None
    for i, tok in enumerate(tokens):
        sig = opt_t[i]
        mag = sig.norm().item()
        blend = sig[0].item()
        neigh = sig[4].item()
        pivot = sig[6].item()
        seqco = sig[12].item() if sig.shape[0] > 12 else 0.0

        note = ""
        if correct_str and tok == correct_str:
            note = "<< ANSWER"
        elif tok in ALL_CONTROL_TOKENS:
            note = "(control)"

        print(f"  {tok:>8}  {mag:9.4f}  {blend:6.3f} {neigh:6.3f} "
              f"{pivot:6.3f} {seqco:6.3f}  {note}")

    return ctx_t, opt_t


def decompose_pass(wm, context_tokens, working_buffer):
    """One combinatorial decompose pass."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return context_tokens, working_buffer, []

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    if len(combos) > 30:
        combos = random.sample(combos, 30)

    exclude = set(context_tokens) | set(working_buffer) | set(ALL_CONTROL_TOKENS)
    results = []

    for combo in combos:
        try:
            pivots = wm.find_pivot_candidates(list(combo), k=3)
        except Exception:
            continue
        for token, score in pivots:
            if token not in exclude:
                results.append((token, score, list(combo)))
                exclude.add(token)
        if len(results) >= 5:
            break

    ctx = list(context_tokens)
    buf = list(working_buffer)
    added = [t for t, s, c in results]
    if added:
        ctx = ctx + added
        buf = buf + added

    return ctx, buf, results


def trace_problem(wm, an, seed):
    """Full step-by-step trace of a d2 problem."""
    random.seed(seed)

    env = EquivalenceProofEnv(difficulty=2, max_rounds=1, max_steps_per_round=10,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm, an=an)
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
    print(f"Problem: {' '.join(context)}")
    print(f"Answer: {correct_answer} (idx {correct_idx}), Intermediate: {intermediate}")
    print(f"Options: {options}")
    print(f"Working buffer: {working}")

    # ── STEP 0: Baseline — signal quality on answer options with original context ──
    print(f"\n{'─'*60}")
    print(f"BASELINE: Answer option signals with original context")
    print_token_signals(wm, context, options, "Answer options (baseline)",
                        correct_answer)

    # Also show signals on ALL content tokens in context
    content = [t for t in context if t and t not in ALL_CONTROL_TOKENS]
    print_token_signals(wm, context, content, "Context tokens (self-signal)",
                        correct_answer)

    # ── STEP 1: Decompose pass 1 ──
    ctx1, buf1, results1 = decompose_pass(wm, context, working)

    print(f"\n{'─'*60}")
    print(f"DECOMPOSE PASS 1:")
    if results1:
        for t, s, c in results1:
            combo_str = " + ".join(c)
            marker = " <<< ANSWER" if t == str(correct_answer) else ""
            marker = marker or (" <<< INTERMEDIATE" if t == str(intermediate) else "")
            print(f"  [{combo_str}] → {t} ({s:.3f}){marker}")
    else:
        print(f"  (nothing new)")

    print(f"\n  Context after pass 1: {ctx1}")

    # Signal quality on answer options with enriched context
    print_token_signals(wm, ctx1, options, "Answer options (after pass 1)",
                        correct_answer)

    # Signal quality on ALL context tokens (what context-scanning would see)
    content1 = [t for t in ctx1 if t and t not in ALL_CONTROL_TOKENS]
    # Only show unique numeric tokens (potential answers)
    numeric = []
    seen = set()
    for t in content1:
        if t.lstrip('-').isdigit() and t not in seen:
            numeric.append(t)
            seen.add(t)

    print_token_signals(wm, ctx1, numeric, "All numeric tokens in context",
                        correct_answer)

    # ── STEP 2: Decompose pass 2 ──
    ctx2, buf2, results2 = decompose_pass(wm, ctx1, buf1)

    print(f"\n{'─'*60}")
    print(f"DECOMPOSE PASS 2:")
    if results2:
        for t, s, c in results2:
            combo_str = " + ".join(c)
            marker = " <<< ANSWER" if t == str(correct_answer) else ""
            marker = marker or (" <<< INTERMEDIATE" if t == str(intermediate) else "")
            print(f"  [{combo_str}] → {t} ({s:.3f}){marker}")
    else:
        print(f"  (nothing new)")

    print(f"\n  Context after pass 2: {ctx2}")

    # Signal on answer options
    print_token_signals(wm, ctx2, options, "Answer options (after pass 2)",
                        correct_answer)

    # All numeric in context
    numeric2 = []
    seen2 = set()
    for t in ctx2:
        if t not in ALL_CONTROL_TOKENS and t.lstrip('-').isdigit() and t not in seen2:
            numeric2.append(t)
            seen2.add(t)

    print_token_signals(wm, ctx2, numeric2, "All numeric tokens in context",
                        correct_answer)

    # ── Key question: would a context-scanning submit find the answer? ──
    print(f"\n{'─'*60}")
    print(f"ANALYSIS:")

    # Rank numeric tokens by signal magnitude
    ctx_t, opt_t = get_token_signals(wm, ctx2, numeric2)
    mags = [(numeric2[i], opt_t[i].norm().item()) for i in range(len(numeric2))]
    mags.sort(key=lambda x: -x[1])

    print(f"  Numeric tokens ranked by signal magnitude:")
    for rank, (tok, mag) in enumerate(mags):
        marker = " <<< ANSWER" if tok == str(correct_answer) else ""
        print(f"    #{rank+1}: {tok:>6} (mag={mag:.4f}){marker}")

    answer_rank = next((i for i, (t, _) in enumerate(mags)
                        if t == str(correct_answer)), -1)
    if answer_rank >= 0:
        print(f"\n  Answer '{correct_answer}' is ranked #{answer_rank+1} "
              f"out of {len(mags)} numeric tokens")
        if answer_rank == 0:
            print(f"  >> Context-scanning submit would pick CORRECTLY")
        else:
            print(f"  >> Context-scanning submit would pick '{mags[0][0]}' "
                  f"(wrong, distance={abs(int(mags[0][0]) - correct_answer)})")
    else:
        print(f"\n  Answer '{correct_answer}' is NOT in context")


def main():
    random.seed(42)
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    wm.register_control_tokens(ALL_CONTROL_TOKENS)

    an = build_an(wm)

    # Trace 5 representative problems
    for seed in [100, 101, 102, 103, 104]:
        trace_problem(wm, an, seed)

    print(f"\n{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
