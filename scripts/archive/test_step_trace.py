#!/usr/bin/env python3
"""Step-by-step trace: exactly what the AN sees at each decision point.

Manually walks two specific d2 problems through the full control flow,
printing the exact context buffer, options, and WM compact state tensors
at every step.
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


def print_compact_state(wm, option_tokens, context_tokens, label=""):
    """Print the full compact state the AN would receive."""
    opt_tok_nested = [[t] for t in option_tokens] if option_tokens and isinstance(option_tokens[0], str) else option_tokens
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tok_nested, context_tokens=context_tokens)

    print(f"\n  [{label}] AN input tensors:")
    print(f"    context tensor shape: {ctx_t.shape}  (fixed context vector)")
    print(f"    options tensor shape: {opt_t.shape}  ({opt_t.shape[0]} options x {opt_t.shape[1]} channels)")
    print(f"    context tensor: [{' '.join(f'{v:.3f}' for v in ctx_t.tolist())}]")
    print(f"\n    Per-option signals:")
    ch_names = ["blend", "recency", "freq", "edge_w", "neighbor", "multihop",
                "pivot", "act_spread", "confidence", "decay", "norm_degree",
                "pagerank", "seq_cooc", "ctrl_id"]
    for i, opt in enumerate(option_tokens if isinstance(option_tokens[0], str) else [str(o) for o in option_tokens]):
        sig = opt_t[i]
        print(f"      Option {i} '{opt}':")
        for ch in range(min(len(ch_names), sig.shape[0])):
            v = sig[ch].item()
            if v > 0.001:
                print(f"        ch{ch:2d} {ch_names[ch]:>12}: {v:.4f}")
    return ctx_t, opt_t


def trace_problem(wm, env, seed, label):
    """Trace a single problem through every step the AN would take."""
    random.seed(seed)
    env.reset()
    wm.reset_memory()

    context = list(env.context_tokens)
    options = list(env._answer_options)
    correct_idx = env._answer_correct_idx
    correct_answer = env.correct_answer
    intermediate = env._intermediate_value
    working = list(env.working_buffer)

    print(f"\n{'='*80}")
    print(f"PROBLEM: {label}")
    print(f"{'='*80}")
    print(f"  Expression: {' '.join(context)}")
    print(f"  Correct answer: {correct_answer} (option index {correct_idx})")
    print(f"  Intermediate value: {intermediate}")
    print(f"  Answer options: {options}")
    print(f"  Initial working buffer: {working}")

    # Feed problem tokens to WM
    tokens = env.get_problem_tokens()
    print(f"\n  Problem tokens fed to WM: {tokens}")
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    # ── STEP 1: AN sees control token options ──
    print(f"\n{'─'*60}")
    print(f"  STEP 1: Initial state — AN chooses a control token")
    print(f"{'─'*60}")
    print(f"  context_tokens: {env.context_tokens}")
    print(f"  options (controls): {env.options}")

    # Show what the AN sees for each control option
    ctrl_options = list(env.options)
    print_compact_state(wm, ctrl_options, env.context_tokens, "Control selection")

    # ── Simulate: AN picks decompose ──
    if "decompose" in ctrl_options:
        decompose_idx = ctrl_options.index("decompose")
        print(f"\n  >> AN picks: decompose (index {decompose_idx})")
        obs, reward, done, info = env.step(decompose_idx)
        print(f"  >> Reward: {reward}")
        print(f"  >> Info: { {k:v for k,v in info.items() if k[0] != '_'} }")

        # ── STEP 2: AN sees decompose chunks ──
        print(f"\n{'─'*60}")
        print(f"  STEP 2: Decompose query — AN picks which chunk to resolve")
        print(f"{'─'*60}")
        print(f"  context_tokens: {env.context_tokens}")
        print(f"  options (chunks): {env.options}")

        chunk_options = list(env.options)
        print_compact_state(wm, chunk_options, env.context_tokens, "Chunk selection")

        # Pick the LHS chunk (first one, which is typically "a op b")
        print(f"\n  >> AN picks chunk 0: '{chunk_options[0]}'")
        obs, reward, done, info = env.step(0)
        print(f"  >> Reward: {reward}")
        print(f"  >> Decompose results: {info.get('decompose_results', [])}")
        print(f"  >> Decompose pivots: {info.get('decompose_pivots', [])}")
        print(f"  >> Context after decompose: {env.context_tokens}")
        print(f"  >> Working buffer after: {env.working_buffer}")

    # ── STEP 3: AN picks optionState ──
    print(f"\n{'─'*60}")
    print(f"  STEP 3: AN chooses optionState")
    print(f"{'─'*60}")
    print(f"  context_tokens: {env.context_tokens}")
    print(f"  options (controls): {env.options}")

    ctrl_options = list(env.options)
    if "optionState" in ctrl_options:
        os_idx = ctrl_options.index("optionState")
        print(f"\n  >> AN picks: optionState (index {os_idx})")
        obs, reward, done, info = env.step(os_idx)
        print(f"  >> Reward: {reward}")
        print(f"  >> Pending content: {env._pending_content}")
        print(f"  >> Pending correct idx: {env._pending_correct_idx}")
        print(f"  >> Pre-option context (saved for submit): {env._pre_option_context}")
        print(f"  >> Context after optionState: {env.context_tokens}")

    # ── STEP 4: AN picks submit — triggers content selection ──
    print(f"\n{'─'*60}")
    print(f"  STEP 4: AN chooses submit — triggers content selection")
    print(f"{'─'*60}")
    print(f"  context_tokens: {env.context_tokens}")
    print(f"  options (controls): {env.options}")

    ctrl_options = list(env.options)
    if "submit" in ctrl_options:
        # Before stepping, show what the content selection will see
        print(f"\n  Content selection uses:")
        print(f"    select_ctx (pre-option context): {env._pre_option_context}")
        print(f"    content options: {env._pending_content}")
        print(f"    correct idx: {env._pending_correct_idx}")

        # Show the actual content selection compact state
        select_ctx = env._pre_option_context or env.context_tokens
        content_opts = list(env._pending_content)
        print_compact_state(wm, content_opts, select_ctx, "Content selection at submit")

        submit_idx = ctrl_options.index("submit")
        print(f"\n  >> AN picks: submit (index {submit_idx})")
        obs, reward, done, info = env.step(submit_idx)
        print(f"  >> Reward: {reward}")
        print(f"  >> Selected: {info.get('content_selected')}")
        print(f"  >> Correct: {info.get('correct')}")
        print(f"  >> Expected: {options[correct_idx]}")

    # ── Now do the SAME problem WITHOUT decompose ──
    print(f"\n\n{'─'*60}")
    print(f"  COMPARISON: Same problem, skip straight to optionState→submit")
    print(f"{'─'*60}")

    random.seed(seed)
    env.reset()
    wm.reset_memory()
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    print(f"  context_tokens: {env.context_tokens}")

    # optionState
    ctrl_options = list(env.options)
    if "optionState" in ctrl_options:
        os_idx = ctrl_options.index("optionState")
        obs, reward, done, info = env.step(os_idx)

    # submit with content selection
    ctrl_options = list(env.options)
    if "submit" in ctrl_options:
        select_ctx = env._pre_option_context or env.context_tokens
        content_opts = list(env._pending_content)
        print(f"\n  Content selection (no decompose):")
        print(f"    select_ctx: {select_ctx}")
        print(f"    content options: {content_opts}")
        print_compact_state(wm, content_opts, select_ctx, "Content selection WITHOUT decompose")

        submit_idx = ctrl_options.index("submit")
        obs, reward, done, info = env.step(submit_idx)
        print(f"\n  >> Selected: {info.get('content_selected')}")
        print(f"  >> Correct: {info.get('correct')}")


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

    # Problem 3 from prior run: 15 - 2 = ? - 1, answer 14, intermediate 13
    # seed that produces this: we need to find it
    # Let's just trace the first two problems with seed 42
    # and manually identify which seeds give us the problems we want

    # Find seeds for our target problems
    target_problems = [
        ("15 - 2 = ? - 1", None),  # answer 14, intermediate 13
        ("10 - 8 = ? - 11", None),  # answer 13, intermediate 2
    ]

    print("\nSearching for target problem seeds...")
    found = {}
    for seed in range(1000):
        random.seed(seed)
        env.reset()
        ctx_str = " ".join(env.context_tokens)
        for target, _ in target_problems:
            if ctx_str == target and target not in found:
                found[target] = seed
                print(f"  Found '{target}' at seed {seed}")
        if len(found) == len(target_problems):
            break

    if not found:
        print("  Exact problems not found, using first two with seed 42")
        # Just trace two representative problems
        trace_problem(wm, env, 42, "Problem A (seed 42)")
        trace_problem(wm, env, 43, "Problem B (seed 43)")
    else:
        for target, _ in target_problems:
            if target in found:
                trace_problem(wm, env, found[target], f"{target}")

    print(f"\n{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
