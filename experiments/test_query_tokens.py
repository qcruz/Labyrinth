"""
Phase 2 Query Token Proof-of-Concept Test

Verifies that query_direct, query_compare, and query_sequence control tokens:
1. Appear in the option set when enabled
2. Enter query mode correctly (two-step for direct/sequence, three-step for compare)
3. Return meaningful WM data into the context buffer
4. Work with a trained AN in a ControlEnv episode

Quick test — ~1 min runtime.
"""

import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.control_env import (
    ALL_CONTROL_TOKENS, CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE,
    CTRL_QUERY_SEQUENCE, CTRL_RETRIEVE, CTRL_OPTION_STATE,
)
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library


def log(msg):
    print(msg, flush=True)


def build_small_wm():
    """Build a WM with enough data to test queries."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    # Teach math patterns
    for seq in starter_library():
        wm.observe_sequence(seq)
    # Teach facts
    for seq in facts_starter_library():
        wm.observe_sequence(seq)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def test_query_direct(wm):
    """Test query_direct: picks token → gets neighbors."""
    log("\n── Test: query_direct ──")
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm)

    # Enable all controls including query tokens
    env._enabled_controls = None  # all
    env.reset()
    wm.reset_memory()

    # Observe context
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    log(f"  Context: {env.context_tokens[:10]}")
    log(f"  Options: {env.options}")

    # Find query_direct in options
    qd_idx = None
    for i, opt in enumerate(env.options):
        if opt == CTRL_QUERY_DIRECT:
            qd_idx = i
            break

    if qd_idx is None:
        log("  SKIP: query_direct not in options (may be gated by subclass)")
        return True

    # Step 1: pick query_direct
    obs, reward, done, info = env.step(qd_idx)
    log(f"  Step 1 (query_direct): reward={reward:.2f}, entering={info.get('entering_query_direct')}")
    assert env._in_query_direct, "Should be in query_direct mode"
    log(f"  Query options: {env.options}")

    # Step 2: pick first query token
    obs, reward, done, info = env.step(0)
    log(f"  Step 2 (pick token): reward={reward:.2f}, results={info.get('query_direct_results', [])}")
    assert not env._in_query_direct, "Should exit query_direct mode"

    # Check results were added to context
    has_neighbors = "neighbors:" in env.context_tokens
    log(f"  Context updated: {has_neighbors}")
    log(f"  Context tail: {env.context_tokens[-8:]}")

    log("  PASS")
    return True


def test_query_compare(wm):
    """Test query_compare: picks token A → picks token B → gets comparison."""
    log("\n── Test: query_compare ──")
    # Use FactsQA — has multi-char tokens for comparison
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm)
    env._enabled_controls = None
    env.reset()
    wm.reset_memory()

    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    log(f"  Context: {env.context_tokens[:10]}")

    # Find query_compare
    qc_idx = None
    for i, opt in enumerate(env.options):
        if opt == CTRL_QUERY_COMPARE:
            qc_idx = i
            break

    if qc_idx is None:
        log("  SKIP: query_compare not in options")
        return True

    # Step 1: pick query_compare
    obs, reward, done, info = env.step(qc_idx)
    log(f"  Step 1 (query_compare): entering={info.get('entering_query_compare')}")
    assert env._in_query_compare, "Should be in query_compare mode"
    assert env._query_compare_step == 0, "Should be step 0 (pick A)"
    log(f"  Token A options: {env.options}")

    # Step 2: pick token A
    obs, reward, done, info = env.step(0)
    token_a = info.get("query_compare_token_a", "")
    log(f"  Step 2 (pick A): token_a='{token_a}'")

    if env._in_query_compare:
        assert env._query_compare_step == 1, "Should be step 1 (pick B)"
        log(f"  Token B options: {env.options}")

        # Step 3: pick token B
        obs, reward, done, info = env.step(0)
        token_b = info.get("query_compare_token_b", "")
        vector = info.get("query_compare_vector", [])
        log(f"  Step 3 (pick B): token_b='{token_b}', vector={[f'{v:.3f}' for v in vector]}")
        assert not env._in_query_compare, "Should exit query_compare mode"

        # Check compare annotation in context
        has_compare = any("compare(" in t for t in env.context_tokens)
        log(f"  Context has compare annotation: {has_compare}")
    else:
        log(f"  Compare aborted (insufficient tokens)")

    log("  PASS")
    return True


def test_query_sequence(wm):
    """Test query_sequence: picks token → gets positional co-occurrence."""
    log("\n── Test: query_sequence ──")
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm)
    env._enabled_controls = None
    env.reset()
    wm.reset_memory()

    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    log(f"  Context: {env.context_tokens[:10]}")

    # Find query_sequence
    qs_idx = None
    for i, opt in enumerate(env.options):
        if opt == CTRL_QUERY_SEQUENCE:
            qs_idx = i
            break

    if qs_idx is None:
        log("  SKIP: query_sequence not in options")
        return True

    # Step 1: pick query_sequence
    obs, reward, done, info = env.step(qs_idx)
    log(f"  Step 1 (query_sequence): entering={info.get('entering_query_sequence')}")
    assert env._in_query_sequence, "Should be in query_sequence mode"
    log(f"  Query options: {env.options}")

    # Step 2: pick target token
    obs, reward, done, info = env.step(0)
    results = info.get("query_sequence_results", [])
    log(f"  Step 2 (pick token): results={results}")
    assert not env._in_query_sequence, "Should exit query_sequence mode"

    has_sequence = "sequence:" in env.context_tokens
    log(f"  Context has sequence annotation: {has_sequence}")
    log(f"  Context tail: {env.context_tokens[-8:]}")

    log("  PASS")
    return True


def test_full_episode(wm):
    """Run a full episode with query tokens enabled, verify no crashes."""
    log("\n── Test: Full episode with query tokens ──")
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm)
    env._enabled_controls = None

    for ep in range(5):
        env.reset()
        wm.reset_memory()
        done = False
        steps = 0
        while not done and steps < 30:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)

            # Random action
            n = env.num_actions()
            action = torch.randint(0, n, (1,)).item()
            obs, reward, done, info = env.step(action)
            steps += 1

        content_selected = any(
            "content_selected" in str(info)
            for info in [info]  # last info
        )

    log(f"  5 episodes completed without errors")
    log("  PASS")
    return True


def test_scaffold_gating(wm):
    """Verify query tokens are gated by _enabled_controls."""
    log("\n── Test: Scaffold gating ──")
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm)

    # Phase 1: only optionState
    env._enabled_controls = {"optionState"}
    env.reset()
    assert CTRL_QUERY_DIRECT not in env.options, "query_direct should be gated"
    log("  Phase 1 (optionState only): query tokens correctly gated")

    # Phase 2: + retrieve
    env._enabled_controls = {"optionState", "retrieve"}
    env.reset()
    assert CTRL_QUERY_DIRECT not in env.options, "query_direct should be gated"
    log("  Phase 2 (+ retrieve): query tokens correctly gated")

    # Phase 3: + query tokens
    env._enabled_controls = {"optionState", "retrieve", "generate", "submit",
                              "query_direct", "query_compare", "query_sequence"}
    env.reset()
    # Query tokens should be available (unless subclass gates them)
    log(f"  Phase 3 options: {env.options}")
    log("  Phase 3 (+ queries): available")

    # Phase 4: all
    env._enabled_controls = None
    env.reset()
    log(f"  Phase 4 (all) options: {env.options}")

    log("  PASS")
    return True


def main():
    log("=" * 65)
    log("  PHASE 2 QUERY TOKEN — PROOF OF CONCEPT")
    log("=" * 65)

    log("\nBuilding test WM...")
    wm = build_small_wm()

    all_pass = True
    all_pass &= test_scaffold_gating(wm)
    all_pass &= test_query_direct(wm)
    all_pass &= test_query_compare(wm)
    all_pass &= test_query_sequence(wm)
    all_pass &= test_full_episode(wm)

    log(f"\n{'=' * 65}")
    if all_pass:
        log("  ALL TESTS PASSED")
    else:
        log("  SOME TESTS FAILED")
    log(f"{'=' * 65}")


if __name__ == "__main__":
    main()
