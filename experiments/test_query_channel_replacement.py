"""
Query token channel replacement test — multi-channel.

Disables groups of channels and tests whether query tokens restore accuracy.
Uses trained leading model AN (eval only). ~2-3 min.

Tests:
  A) Baseline — all 13 channels
  B) query_direct channels disabled (3,5,10,11) + query_direct enabled
  C) query_direct channels disabled, no query tokens (degraded)
  D) query_sequence channels disabled (0,1,2,4,9,12) + query_sequence enabled
  E) query_sequence channels disabled, no query tokens (degraded)
  F) query_compare channels disabled (6,7,8) + query_compare enabled
  G) query_compare channels disabled, no query tokens (degraded)
  H) ALL channels disabled + ALL query tokens enabled
  I) ALL channels disabled, no query tokens (degraded)
"""

import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.training.checkpoint import load_checkpoint
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv


def log(msg):
    print(msg, flush=True)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    for seq in starter_library():
        wm.observe_sequence(seq)
    for seq in facts_starter_library():
        wm.observe_sequence(seq)
    return wm


def eval_envs(wm, an, envs, n_eps=30, force_queries=None):
    """Evaluate trained AN. force_queries: list of query token names to
    call automatically before each optionState (bypasses AN choice)."""
    an.eval()
    results = {}
    for name, env in envs:
        correct = total = 0
        for ep in range(n_eps):
            env.reset(); wm.reset_memory(); done = False
            while not done:
                tokens = env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens, read_only=True)
                ctx_t, opt_t = wm.get_compact_state_structured(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                    n_opts = len(env.options)
                    action = F.softmax(logits[:n_opts], dim=-1).argmax().item()

                chosen = env.options[action] if action < len(env.options) else env.options[0]

                # Force query tokens before optionState
                if force_queries and chosen == "optionState":
                    for qt in force_queries:
                        if qt in env.options:
                            qi = env.options.index(qt)
                            env.step(qi)
                    # Re-read options after forced queries
                    ctx_t, opt_t = wm.get_compact_state_structured(
                        env.get_option_tokens(),
                        context_tokens=env.get_context_tokens())
                    with torch.no_grad():
                        logits, _ = an((ctx_t, opt_t))
                        n_opts = len(env.options)
                        action = F.softmax(logits[:n_opts], dim=-1).argmax().item()

                obs, reward, done, info = env.step(action)
                if "content_selected" in info:
                    total += 1
                    if info.get("correct"):
                        correct += 1
        results[name] = correct / max(total, 1)
    mean = sum(results.values()) / len(results)
    return results, mean


def make_envs(wm, enabled_controls):
    envs = [
        ("Facts", FactsQAEnv(difficulty=1)),
        ("Math", TokenMathEnv(difficulty=1)),
        ("Category", CategoryMembershipEnv(difficulty=1)),
    ]
    for name, env in envs:
        env.set_tools(wm)
        env._enabled_controls = set(enabled_controls) if enabled_controls else None
    return envs


def run_condition(wm, an, label, disabled_chs, controls, n_eps,
                  force_queries=None):
    """Run one test condition: disable channels, set controls, eval, restore."""
    for ch in disabled_chs:
        wm.disable_channel(ch)
    envs = make_envs(wm, controls)
    t0 = time.time()
    results, mean = eval_envs(wm, an, envs, n_eps,
                              force_queries=force_queries)
    elapsed = time.time() - t0
    for ch in disabled_chs:
        wm.enable_channel(ch)
    wm.clear_channel_overrides()
    log(f"  {label:<50s} {results['Facts']:>5.0%} {results['Math']:>5.0%} "
        f"{results['Category']:>5.0%} {mean:>5.0%}  ({elapsed:.1f}s)")
    return results, mean


def main():
    log("=" * 70)
    log("  QUERY TOKEN CHANNEL REPLACEMENT TEST")
    log("=" * 70)

    log("\nLoading trained AN...")
    result = load_checkpoint("checkpoints/leading_model.pt")
    an = result["an"]

    log("Building test WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    N = 30
    std = {"optionState", "retrieve"}
    all_query = {"optionState", "retrieve", "query_direct", "query_compare", "query_sequence"}

    # Channel groups
    direct_chs = [3, 5, 10, 11]      # query_direct
    sequence_chs = [0, 1, 2, 4, 9, 12]  # query_sequence
    compare_chs = [6, 7, 8]          # query_compare
    all_chs = direct_chs + sequence_chs + compare_chs

    log(f"\n  {'Condition':<50s} {'Facts':>5s} {'Math':>5s} {'Cat':>5s} {'Mean':>5s}")
    log(f"  {'─' * 72}")

    # A) Baseline
    ra, ma = run_condition(wm, an, "A) Baseline (all 13ch)", [], std, N)

    # B) query_direct channels disabled + query_direct
    rb, mb = run_condition(wm, an,
        "B) Ch3,5,10,11 off + query_direct", direct_chs,
        std | {"query_direct"}, N)

    # C) query_direct channels disabled, no replacement
    rc, mc = run_condition(wm, an,
        "C) Ch3,5,10,11 off (no replacement)", direct_chs, std, N)

    # D) query_sequence channels disabled + query_sequence
    rd, md = run_condition(wm, an,
        "D) Ch0,1,2,4,9,12 off + query_sequence", sequence_chs,
        std | {"query_sequence"}, N)

    # E) query_sequence channels disabled, no replacement
    re, me = run_condition(wm, an,
        "E) Ch0,1,2,4,9,12 off (no replacement)", sequence_chs, std, N)

    # F) query_compare channels disabled + query_compare
    rf, mf = run_condition(wm, an,
        "F) Ch6,7,8 off + query_compare", compare_chs,
        std | {"query_compare"}, N)

    # G) query_compare channels disabled, no replacement
    rg, mg = run_condition(wm, an,
        "G) Ch6,7,8 off (no replacement)", compare_chs, std, N)

    # H) ALL channels disabled + ALL query tokens
    rh, mh = run_condition(wm, an,
        "H) ALL 13ch off + all query tokens", all_chs, all_query, N)

    # I) ALL channels disabled, no replacement
    ri, mi = run_condition(wm, an,
        "I) ALL 13ch off (no replacement)", all_chs, std, N)

    # J-L) FORCED query token calls (bypass AN choice)
    log(f"\n  {'─' * 72}")
    log(f"  FORCED QUERY (query tokens called before optionState)")
    log(f"  {'─' * 72}")

    rj, mj = run_condition(wm, an,
        "J) Seq chs off + FORCED query_sequence", sequence_chs,
        std | {"query_sequence"}, N,
        force_queries=["query_sequence"])

    rk, mk = run_condition(wm, an,
        "K) ALL off + FORCED all queries", all_chs, all_query, N,
        force_queries=["query_direct", "query_compare", "query_sequence"])

    # Summary
    log(f"\n{'=' * 70}")
    log(f"  DELTAS (vs baseline {ma:.1%})")
    log(f"{'=' * 70}")
    log(f"  query_direct:   replaced={mb:.1%} ({mb-ma:+.1%})  "
        f"degraded={mc:.1%} ({mc-ma:+.1%})  lift={mb-mc:+.1%}")
    log(f"  query_sequence: replaced={md:.1%} ({md-ma:+.1%})  "
        f"degraded={me:.1%} ({me-ma:+.1%})  lift={md-me:+.1%}")
    log(f"  query_compare:  replaced={mf:.1%} ({mf-ma:+.1%})  "
        f"degraded={mg:.1%} ({mg-ma:+.1%})  lift={mf-mg:+.1%}")
    log(f"  ALL channels:   replaced={mh:.1%} ({mh-ma:+.1%})  "
        f"degraded={mi:.1%} ({mi-ma:+.1%})  lift={mh-mi:+.1%}")
    log(f"\n  FORCED (query tokens called automatically before optionState):")
    log(f"  seq chs forced: {mj:.1%} ({mj-ma:+.1%})  vs degraded={me:.1%}  lift={mj-me:+.1%}")
    log(f"  ALL forced:     {mk:.1%} ({mk-ma:+.1%})  vs degraded={mi:.1%}  lift={mk-mi:+.1%}")
    log(f"{'=' * 70}")


if __name__ == "__main__":
    main()
