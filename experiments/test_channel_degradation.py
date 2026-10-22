"""
Channel degradation test — find the tipping point.

Progressively disable channels and measure accuracy with trained AN.
Then test if query_direct restores the degraded channels.

Uses trained leading model + small WM. ~2-3 min.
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


def eval_envs(wm, an, envs, n_eps=30):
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


# Channel names for reference
CHANNEL_NAMES = [
    "blended", "outside", "match_count", "edge_affinity",
    "unpositioned", "neighbor_overlap", "edge_recency", "multihop_recency",
    "pivot_affinity", "option_coverage", "absolute_affinity",
    "option_familiarity", "seq_cooccurrence"
]


def main():
    log("=" * 70)
    log("  CHANNEL DEGRADATION TEST — TRAINED AN")
    log("=" * 70)

    log("\nLoading trained AN...")
    result = load_checkpoint("checkpoints/leading_model.pt")
    an = result["an"]

    log("Building test WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    N = 30
    std_controls = {"optionState", "retrieve"}

    # Baseline
    envs = make_envs(wm, std_controls)
    results_base, mean_base = eval_envs(wm, an, envs, N)
    log(f"\n  Baseline (all 13ch): {mean_base:.1%}  " +
        "  ".join(f"{k}={v:.0%}" for k, v in results_base.items()))

    # Disable channels one at a time
    log(f"\n{'─' * 70}")
    log(f"  SINGLE CHANNEL REMOVAL (one at a time)")
    log(f"{'─' * 70}")
    log(f"  {'Ch#':<4s} {'Name':<20s} {'Mean':>6s} {'Δ':>6s} {'Facts':>6s} {'Math':>6s} {'Cat':>6s}")
    log(f"  {'─' * 52}")

    single_results = {}
    for ch in range(13):
        wm.disable_channel(ch)
        envs = make_envs(wm, std_controls)
        r, m = eval_envs(wm, an, envs, N)
        delta = m - mean_base
        log(f"  {ch+1:<4d} {CHANNEL_NAMES[ch]:<20s} {m:>5.1%} {delta:>+5.1%} "
            f"{r['Facts']:>5.0%} {r['Math']:>5.0%} {r['Category']:>5.0%}")
        single_results[ch] = (r, m)
        wm.enable_channel(ch)

    # Find most impactful channels
    ranked = sorted(single_results.items(), key=lambda x: x[1][1])
    log(f"\n  Most impactful channels (removal hurts most):")
    for ch, (r, m) in ranked[:5]:
        log(f"    Ch{ch+1} ({CHANNEL_NAMES[ch]}): {m:.1%} (Δ={m-mean_base:+.1%})")

    # Progressive removal — disable worst channels cumulatively
    log(f"\n{'─' * 70}")
    log(f"  CUMULATIVE REMOVAL (worst channels first)")
    log(f"{'─' * 70}")
    disabled = set()
    for ch, (r, m) in ranked:
        disabled.add(ch)
        for c in disabled:
            wm.disable_channel(c)
        envs = make_envs(wm, std_controls)
        r2, m2 = eval_envs(wm, an, envs, N)
        ch_names = ", ".join(CHANNEL_NAMES[c] for c in sorted(disabled))
        log(f"  -{len(disabled):>2d}ch: {m2:>5.1%}  disabled: {ch_names}")
        for c in disabled:
            wm.enable_channel(c)
        if m2 < 0.3:  # stop if too degraded
            break

    log(f"\n{'=' * 70}")


if __name__ == "__main__":
    main()
