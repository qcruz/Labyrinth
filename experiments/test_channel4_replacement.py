"""
Channel 4 (edge affinity) replacement test.

Uses the trained leading model AN. Tests whether query_direct can
replace channel 4 without accuracy loss.

A) All channels — baseline with trained AN
B) Channel 4 disabled + query_direct fills it — replacement
C) Channel 4 disabled, no query_direct — degraded

~1-2 min runtime.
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
    """Evaluate trained AN on envs."""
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
                elif "control" not in info and "query" not in info:
                    pass  # skip
        results[name] = correct / max(total, 1)
    return results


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


def main():
    log("=" * 70)
    log("  CHANNEL 4 (EDGE AFFINITY) REPLACEMENT TEST — TRAINED AN")
    log("=" * 70)

    log("\nLoading trained AN...")
    result = load_checkpoint("checkpoints/leading_model.pt")
    an = result["an"]

    log("Building test WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    N = 50

    # ── A) Full channels ──
    log(f"\n{'─' * 70}")
    log(f"  A) All 13 channels ({N} eps)")
    log(f"{'─' * 70}")
    envs = make_envs(wm, {"optionState", "retrieve"})
    t0 = time.time()
    results_a = eval_envs(wm, an, envs, N)
    mean_a = sum(results_a.values()) / len(results_a)
    log(f"  Full channels: mean={mean_a:.1%}  " +
        "  ".join(f"{k}={v:.0%}" for k, v in results_a.items()))
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── B) Channel 4 disabled + query_direct ──
    log(f"\n{'─' * 70}")
    log(f"  B) Ch4 disabled + query_direct ({N} eps)")
    log(f"{'─' * 70}")
    wm.disable_channel(3)
    envs = make_envs(wm, {"optionState", "retrieve", "query_direct"})
    t0 = time.time()
    results_b = eval_envs(wm, an, envs, N)
    mean_b = sum(results_b.values()) / len(results_b)
    log(f"  Ch4+query_direct: mean={mean_b:.1%}  " +
        "  ".join(f"{k}={v:.0%}" for k, v in results_b.items()))
    wm.enable_channel(3)
    wm.clear_channel_overrides()
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── C) Channel 4 disabled, no replacement ──
    log(f"\n{'─' * 70}")
    log(f"  C) Ch4 disabled, no replacement ({N} eps)")
    log(f"{'─' * 70}")
    wm.disable_channel(3)
    envs = make_envs(wm, {"optionState", "retrieve"})
    t0 = time.time()
    results_c = eval_envs(wm, an, envs, N)
    mean_c = sum(results_c.values()) / len(results_c)
    log(f"  Ch4 disabled: mean={mean_c:.1%}  " +
        "  ".join(f"{k}={v:.0%}" for k, v in results_c.items()))
    wm.enable_channel(3)
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── Summary ──
    log(f"\n{'=' * 70}")
    log(f"  SUMMARY")
    log(f"{'=' * 70}")
    log(f"  {'Condition':<42s} {'Facts':>6s} {'Math':>6s} {'Cat':>6s} {'Mean':>6s}")
    log(f"  {'─' * 62}")
    for label, r in [
        ("A) Full channels", results_a),
        ("B) Ch4 disabled + query_direct", results_b),
        ("C) Ch4 disabled only", results_c),
    ]:
        mean = sum(r.values()) / len(r)
        log(f"  {label:<42s} {r['Facts']:>5.0%} {r['Math']:>5.0%} "
            f"{r['Category']:>5.0%} {mean:>5.0%}")

    log(f"\n  B vs A (replacement vs full):    {mean_b - mean_a:+.1%}")
    log(f"  C vs A (disabled, no replace):   {mean_c - mean_a:+.1%}")
    log(f"  B vs C (query_direct lift):      {mean_b - mean_c:+.1%}")
    log(f"{'=' * 70}")


if __name__ == "__main__":
    main()
