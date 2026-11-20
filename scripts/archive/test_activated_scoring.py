#!/usr/bin/env python3
"""A/B test: current channel-based scoring vs activation-based scoring.

Tests on WordRel D1 — compares accuracy and speed of both approaches
using the same AN checkpoint and WM.

Usage:
    python3 -u scripts/test_activated_scoring.py
"""

import sys, os, time, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.word_relations import WordRelationsEnv

CKPT = "checkpoints/incremental_v18_sparse.pt"
NUM_EPISODES = 10
DIFFICULTY = 1


def load_model():
    cp = torch.load(CKPT, weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(cp["wm_state"], strict=False)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())
    an.load_state_dict(cp["an_state"], strict=False)
    return wm, an, cp


def run_episodes_current(wm, an, num_eps):
    """Run with current get_compact_state_structured."""
    env = WordRelationsEnv(difficulty=DIFFICULTY, max_rounds=20)
    env.set_tools(wm, an=an)

    total_correct = 0
    total_attempts = 0
    total_steps = 0
    t0 = time.time()

    for ep in range(num_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
            action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
            total_steps += 1
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

    elapsed = time.time() - t0
    acc = total_correct / max(total_attempts, 1)
    return acc, elapsed, total_steps, total_attempts


def run_episodes_activated(wm, an, num_eps):
    """Run with activation-based scoring.

    Uses the same AN but feeds it the activated feature vector.
    Since the AN was trained on 27-channel input, we need a fresh
    scoring head for the 14-channel activated features.
    For this test, we just measure what the WM produces — the raw
    channel values — and use a simple scoring head.
    """
    env = WordRelationsEnv(difficulty=DIFFICULTY, max_rounds=20)
    env.set_tools(wm, an=an)

    # Build a small scoring MLP for 13 channels (excl ctrl_id)
    scoring = torch.nn.Sequential(
        torch.nn.Linear(13, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1)
    )

    total_correct = 0
    total_attempts = 0
    total_steps = 0
    channel_stats = []  # collect for analysis
    t0 = time.time()

    for ep in range(num_eps):
        env.reset(); wm.reset_memory(); done = False

        # Absorb context into activation state
        ctx_tokens = env.get_context_tokens()
        wm.activate_context(ctx_tokens)

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
                # Also activate new tokens
                wm.activate_context(tokens)

            ctx_t, opt_t = wm.get_compact_state_activated(
                env.get_option_tokens())

            # Use the AN for control token decisions (policy)
            # but note the AN was trained on 27 channels — so its policy
            # won't be meaningful here. We just measure speed and channel quality.
            with torch.no_grad():
                # For control decisions, use the AN with current format
                # (the AN can handle different option widths via its option_proj)
                try:
                    logits, _ = an((ctx_t, opt_t))
                    action = logits.argmax().item()
                except Exception:
                    action = 0  # fallback

            obs, reward, done, info = env.step(action)
            total_steps += 1

            # Track content selection for accuracy
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

                # Collect channel values for correct vs incorrect analysis
                if opt_t is not None:
                    correct_idx = info.get("correct_idx", -1)
                    selected_idx = info.get("content_selected", -1)
                    channel_stats.append({
                        "correct": info.get("correct", False),
                        "opt_t": opt_t.clone(),
                        "correct_idx": correct_idx,
                        "selected_idx": selected_idx,
                    })

            # Re-activate context on new questions (context changes per round)
            new_ctx = env.get_context_tokens()
            if new_ctx != ctx_tokens:
                ctx_tokens = new_ctx
                wm.clear_context_activation()
                wm.activate_context(ctx_tokens)

    elapsed = time.time() - t0
    acc = total_correct / max(total_attempts, 1)
    return acc, elapsed, total_steps, total_attempts, channel_stats


def analyze_channels(stats):
    """Analyze whether activated channels differentiate correct vs incorrect."""
    if not stats:
        print("  No channel stats to analyze")
        return

    correct_vals = []
    incorrect_vals = []

    for s in stats:
        opt_t = s["opt_t"]
        cidx = s["correct_idx"]
        if cidx < 0 or cidx >= opt_t.shape[0]:
            continue
        # Channels 0-12 (exclude ctrl_id at 13)
        correct_vals.append(opt_t[cidx, :13].numpy())
        # Average of incorrect options
        mask = torch.ones(opt_t.shape[0], dtype=torch.bool)
        mask[cidx] = False
        # Also exclude control tokens (ctrl_id > 0)
        for i in range(opt_t.shape[0]):
            if opt_t[i, -1] > 0:
                mask[i] = False
        if mask.any():
            incorrect_vals.append(opt_t[mask][:, :13].mean(dim=0).numpy())

    if not correct_vals or not incorrect_vals:
        print("  Insufficient data for channel analysis")
        return

    import numpy as np
    correct_mean = np.mean(correct_vals, axis=0)
    incorrect_mean = np.mean(incorrect_vals, axis=0)
    diff = correct_mean - incorrect_mean

    channel_names = [
        "act_edge_sum", "act_overlap", "act_edge_rec", "act_multihop",
        "emb_cos", "seq_cooc", "opt_activation", "max_nb_act",
        "node_freq", "node_rec", "node_stab", "familiarity", "act_count"
    ]

    print(f"\n  Channel discrimination (correct - incorrect):")
    print(f"  {'Channel':<16} {'Correct':>8} {'Incorrect':>10} {'Diff':>8} {'Signal'}")
    print(f"  {'-'*60}")
    for i, name in enumerate(channel_names):
        d = diff[i]
        signal = "+++" if d > 0.05 else "++" if d > 0.02 else "+" if d > 0.005 else "~" if abs(d) < 0.005 else "-"
        print(f"  {name:<16} {correct_mean[i]:>8.4f} {incorrect_mean[i]:>10.4f} {d:>+8.4f}  {signal}")


def main():
    random.seed(42); torch.manual_seed(42)

    print("Loading model...")
    wm, an, cp = load_model()

    print(f"\n{'='*60}")
    print(f"A: Current scoring (get_compact_state_structured)")
    print(f"   WordRel D{DIFFICULTY}, {NUM_EPISODES} episodes, greedy")
    print(f"{'='*60}")
    acc_a, time_a, steps_a, attempts_a = run_episodes_current(wm, an, NUM_EPISODES)
    print(f"  Accuracy: {acc_a:.1%} ({attempts_a} attempts)")
    print(f"  Time: {time_a:.1f}s, {steps_a} steps, {steps_a/time_a:.1f} steps/s")

    print(f"\n{'='*60}")
    print(f"B: Activation-based scoring (get_compact_state_activated)")
    print(f"   WordRel D{DIFFICULTY}, {NUM_EPISODES} episodes, greedy")
    print(f"{'='*60}")
    acc_b, time_b, steps_b, attempts_b, stats = run_episodes_activated(wm, an, NUM_EPISODES)
    print(f"  Accuracy: {acc_b:.1%} ({attempts_b} attempts)")
    print(f"  Time: {time_b:.1f}s, {steps_b} steps, {steps_b/time_b:.1f} steps/s")

    print(f"\n{'='*60}")
    print(f"Comparison:")
    print(f"  Speed: {steps_a/time_a:.1f} vs {steps_b/time_b:.1f} steps/s ({time_a/max(time_b,0.1):.1f}x)")
    print(f"  Accuracy: {acc_a:.1%} vs {acc_b:.1%}")
    print(f"{'='*60}")

    analyze_channels(stats)


if __name__ == "__main__":
    main()
