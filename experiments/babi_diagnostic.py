"""
bAbI Diagnostic — Check whether the WM state tensor carries discriminative signal.

For each bAbI story, checks:
1. Does the correct answer option have the highest edge recency?
2. Does edge affinity distinguish the correct answer?
3. Which channels (if any) rank the correct answer highest?

Usage:
    python3 -m experiments.babi_diagnostic --task 1
"""

import argparse
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.babi import (
    BabiEnv, parse_babi_file, generate_teaching_sequences, _task_file,
)


def diagnose_task(task_id: int, num_stories: int = 20, seed: int = 42):
    random.seed(seed)

    # Parse and pre-teach
    train_path = _task_file(task_id, "train")
    train_stories = parse_babi_file(train_path)
    teaching_seqs = generate_teaching_sequences(train_stories)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(teaching_seqs, verbose=False)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    env = BabiEnv(task_id=task_id, split="train", max_rounds=1)

    # Track how often each channel ranks the correct answer highest
    channel_names = ["blended", "outside", "match_conf", "edge_affinity",
                     "unpositioned", "neighbor_overlap", "edge_recency",
                     "multihop_recency"]
    correct_rank1 = {name: 0 for name in channel_names}
    correct_in_top2 = {name: 0 for name in channel_names}

    n_opts = 5
    node_dim = wm.node_dim  # 32
    # State layout: plain_mean(32) + weighted_mean(32) + meta(4) + 7 channels × 5 + coverage(1)
    channel_offset = node_dim * 2 + 4  # 68

    for trial in range(num_stories):
        wm.reset_memory()
        env.reset()

        # Observe story statements (like training loop does)
        for stmt in env.get_statement_tokens():
            wm.observe_sequence(stmt)

        # Get state tensor
        tokens = env.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        option_tokens = env.get_option_tokens()
        context = env.get_context_tokens()
        state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)

        correct_idx = env.correct_idx

        if trial < 5:
            print(f"\n--- Story {trial + 1} ---")
            print(f"  Statements: {env.statement_tokens}")
            print(f"  Question: {env.context_tokens}")
            print(f"  Options: {env.options}")
            print(f"  Correct: [{correct_idx}] {env.options[correct_idx]}")

        # Extract each channel's values for the 5 options
        for ch_i, name in enumerate(channel_names):
            start = channel_offset + ch_i * n_opts
            vals = state[start:start + n_opts].tolist()

            if trial < 5:
                markers = ["" for _ in range(n_opts)]
                markers[correct_idx] = " <-- correct"
                print(f"  {name:>20}: {' '.join(f'{v:.3f}{m}' for v, m in zip(vals, markers))}")

            # Check if correct answer is ranked highest
            correct_val = vals[correct_idx]
            rank = sum(1 for v in vals if v > correct_val) + 1
            if rank == 1:
                correct_rank1[name] += 1
            if rank <= 2:
                correct_in_top2[name] += 1

    print(f"\n{'=' * 60}")
    print(f"  SIGNAL ANALYSIS ({num_stories} stories)")
    print(f"{'=' * 60}")
    print(f"  {'Channel':<20} {'Rank 1':>10} {'Top 2':>10} {'Random':>10}")
    print(f"  {'─' * 52}")
    for name in channel_names:
        r1 = correct_rank1[name] / num_stories
        t2 = correct_in_top2[name] / num_stories
        print(f"  {name:<20} {r1:>9.1%} {t2:>9.1%} {'20%':>10}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=1)
    parser.add_argument("--stories", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    diagnose_task(args.task, args.stories, args.seed)
