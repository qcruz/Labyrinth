"""
Logical Extrapolation Signal Diagnostic

Checks which WM state channels carry discriminative signal for
fill-in-the-blank problems after absorbing related Wikipedia articles.

Tests whether suffix matching / positional channels contribute,
or if edge-based channels do all the work.

Usage:
    python3 -m experiments.extrapolation_diagnostic --topic solar_system
"""

import argparse
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)


def diagnose_topic(topic: str, blank_fraction: float = 0.1,
                   num_problems: int = 50, seed: int = 42):
    random.seed(seed)

    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
    print(f"Fetched {len(articles)} articles for '{topic}'")

    if len(articles) < 3:
        print("Not enough articles")
        return

    titles_list = list(articles.keys())
    test_title = titles_list[-1]
    data = prepare_extrapolation_data(
        articles, test_title, blank_fraction=blank_fraction)

    if len(data["test_problems"]) < 5:
        print(f"Too few problems ({len(data['test_problems'])})")
        return

    # Pre-teach WM with related articles
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"Test article: {test_title}")
    print(f"Problems: {len(data['test_problems'])}, using {min(num_problems, len(data['test_problems']))}")

    channel_names = ["blended", "outside", "match_conf", "edge_affinity",
                     "unpositioned", "neighbor_overlap", "edge_recency",
                     "multihop_recency"]
    correct_rank1 = {name: 0 for name in channel_names}
    correct_in_top2 = {name: 0 for name in channel_names}

    n_opts = 5
    node_dim = wm.node_dim
    channel_offset = node_dim * 2 + 4  # 68

    env = LogicalExtrapolationEnv(data["test_problems"], max_rounds=50)
    problems = data["test_problems"][:num_problems]

    for trial, problem in enumerate(problems):
        wm.reset_memory()

        # Build options like the env does
        answer = problem["answer"]
        distractors = list(problem["distractors"])
        correct_idx = random.randint(0, 4)
        options = []
        d_idx = 0
        for i in range(5):
            if i == correct_idx:
                options.append(answer)
            else:
                options.append(distractors[d_idx])
                d_idx += 1

        context_tokens = [t for t in problem["context"] if t != "___"]
        option_tokens = [[opt] for opt in options]

        # Observe context read-only (like the training loop)
        wm.observe_tokens(context_tokens + ["?"], read_only=True)
        state = wm.get_compact_state_tensor(option_tokens, context_tokens=context_tokens)

        if trial < 5:
            ctx_str = " ".join(problem["context"])
            print(f"\n--- Problem {trial + 1} ---")
            print(f"  Context: '{ctx_str}'")
            print(f"  Answer: {answer} [idx {correct_idx}]")
            print(f"  Options: {options}")

        for ch_i, name in enumerate(channel_names):
            start = channel_offset + ch_i * n_opts
            vals = state[start:start + n_opts].tolist()

            if trial < 5:
                markers = ["" for _ in range(n_opts)]
                markers[correct_idx] = " <-- correct"
                print(f"  {name:>20}: {' '.join(f'{v:.3f}{m}' for v, m in zip(vals, markers))}")

            correct_val = vals[correct_idx]
            rank = sum(1 for v in vals if v > correct_val) + 1
            if rank == 1:
                correct_rank1[name] += 1
            if rank <= 2:
                correct_in_top2[name] += 1

    total = len(problems)
    print(f"\n{'=' * 60}")
    print(f"  SIGNAL ANALYSIS — {topic} ({total} problems)")
    print(f"{'=' * 60}")
    print(f"  {'Channel':<20} {'Rank 1':>10} {'Top 2':>10} {'Random':>10}")
    print(f"  {'─' * 52}")
    for name in channel_names:
        r1 = correct_rank1[name] / total
        t2 = correct_in_top2[name] / total
        print(f"  {name:<20} {r1:>9.1%} {t2:>9.1%} {'20%':>10}")

    # Any-channel analysis
    any_rank1 = 0
    for trial, problem in enumerate(problems[:total]):
        random.seed(seed + trial + 1000)
        answer = problem["answer"]
        distractors = list(problem["distractors"])
        correct_idx = random.randint(0, 4)
        options = []
        d_idx = 0
        for i in range(5):
            if i == correct_idx:
                options.append(answer)
            else:
                options.append(distractors[d_idx])
                d_idx += 1

        context_tokens = [t for t in problem["context"] if t != "___"]
        option_tokens = [[opt] for opt in options]
        wm.reset_memory()
        wm.observe_tokens(context_tokens + ["?"], read_only=True)
        state = wm.get_compact_state_tensor(option_tokens, context_tokens=context_tokens)

        for ch_i, name in enumerate(channel_names):
            start = channel_offset + ch_i * n_opts
            vals = state[start:start + n_opts].tolist()
            correct_val = vals[correct_idx]
            rank = sum(1 for v in vals if v > correct_val) + 1
            if rank == 1:
                any_rank1 += 1
                break

    print(f"  {'─' * 52}")
    print(f"  {'ANY channel rank 1':<20} {any_rank1/total:>9.1%}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=str, default="solar_system")
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--problems", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    diagnose_topic(args.topic, args.blank, args.problems, args.seed)
