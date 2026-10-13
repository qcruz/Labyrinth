"""
Logical Extrapolation Test

Tests whether Summertalk can absorb knowledge from related Wikipedia articles
and use it to fill in blanks in a held-out article.

Conditions:
  A) No teaching (random baseline) — WM has no article data
  B) Unrelated articles — WM taught from a different topic cluster
  C) Related articles — WM taught from same topic cluster (should be best)
  D) Related articles + unified focus (reflect_on_answers + reading segments)

Usage:
    python3 -m experiments.logical_extrapolation_test
    python3 -m experiments.logical_extrapolation_test --topic solar_system --blank 0.1
    python3 -m experiments.logical_extrapolation_test --topic all --blank 0.3
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.reading_wrapper import ReadingWrapper


def fetch_cluster(topic: str, verbose: bool = True) -> dict[str, str]:
    """Fetch all articles in a topic cluster."""
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        if verbose:
            print(f"    Fetching {title}...", end=" ", flush=True)
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            if verbose:
                print(f"{len(text)} chars")
        else:
            if verbose:
                print("SKIPPED (too short or failed)")
    return articles


def train_and_evaluate(wm, env, train_episodes=200, eval_episodes=5,
                       num_actions=5):
    """PPO train and evaluate on extrapolation task."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

            if not rews:
                continue
            gae, nv = 0.0, 0.0
            advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae)
                rets.insert(0, gae + vals[t])
                nv = vals[t]
            all_s.extend(states)
            all_a.extend(actions)
            all_lp.extend(lps)
            all_adv.extend(advs)
            all_ret.extend(rets)

        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Evaluate
    correct = total = 0
    for _ in range(eval_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
            if info.get("phase") == "task" or "correct" in info:
                total += 1
                if info.get("correct"):
                    correct += 1
    return correct / max(total, 1)


def run_topic(topic: str, blank_fraction: float, train_eps: int,
              eval_eps: int, seed: int, verbose: bool = True):
    """Run extrapolation test on a single topic cluster."""
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n  Topic: {topic}")
    print(f"  {'─' * 55}")

    # Fetch articles
    articles = fetch_cluster(topic, verbose=verbose)
    if len(articles) < 3:
        print(f"    Not enough articles ({len(articles)}), skipping")
        return None

    # Hold out one article for testing
    titles = list(articles.keys())
    test_title = titles[-1]  # last article as test
    teach_titles = titles[:-1]

    print(f"    Teaching: {len(teach_titles)} articles")
    print(f"    Test: {test_title}")
    print(f"    Blank fraction: {blank_fraction:.0%}")

    # Prepare data
    data = prepare_extrapolation_data(
        articles, test_title, blank_fraction=blank_fraction)

    if len(data["test_problems"]) < 5:
        print(f"    Too few test problems ({len(data['test_problems'])}), skipping")
        return None

    print(f"    Test problems: {len(data['test_problems'])}")
    print(f"    Teaching sequences: {len(data['teaching_sequences'])}")

    # Show sample problems
    if verbose:
        for p in data["test_problems"][:3]:
            ctx = " ".join(p["context"])
            print(f"    Sample: '{ctx}' → {p['answer']}")

    results = {}

    # Condition A: No teaching (random baseline)
    print(f"\n    [A] No teaching (baseline)...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    env_a = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    results["A"] = train_and_evaluate(wm_a, env_a, train_eps, eval_eps)
    print(f"        Accuracy: {results['A']:.1%}")

    # Condition B: Unrelated articles
    # Pick a different topic cluster
    other_topics = [t for t in TOPIC_CLUSTERS if t != topic]
    if other_topics:
        other_topic = random.choice(other_topics)
        print(f"\n    [B] Unrelated articles ({other_topic})...")
        other_articles = fetch_cluster(other_topic, verbose=False)
        other_seqs = []
        for title, text in other_articles.items():
            from src.environments.logical_extrapolation import _tokenize_article, _make_sequences
            other_seqs.extend(_make_sequences(_tokenize_article(text)))

        wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        if other_seqs:
            wm_b.pre_teach(other_seqs, verbose=False)
        diag = wm_b.get_diagnostics()
        print(f"        WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
        env_b = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
        results["B"] = train_and_evaluate(wm_b, env_b, train_eps, eval_eps)
        print(f"        Accuracy: {results['B']:.1%}")
    else:
        results["B"] = 0.0

    # Condition C: Related articles (same cluster)
    print(f"\n    [C] Related articles (same cluster)...")
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(data["teaching_sequences"], verbose=False)
    diag = wm_c.get_diagnostics()
    print(f"        WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    env_c = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    results["C"] = train_and_evaluate(wm_c, env_c, train_eps, eval_eps)
    print(f"        Accuracy: {results['C']:.1%}")

    # Condition D: Related articles + unified focus (reflect + reading)
    print(f"\n    [D] Related articles + unified focus...")
    wm_d = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_d.pre_teach(data["teaching_sequences"], verbose=False)
    base_d = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env_d = ReadingWrapper(base_d, wm_d,
                           segments=data["teaching_sequences"],
                           reading_frequency=0.3,
                           reflect_on_answers=True,
                           focus_repeats=3,
                           focus_cost=0.05)
    results["D"] = train_and_evaluate(wm_d, env_d, train_eps, eval_eps,
                                      num_actions=6)
    focus_stats = env_d.get_stats()
    print(f"        Accuracy: {results['D']:.1%}")
    print(f"        Focus rate: {focus_stats['focus_rate']:.0%} "
          f"(reflect: {focus_stats['reflection_focus_rate']:.0%})")

    # Summary
    print(f"\n    {'Condition':<40} {'Accuracy':>10}")
    print(f"    {'─' * 52}")
    print(f"    {'[A] No teaching (baseline)':<40} {results['A']:>9.1%}")
    print(f"    {'[B] Unrelated articles':<40} {results['B']:>9.1%}")
    print(f"    {'[C] Related articles':<40} {results['C']:>9.1%}")
    print(f"    {'[D] Related + unified focus':<40} {results['D']:>9.1%}")
    related_delta = results["C"] - results["A"]
    unrelated_delta = results["B"] - results["A"]
    focus_delta = results["D"] - results["C"]
    print(f"    Related effect:   {related_delta:+.1%}")
    print(f"    Unrelated effect: {unrelated_delta:+.1%}")
    print(f"    Focus effect (D vs C): {focus_delta:+.1%}")

    return results


def main(args):
    print("=" * 65)
    print("  LOGICAL EXTRAPOLATION TEST — Summertalk")
    print("=" * 65)

    if args.topic == "all":
        topics = list(TOPIC_CLUSTERS.keys())
    else:
        topics = [args.topic]

    all_results = {}
    for topic in topics:
        result = run_topic(topic, args.blank, args.train, args.eval,
                          args.seed, verbose=True)
        if result:
            all_results[topic] = result

    if len(all_results) > 1:
        print(f"\n{'=' * 65}")
        print(f"  CROSS-TOPIC SUMMARY")
        print(f"{'=' * 65}")
        print(f"  {'Topic':<20} {'No teach':>10} {'Unrelated':>10} {'Related':>10} {'+ Focus':>10}")
        print(f"  {'─' * 62}")
        for topic, r in all_results.items():
            print(f"  {topic:<20} {r['A']:>9.1%} {r['B']:>9.1%} {r['C']:>9.1%} {r['D']:>9.1%}")

        avg_a = sum(r["A"] for r in all_results.values()) / len(all_results)
        avg_b = sum(r["B"] for r in all_results.values()) / len(all_results)
        avg_c = sum(r["C"] for r in all_results.values()) / len(all_results)
        avg_d = sum(r["D"] for r in all_results.values()) / len(all_results)
        print(f"  {'─' * 62}")
        print(f"  {'AVERAGE':<20} {avg_a:>9.1%} {avg_b:>9.1%} {avg_c:>9.1%} {avg_d:>9.1%}")
        print(f"\n  Related vs baseline: {avg_c - avg_a:+.1%}")
        print(f"  Related vs unrelated: {avg_c - avg_b:+.1%}")
        print(f"  Focus vs related: {avg_d - avg_c:+.1%}")

    print(f"\n{'=' * 65}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Logical Extrapolation Test")
    parser.add_argument("--topic", type=str, default="solar_system",
                        help="Topic cluster name or 'all'")
    parser.add_argument("--blank", type=float, default=0.1,
                        help="Fraction of test article to blank (0.1-0.7)")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=5,
                        help="Evaluation episodes per condition")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
