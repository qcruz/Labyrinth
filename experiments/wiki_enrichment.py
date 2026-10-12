"""
Wikipedia Enrichment Experiment

Tests whether feeding Wikipedia article data into the WM improves
performance on existing tasks compared to starter library data alone.

Conditions:
  A) Text-only WM → Text task (baseline)
  B) Text + Wiki WM → Text task (does Wikipedia help?)
  C) Math-only WM → Math task (baseline)
  D) Math + Wiki WM → Math task (does Wikipedia help math?)
  E) Facts-only WM → Facts task (baseline)
  F) Facts + Wiki WM → Facts task (does Wikipedia help facts?)

Usage:
    python3 -m experiments.wiki_enrichment
    python3 -m experiments.wiki_enrichment --wiki_articles 20 --train 300
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.environments.token_math import TokenMathEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.facts_qa import FactsQAEnv
from src.data_generators import starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.wiki_crawler import build_wiki_library


def train_and_evaluate(wm, env, train_episodes=200, eval_episodes=10,
                       interleaved_data=None, interleaved_rounds=3,
                       use_transformer=False):
    """Train AN on env using WM, return accuracy."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                           hidden_size=128, component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for update_i in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)

                states.append(state.clone())
                actions.append(action.item())
                log_probs_old.append(log_prob.item())
                values.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rewards.append(reward)

            # GAE
            advantages, returns = [], []
            gae, next_val = 0.0, 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + 0.99 * next_val - values[t]
                gae = delta + 0.99 * 0.95 * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[t])
                next_val = values[t]

            all_states.extend(states)
            all_actions.extend(actions)
            all_log_probs.extend(log_probs_old)
            all_advantages.extend(advantages)
            all_returns.extend(returns)

        # PPO update
        states_t = torch.stack(all_states)
        actions_t = torch.tensor(all_actions, dtype=torch.long)
        old_lp_t = torch.tensor(all_log_probs)
        adv_t = torch.tensor(all_advantages)
        ret_t = torch.tensor(all_returns)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            loss = -torch.min(s1, s2).mean() + 0.5 * F.smooth_l1_loss(vals, ret_t) - 0.05 * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        # Interleaved: feed more data to WM periodically
        if interleaved_data and interleaved_rounds > 0:
            interval = max(updates // interleaved_rounds, 1)
            if (update_i + 1) % interval == 0:
                round_idx = (update_i + 1) // interval - 1
                chunk_size = len(interleaved_data) // interleaved_rounds
                start = round_idx * chunk_size
                end = start + chunk_size
                chunk = interleaved_data[start:end]
                if chunk:
                    wm.pre_teach(chunk, verbose=False)

    # Evaluate
    total_correct = 0
    total_problems = 0
    for _ in range(eval_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total_problems += 1
            if info.get("correct"):
                total_correct += 1

    return total_correct / max(total_problems, 1)


def run_experiment(args):
    print("=" * 70)
    print("  WIKIPEDIA ENRICHMENT EXPERIMENT")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Fetch Wikipedia data (uses cache if available)
    print(f"\n  Loading Wikipedia data ({args.wiki_articles} articles)...")
    wiki_data = build_wiki_library(num_articles=args.wiki_articles,
                                    name=f"seed_{args.wiki_articles}",
                                    verbose=True)
    print(f"  Wikipedia data: {len(wiki_data)} sequences")

    # Load domain teaching sets
    text_data = text_starter_library("standard")
    math_data = starter_library("standard", domain="math")
    facts_data = facts_starter_library("standard")

    # Expansion data for interleaved training
    text_expand = text_starter_library("comprehensive")
    math_expand = starter_library("comprehensive", domain="math")
    facts_expand = facts_starter_library("comprehensive")

    print(f"  Text: {len(text_data)}, Math: {len(math_data)}, "
          f"Facts: {len(facts_data)}, Wiki: {len(wiki_data)}")

    results = {}

    # ── Text domain ──
    print("\n  [A] Text-only WM → Text task...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(text_data, verbose=False)
    diag = wm_a.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["A"] = train_and_evaluate(wm_a, TextPredictionEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=text_expand,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['A']:.1%}")

    print("\n  [B] Text + Wiki WM → Text task...")
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    combined = list(text_data) + list(wiki_data)
    random.shuffle(combined)
    wm_b.pre_teach(combined, verbose=False)
    diag = wm_b.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["B"] = train_and_evaluate(wm_b, TextPredictionEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=text_expand + wiki_data,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['B']:.1%}")

    # ── Math domain ──
    print("\n  [C] Math-only WM → Math task...")
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(math_data, verbose=False)
    diag = wm_c.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["C"] = train_and_evaluate(wm_c, TokenMathEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=math_expand,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['C']:.1%}")

    print("\n  [D] Math + Wiki WM → Math task...")
    wm_d = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    combined = list(math_data) + list(wiki_data)
    random.shuffle(combined)
    wm_d.pre_teach(combined, verbose=False)
    diag = wm_d.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["D"] = train_and_evaluate(wm_d, TokenMathEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=math_expand + wiki_data,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['D']:.1%}")

    # ── Facts domain ──
    print("\n  [E] Facts-only WM → Facts task...")
    wm_e = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_e.pre_teach(facts_data, verbose=False)
    diag = wm_e.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["E"] = train_and_evaluate(wm_e, FactsQAEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=facts_expand,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['E']:.1%}")

    print("\n  [F] Facts + Wiki WM → Facts task...")
    wm_f = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    combined = list(facts_data) + list(wiki_data)
    random.shuffle(combined)
    wm_f.pre_teach(combined, verbose=False)
    diag = wm_f.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    results["F"] = train_and_evaluate(wm_f, FactsQAEnv(difficulty=1),
                                       args.train, args.eval,
                                       interleaved_data=facts_expand + wiki_data,
                                       use_transformer=args.transformer)
    print(f"      Accuracy: {results['F']:.1%}")

    # ── Results ──
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  {'Condition':<45} {'Accuracy':>10}")
    print(f"  {'─' * 57}")
    print(f"  {'[A] Text WM → Text (baseline)':<45} {results['A']:>9.1%}")
    print(f"  {'[B] Text + Wiki WM → Text':<45} {results['B']:>9.1%}")
    print(f"  {'[C] Math WM → Math (baseline)':<45} {results['C']:>9.1%}")
    print(f"  {'[D] Math + Wiki WM → Math':<45} {results['D']:>9.1%}")
    print(f"  {'[E] Facts WM → Facts (baseline)':<45} {results['E']:>9.1%}")
    print(f"  {'[F] Facts + Wiki WM → Facts':<45} {results['F']:>9.1%}")
    print(f"  {'─' * 57}")

    text_delta = results["B"] - results["A"]
    math_delta = results["D"] - results["C"]
    facts_delta = results["F"] - results["E"]
    print(f"  Wiki effect on text:  {text_delta:+.1%}")
    print(f"  Wiki effect on math:  {math_delta:+.1%}")
    print(f"  Wiki effect on facts: {facts_delta:+.1%}")
    print(f"\n  Wikipedia articles: {args.wiki_articles}, sequences: {len(wiki_data)}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wikipedia Enrichment Experiment")
    parser.add_argument("--wiki_articles", type=int, default=20,
                        help="Number of Wikipedia articles to fetch")
    parser.add_argument("--train", type=int, default=300,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per condition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_experiment(args)
