"""
Co-Evolution Experiment

Tests whether failure-driven WM expansion outperforms random expansion.

Conditions:
  A) Baseline: train AN, no WM expansion after initial pre-teaching
  B) Random expansion: interleave random corpus data into WM during training
  C) Co-evolution: use AN failures to drive targeted WM expansion

Usage:
    python3 -m experiments.co_evolution_test
    python3 -m experiments.co_evolution_test --rounds 5 --train 200
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.environments.text_prediction import TextPredictionEnv
from src.data_generators.wiki_crawler import load_wiki_library
from src.training.co_evolution import co_evolution_loop


def train_baseline(wm, env, train_episodes=200, eval_episodes=10,
                   use_transformer=False):
    """Train AN without any WM expansion. Returns accuracy."""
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

    for _ in range(updates):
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
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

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
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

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
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total_problems += 1
            if info.get("correct"):
                total_correct += 1

    return total_correct / max(total_problems, 1)


def train_with_random_expansion(wm, env, corpus, rounds=5,
                                train_per_round=200, eval_episodes=10,
                                use_transformer=False):
    """Train AN with random corpus data fed to WM each round."""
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

    chunk_size = len(corpus) // rounds
    accuracies = []

    for round_i in range(rounds):
        # Train
        batch_size = 5
        updates = train_per_round // batch_size

        for _ in range(updates):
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
                    state = wm.get_compact_state_tensor(
                        option_tokens, context_tokens=context)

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
                loss = (-torch.min(s1, s2).mean()
                        + 0.5 * F.smooth_l1_loss(vals, ret_t)
                        - 0.05 * entropy)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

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
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)
                action = an.select_action(state, epsilon=0.0)
                obs, reward, done, info = env.step(action)
                total_problems += 1
                if info.get("correct"):
                    total_correct += 1

        acc = total_correct / max(total_problems, 1)
        accuracies.append(acc)

        # Expand WM with random corpus chunk
        start = round_i * chunk_size
        chunk = corpus[start:start + chunk_size]
        if chunk:
            wm.pre_teach(chunk, verbose=False)

        print(f"    Round {round_i+1}/{rounds}: acc={acc:.1%}, "
              f"fed {len(chunk)} random seqs")

    return accuracies[-1] if accuracies else 0.0, accuracies


def run_experiment(args):
    print("=" * 70)
    print("  CO-EVOLUTION EXPERIMENT")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load wiki corpus
    wiki_data = load_wiki_library("seed_48")
    if not wiki_data:
        print("  ERROR: No wiki data found. Run wiki_enrichment first.")
        return
    print(f"  Wiki corpus: {len(wiki_data)} sequences")

    total_train = args.train * args.rounds

    # ── Condition A: Baseline (no expansion) ──
    print(f"\n  [A] Baseline (train {total_train} eps, no expansion)...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(wiki_data, verbose=False)
    diag = wm_a.get_diagnostics()
    print(f"      Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    env_a = TextPredictionEnv(corpus=wiki_data)
    acc_a = train_baseline(wm_a, env_a, train_episodes=total_train,
                           eval_episodes=args.eval,
                           use_transformer=args.transformer)
    print(f"      Accuracy: {acc_a:.1%}")

    # ── Condition B: Random expansion ──
    print(f"\n  [B] Random expansion ({args.rounds} rounds × "
          f"{args.train} eps)...")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_b.pre_teach(wiki_data, verbose=False)
    env_b = TextPredictionEnv(corpus=wiki_data)
    shuffled = list(wiki_data)
    random.shuffle(shuffled)
    acc_b, curve_b = train_with_random_expansion(
        wm_b, env_b, shuffled, rounds=args.rounds,
        train_per_round=args.train, eval_episodes=args.eval,
        use_transformer=args.transformer)
    print(f"      Final accuracy: {acc_b:.1%}")

    # ── Condition C: Co-evolution ──
    print(f"\n  [C] Co-evolution ({args.rounds} rounds × "
          f"{args.train} eps)...")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(wiki_data, verbose=False)
    env_c = TextPredictionEnv(corpus=wiki_data)
    input_size = wm_c.compact_output_size(num_options=5)
    splits = wm_c.compact_component_splits()
    if args.transformer:
        an_c = TransformerActionNetwork(
            input_size=input_size, num_actions=env_c.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an_c = ActionNetwork(input_size=input_size,
                             num_actions=env_c.num_actions(), hidden_size=128,
                             component_splits=splits)
    optimizer_c = torch.optim.Adam(an_c.parameters(), lr=3e-4)

    history = co_evolution_loop(
        wm_c, an_c, env_c, optimizer_c,
        corpus=wiki_data, rounds=args.rounds,
        train_episodes=args.train, eval_episodes=args.eval,
        seqs_per_gap=args.seqs_per_gap, verbose=True)
    acc_c = history["accuracy"][-1] if history["accuracy"] else 0.0

    # ── Results ──
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  {'Condition':<45} {'Accuracy':>10}")
    print(f"  {'─' * 57}")
    print(f"  {'[A] Baseline (no expansion)':<45} {acc_a:>9.1%}")
    print(f"  {'[B] Random expansion':<45} {acc_b:>9.1%}")
    print(f"  {'[C] Co-evolution (failure-driven)':<45} {acc_c:>9.1%}")
    print(f"  {'─' * 57}")

    if acc_c > acc_a:
        print(f"  Co-evolution vs baseline: +{acc_c - acc_a:.1%}")
    else:
        print(f"  Co-evolution vs baseline: {acc_c - acc_a:.1%}")

    if acc_c > acc_b:
        print(f"  Co-evolution vs random:   +{acc_c - acc_b:.1%}")
    else:
        print(f"  Co-evolution vs random:   {acc_c - acc_b:.1%}")

    # Per-round detail for co-evolution
    print(f"\n  Co-evolution per-round:")
    for i, (acc, fails, gaps, seqs) in enumerate(zip(
            history["accuracy"], history["failures"],
            history["gaps_found"], history["sequences_generated"])):
        print(f"    Round {i+1}: acc={acc:.1%}, "
              f"failures={fails}, gaps={gaps}, new_seqs={seqs}")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Co-Evolution Experiment")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Number of co-evolution rounds")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per round")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per condition")
    parser.add_argument("--seqs_per_gap", type=int, default=5,
                        help="Teaching sequences generated per gap")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_experiment(args)
