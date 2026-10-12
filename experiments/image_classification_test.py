"""
Image Classification — Test MNIST tokenization + WM teaching + AN training.

Validates the full pipeline:
1. Download/load MNIST
2. Tokenize images into patch tokens
3. Pre-teach WM with patch+label sequences
4. Train AN to classify from WM state
5. Evaluate accuracy

Usage:
    python3 -m experiments.image_classification_test
    python3 -m experiments.image_classification_test --tier comprehensive --episodes 2000
"""

import argparse
import functools
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print = functools.partial(print, flush=True)  # unbuffered output

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.environments.image_classification import ImageClassificationEnv
from src.data_generators.image_tokenizer import (
    mnist_starter_library, generate_mnist_teaching_set, tokenize_image,
)


def pre_teach_wm(wm: TokenGraphWorldModel, tier: str = "standard") -> int:
    """Pre-teach WM with MNIST patch+label sequences."""
    print(f"\n[1] Pre-teaching WM with MNIST ({tier} tier)...")
    sequences = mnist_starter_library(tier=tier)
    for seq in sequences:
        wm.observe_sequence(seq)
    print(f"  Taught {len(sequences)} sequences")
    print(f"  WM nodes: {len(wm._neighbors)}, sequences: {len(wm._token_pos_sequences)}")
    return len(sequences)


def evaluate(wm: TokenGraphWorldModel, an: ActionNetwork,
             env: ImageClassificationEnv, num_episodes: int = 10) -> dict:
    """Run eval episodes and return accuracy metrics."""
    total_correct = 0
    total_problems = 0

    for _ in range(num_episodes):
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
            if info.get("correct", False):
                total_correct += 1

    accuracy = total_correct / max(total_problems, 1)
    return {"accuracy": accuracy, "correct": total_correct, "total": total_problems}


def train_action_net(wm: TokenGraphWorldModel, an: ActionNetwork,
                     env: ImageClassificationEnv, num_episodes: int = 500,
                     batch_size: int = 5, ppo_epochs: int = 4,
                     lr: float = 3e-4, gamma: float = 0.99,
                     gae_lambda: float = 0.95, clip_epsilon: float = 0.2,
                     entropy_coeff: float = 0.05, print_every: int = 50) -> list[dict]:
    """Train AN via PPO on image classification."""
    optimizer = torch.optim.Adam(an.parameters(), lr=lr)
    history = []
    episode_count = 0

    updates = num_episodes // batch_size
    for update_i in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []
        batch_rewards = []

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

            batch_rewards.append(sum(rewards))

            # GAE
            advantages, returns = [], []
            gae = 0.0
            next_val = 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + gamma * next_val - values[t]
                gae = delta + gamma * gae_lambda * gae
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

        for _ in range(ppo_epochs):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * adv_t
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.smooth_l1_loss(vals, ret_t)
            loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        episode_count += batch_size
        avg_reward = sum(batch_rewards) / len(batch_rewards)
        metrics = {"episode": episode_count, "avg_reward": avg_reward,
                   "entropy": entropy.item()}
        history.append(metrics)

        if episode_count % print_every == 0:
            print(f"  Episode {episode_count:4d} | Avg Reward: {avg_reward:7.1f} | "
                  f"Entropy: {entropy.item():.3f}")

    return history


def interleaved_training(wm: TokenGraphWorldModel, an: ActionNetwork,
                         env: ImageClassificationEnv, rounds: int = 5,
                         episodes_per_round: int = 200,
                         expand_per_round: int = 100) -> list[dict]:
    """Interleaved WM expansion + AN training."""
    results = []
    for r in range(rounds):
        print(f"\n  --- Interleaved round {r+1}/{rounds} ---")

        # Expand WM with fresh data
        new_seqs = generate_mnist_teaching_set(
            num_per_digit=expand_per_round, split="train")
        for seq in new_seqs:
            wm.observe_sequence(seq)
        print(f"  Expanded WM: +{len(new_seqs)} sequences")

        # Train AN
        train_action_net(wm, an, env, num_episodes=episodes_per_round,
                         print_every=episodes_per_round)

        # Eval
        metrics = evaluate(wm, an, env, num_episodes=5)
        results.append(metrics)
        print(f"  Round {r+1} accuracy: {metrics['accuracy']:.1%}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tier", default="standard",
                        choices=["minimal", "standard", "comprehensive"])
    parser.add_argument("--difficulty", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--interleaved_rounds", type=int, default=5)
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 60)
    print("Image Classification — MNIST via WM Triangulation")
    print("=" * 60)

    # Step 1: Pre-teach WM
    wm = TokenGraphWorldModel()
    pre_teach_wm(wm, tier=args.tier)

    # Step 2: Inspect tokenization signal
    print("\n[2] Tokenization signal check...")
    from src.data_generators.image_tokenizer import load_mnist
    images, labels = load_mnist(split="test")
    for digit in range(min(5, 10 if args.difficulty > 1 else 5)):
        idx = np.where(labels == digit)[0][0]
        tokens = tokenize_image(images[idx])
        print(f"  Digit {digit}: {tokens}")

    # Step 3: Check WM triangulation
    print("\n[3] WM triangulation check...")
    for digit in range(min(3, 10)):
        idx = np.where(labels == digit)[0][0]
        patch_tokens = tokenize_image(images[idx])
        option_tokens = [[f"digit:{d}"] for d in range(5)]
        context = patch_tokens  # no trailing marker
        scores = wm.query_token_relevance(
            [opt[0] for opt in option_tokens], context_tokens=context)
        best = max(range(len(scores)), key=lambda i: scores[i])
        print(f"  Digit {digit} patches: {patch_tokens}")
        print(f"    Scores: {[f'{s:.3f}' for s in scores]} -> pick digit:{best}"
              f" {'CORRECT' if best == digit else 'WRONG'}")

    # Step 4: Train AN
    env = ImageClassificationEnv(difficulty=args.difficulty, split="test")
    input_size = wm.compact_output_size(num_options=env.NUM_ACTIONS)
    splits = wm.compact_component_splits(num_options=env.NUM_ACTIONS)
    if args.transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.NUM_ACTIONS,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size, env.NUM_ACTIONS, hidden_size=128,
                           component_splits=splits)

    print(f"\n[4] Training AN ({args.episodes} episodes, difficulty {args.difficulty})...")
    train_action_net(wm, an, env, num_episodes=args.episodes, print_every=100)

    # Step 5: Evaluate baseline
    print("\n[5] Baseline evaluation...")
    baseline = evaluate(wm, an, env, num_episodes=10)
    print(f"  Baseline accuracy: {baseline['accuracy']:.1%} "
          f"({baseline['correct']}/{baseline['total']})")

    # Step 6: Interleaved training
    print(f"\n[6] Interleaved training ({args.interleaved_rounds} rounds)...")
    interleaved = interleaved_training(
        wm, an, env, rounds=args.interleaved_rounds)

    # Final eval
    print("\n[7] Final evaluation...")
    final = evaluate(wm, an, env, num_episodes=10)
    print(f"  Final accuracy: {final['accuracy']:.1%} "
          f"({final['correct']}/{final['total']})")

    print("\n" + "=" * 60)
    print(f"  Baseline: {baseline['accuracy']:.1%}")
    print(f"  Final:    {final['accuracy']:.1%}")
    delta = final['accuracy'] - baseline['accuracy']
    print(f"  Delta:    {delta:+.1%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
