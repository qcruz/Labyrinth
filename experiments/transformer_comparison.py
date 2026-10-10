"""
Transformer vs MLP Action Network — Head-to-head comparison.

Trains both architectures on the same WM and environment, then compares
accuracy. Tests across multiple domains to see where attention helps.

Usage:
    python3 -m experiments.transformer_comparison
    python3 -m experiments.transformer_comparison --domain facts --episodes 1000
"""

import argparse
import functools
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print = functools.partial(print, flush=True)

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.data_generators import (
    starter_library, generate_facts_teaching_set, facts_starter_library,
)
from src.data_generators.image_tokenizer import mnist_starter_library


def teach_wm(wm: TokenGraphWorldModel, domain: str) -> None:
    """Pre-teach WM for the given domain."""
    if domain == "math":
        seqs = starter_library(tier="standard")
    elif domain == "facts":
        seqs = facts_starter_library(tier="standard")
    elif domain == "image":
        seqs = mnist_starter_library(tier="minimal")
    else:
        raise ValueError(f"Unknown domain: {domain}")

    for seq in seqs:
        wm.observe_sequence(seq)
    print(f"  Taught {len(seqs)} sequences, {len(wm._neighbors)} nodes")


def make_env(domain: str):
    """Create environment for the given domain."""
    if domain == "math":
        from src.environments.token_math import TokenMathEnv
        return TokenMathEnv(difficulty=1)
    elif domain == "facts":
        from src.environments.facts_qa import FactsQAEnv
        return FactsQAEnv(difficulty=1)
    elif domain == "image":
        from src.environments.image_classification import ImageClassificationEnv
        return ImageClassificationEnv(difficulty=1, split="test")
    else:
        raise ValueError(f"Unknown domain: {domain}")


def evaluate(wm, an, env, num_episodes: int = 10) -> float:
    """Returns accuracy."""
    total_correct = 0
    total = 0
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
            total += 1
            if info.get("correct", False):
                total_correct += 1
    return total_correct / max(total, 1)


def train(wm, an, env, num_episodes: int = 500, batch_size: int = 5,
          ppo_epochs: int = 4, lr: float = 3e-4, entropy_coeff: float = 0.05,
          print_every: int = 100) -> list[dict]:
    """Train AN via PPO. Returns history."""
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

            gae = 0.0
            next_val = 0.0
            advantages, returns = [], []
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

        for _ in range(ppo_epochs):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.smooth_l1_loss(vals, ret_t)
            loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        episode_count += batch_size
        avg_reward = sum(batch_rewards) / len(batch_rewards)
        history.append({"episode": episode_count, "avg_reward": avg_reward})

        if episode_count % print_every == 0:
            print(f"    Ep {episode_count:4d} | Reward: {avg_reward:7.1f} | "
                  f"Entropy: {entropy.item():.3f}")

    return history


def run_comparison(domain: str, episodes: int, seed: int) -> dict:
    """Run MLP vs Transformer comparison on one domain."""
    print(f"\n{'='*50}")
    print(f"  Domain: {domain.upper()}")
    print(f"{'='*50}")

    # Shared WM
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    wm = TokenGraphWorldModel()
    print("\n  Teaching WM...")
    teach_wm(wm, domain)

    env = make_env(domain)
    splits = wm.compact_component_splits()
    input_size = wm.compact_output_size(num_options=env.num_actions())

    results = {}

    for arch_name, arch_cls, kwargs in [
        ("MLP", ActionNetwork, {"hidden_size": 128}),
        ("Transformer", TransformerActionNetwork,
         {"hidden_size": 64, "num_layers": 2, "num_heads": 4,
          "component_splits": splits}),
    ]:
        # Reset seeds so both get same training data order
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed + (1 if arch_name == "Transformer" else 0))

        an = arch_cls(input_size, env.num_actions(), **kwargs)
        params = sum(p.numel() for p in an.parameters())
        print(f"\n  --- {arch_name} ({params:,} params) ---")

        t0 = time.time()
        train(wm, an, env, num_episodes=episodes, print_every=episodes // 5)
        train_time = time.time() - t0

        acc = evaluate(wm, an, env, num_episodes=10)
        print(f"  {arch_name} accuracy: {acc:.1%} (trained in {train_time:.1f}s)")

        results[arch_name] = {"accuracy": acc, "params": params, "time": train_time}

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain", default="all",
                        choices=["math", "facts", "image", "all"])
    parser.add_argument("--episodes", type=int, default=1000)
    args = parser.parse_args()

    print("Transformer vs MLP — Action Network Comparison")
    print("=" * 50)

    domains = ["math", "facts", "image"] if args.domain == "all" else [args.domain]
    all_results = {}

    for domain in domains:
        all_results[domain] = run_comparison(domain, args.episodes, args.seed)

    # Summary
    print("\n" + "=" * 60)
    print(f"{'Domain':<12} {'MLP':>10} {'Transformer':>14} {'Delta':>10}")
    print("-" * 60)
    for domain, results in all_results.items():
        mlp_acc = results["MLP"]["accuracy"]
        tfm_acc = results["Transformer"]["accuracy"]
        delta = tfm_acc - mlp_acc
        print(f"{domain:<12} {mlp_acc:>9.1%} {tfm_acc:>13.1%} {delta:>+9.1%}")
    print("=" * 60)


if __name__ == "__main__":
    main()
