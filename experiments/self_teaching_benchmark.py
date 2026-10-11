"""
Self-Teaching Benchmark — Test AN→WM write-back.

Compares three conditions:
  1. Baseline: answer-only, WM is read-only during training
  2. Write-back (all): every answer gets written to WM as a teaching sequence
  3. Write-back (correct only): only correct answers get written

The write-back is transparent to the AN — same action space, same training.
The difference is that the WM grows during training based on the AN's outputs.
Correct answers reinforce knowledge, wrong answers add noise.

Usage:
    python3 -m experiments.self_teaching_benchmark
    python3 -m experiments.self_teaching_benchmark --train 500 --eval 15
"""

import argparse
import random
import sys
import os
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.analogy import AnalogyEnv
from src.environments.self_teaching import WriteBackWrapper


def train_and_evaluate(wm, env, train_episodes=500, eval_episodes=15,
                       use_transformer=False):
    """Train a fresh AN on env using WM, return accuracy."""
    input_size = wm.compact_output_size(num_options=5)
    component_splits = wm.compact_component_splits()
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=component_splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                           hidden_size=128, component_splits=component_splits)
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

        if not all_states:
            continue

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
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Evaluate (no write-back during eval)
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


def grade(acc: float) -> str:
    if acc >= 0.80: return "A"
    if acc >= 0.60: return "B"
    if acc >= 0.40: return "C"
    if acc >= 0.25: return "D"
    return "F"


def run_benchmark(args):
    print("=" * 65)
    print("  SELF-TEACHING BENCHMARK (AN→WM Write-Back)")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Build data
    print("\n  Loading data...")
    math_data = starter_library("standard")
    facts_data = facts_starter_library("standard")
    text_data = text_starter_library("standard")
    all_data = list(math_data) + list(facts_data) + list(text_data)
    random.shuffle(all_data)
    print(f"    total: {len(all_data)} teach sequences")

    env_specs = [
        ("FactsQA", lambda: FactsQAEnv(difficulty=1)),
        ("Sequence", lambda: SequenceCompletionEnv(difficulty=1)),
        ("Analogy", lambda: AnalogyEnv(difficulty=1)),
    ]

    results = {}

    for env_name, make_env in env_specs:
        print(f"\n  [{env_name.upper()}]")

        # Condition 1: Baseline (no write-back)
        wm1 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm1.pre_teach(all_data, verbose=False)
        d1 = wm1.get_diagnostics()
        env1 = make_env()
        print(f"    Baseline...", end="", flush=True)
        acc_base = train_and_evaluate(wm1, env1, args.train, args.eval)
        d1_after = wm1.get_diagnostics()
        print(f" {acc_base:.1%}  "
              f"(WM: {d1['total_nodes']}→{d1_after['total_nodes']} nodes)")

        # Condition 2: Write-back (all answers)
        wm2 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm2.pre_teach(all_data, verbose=False)
        env2 = WriteBackWrapper(make_env(), wm2, write_on_correct_only=False)
        print(f"    Write-back (all)...", end="", flush=True)
        acc_all = train_and_evaluate(wm2, env2, args.train, args.eval)
        d2_after = wm2.get_diagnostics()
        print(f" {acc_all:.1%}  "
              f"(WM: {d1['total_nodes']}→{d2_after['total_nodes']} nodes, "
              f"writes: {env2.writes_made})")

        # Condition 3: Write-back (correct only)
        wm3 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm3.pre_teach(all_data, verbose=False)
        env3 = WriteBackWrapper(make_env(), wm3, write_on_correct_only=True)
        print(f"    Write-back (correct)...", end="", flush=True)
        acc_correct = train_and_evaluate(wm3, env3, args.train, args.eval)
        d3_after = wm3.get_diagnostics()
        print(f" {acc_correct:.1%}  "
              f"(WM: {d1['total_nodes']}→{d3_after['total_nodes']} nodes, "
              f"writes: {env3.writes_made})")

        results[env_name] = {
            "baseline": acc_base,
            "write_all": acc_all,
            "write_correct": acc_correct,
        }

    # Summary
    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Task':<12} {'Baseline':>10} {'WB-All':>10} {'WB-Correct':>12} "
          f"{'Δ(All)':>8} {'Δ(Corr)':>9}")
    print(f"  {'─' * 63}")

    for name, r in results.items():
        b, wa, wc = r["baseline"], r["write_all"], r["write_correct"]
        print(f"  {name:<12} {b:>9.1%} {wa:>9.1%} {wc:>11.1%} "
              f"{wa-b:>+7.1%} {wc-b:>+8.1%}")

    avg_b = sum(r["baseline"] for r in results.values()) / len(results)
    avg_wa = sum(r["write_all"] for r in results.values()) / len(results)
    avg_wc = sum(r["write_correct"] for r in results.values()) / len(results)
    print(f"  {'─' * 63}")
    print(f"  {'AVERAGE':<12} {avg_b:>9.1%} {avg_wa:>9.1%} {avg_wc:>11.1%} "
          f"{avg_wa-avg_b:>+7.1%} {avg_wc-avg_b:>+8.1%}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-Teaching Benchmark")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=15,
                        help="Eval episodes per condition")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()
    run_benchmark(args)
