"""
New Tasks Benchmark — Test current WM+AN on new task types.

Tests 4 new environments against the unified WM (all existing domains):
  1. Analogy completion: "France:Paris :: Germany:?" -> Berlin
  2. Category membership: "mammal includes ?" -> cat
  3. Sequence completion: "Monday, Tuesday, Wednesday, ?" -> Thursday
  4. Text generation: multi-token autoregressive output

Each env gets:
  - A baseline with the unified WM (no new teaching)
  - An interleaved run with domain-relevant expansion data
  - Comparison to show whether the existing WM already has useful knowledge

Usage:
    python3 -m experiments.new_tasks_benchmark
    python3 -m experiments.new_tasks_benchmark --train 500 --eval 15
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
from src.data_generators.text_generator import text_starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.analogy import AnalogyEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.text_generation import (
    TextGenerationEnv, text_generation_starter_library,
)


def train_and_evaluate(wm, env, train_episodes=300, eval_episodes=10,
                       interleaved_data=None, interleaved_rounds=5,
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
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        # Interleaved expansion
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


def grade(acc: float) -> str:
    if acc >= 0.80: return "A"
    if acc >= 0.60: return "B"
    if acc >= 0.40: return "C"
    if acc >= 0.25: return "D"
    return "F"


def run_benchmark(args):
    print("=" * 70)
    print("  NEW TASKS BENCHMARK")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Build unified WM with all existing domain data ──
    print("\n  Loading teaching data...")
    t0 = time.time()

    math_data = starter_library("standard", domain="math")
    facts_data = facts_starter_library("standard")
    text_data = text_starter_library("standard")
    textgen_data = text_generation_starter_library("standard")

    # Combine all teaching data
    all_teach = list(math_data) + list(facts_data) + list(text_data) + list(textgen_data)
    random.shuffle(all_teach)

    # Expansion data
    facts_expand = facts_starter_library("comprehensive")
    textgen_expand = text_generation_starter_library("comprehensive")

    print(f"    math: {len(math_data)}, facts: {len(facts_data)}, "
          f"text: {len(text_data)}, textgen: {len(textgen_data)}")
    print(f"    total: {len(all_teach)} teach sequences")
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # Pre-teach unified WM
    print("\n  Pre-teaching unified WM...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_teach, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Define new tasks ──
    tasks = {
        "analogy": {
            "env": AnalogyEnv(difficulty=1),
            "expand": facts_expand,
            "desc": "A:B :: C:? relational transfer",
        },
        "category": {
            "env": CategoryMembershipEnv(difficulty=1),
            "expand": facts_expand,
            "desc": "category includes ? (one-to-many)",
        },
        "sequence": {
            "env": SequenceCompletionEnv(difficulty=1),
            "expand": facts_expand,
            "desc": "Mon, Tue, Wed -> ? (ordinal chains)",
        },
        "textgen": {
            "env": TextGenerationEnv(difficulty=1),
            "expand": textgen_expand,
            "desc": "multi-token autoregressive generation",
        },
    }

    # ── Run benchmarks ──
    results = {}

    for name, task in tasks.items():
        print(f"\n  [{name.upper()}] {task['desc']}")

        # Condition 1: Unified WM, no interleaving (cold start)
        print(f"    Cold (no interleave)...", end=" ", flush=True)
        wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy.load_state_dict(wm.state_dict())
        cold = train_and_evaluate(wm_copy, task["env"], args.train, args.eval,
                                  interleaved_data=None, interleaved_rounds=0,
                                  use_transformer=args.transformer)
        print(f"{cold:.1%}")

        # Condition 2: Unified WM + interleaved expansion
        print(f"    Interleaved...", end=" ", flush=True)
        wm_copy2 = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy2.load_state_dict(wm.state_dict())
        interleaved = train_and_evaluate(wm_copy2, task["env"], args.train, args.eval,
                                         interleaved_data=task["expand"],
                                         interleaved_rounds=5,
                                         use_transformer=args.transformer)
        print(f"{interleaved:.1%}")

        results[name] = {"cold": cold, "interleaved": interleaved}

    # ── Summary ──
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"\n  {'Task':<15} {'Cold':>8} {'Interleaved':>12} {'Delta':>8} {'Grade':>6}")
    print(f"  {'─' * 51}")

    for name in tasks:
        c = results[name]["cold"]
        il = results[name]["interleaved"]
        d = il - c
        g = grade(il)
        print(f"  {name:<15} {c:>7.1%} {il:>11.1%} {d:>+7.1%} {g:>5}")

    avg_cold = sum(r["cold"] for r in results.values()) / len(results)
    avg_il = sum(r["interleaved"] for r in results.values()) / len(results)
    print(f"  {'─' * 51}")
    print(f"  {'AVERAGE':<15} {avg_cold:>7.1%} {avg_il:>11.1%} "
          f"{avg_il - avg_cold:>+7.1%} {grade(avg_il):>5}")

    print("\n  Random baseline: 20% (1/5 options)")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="New Tasks Benchmark")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes per task")
    parser.add_argument("--eval", type=int, default=15,
                        help="Eval episodes per task")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_benchmark(args)
