"""
Cross-Domain Unified WM Experiment

Tests whether a single WM trained on ALL domains (math, facts, text, image)
helps, hurts, or has no effect vs single-domain baselines.

Conditions per domain:
  Baseline: single-domain WM -> domain task
  Unified:  all-domain WM   -> domain task

Measures:
  - Per-domain transfer delta (unified - baseline)
  - WM graph stats (nodes, edges) to quantify dilution
  - Positive transfer, negative interference, or neutral coexistence

Usage:
    python3 -m experiments.cross_domain
    python3 -m experiments.cross_domain --train 500 --eval 15 --tier standard
    python3 -m experiments.cross_domain --skip-image   # skip MNIST if not downloaded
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
from src.environments.token_math import TokenMathEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.image_classification import ImageClassificationEnv
from src.data_generators import starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.image_tokenizer import mnist_starter_library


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


def wm_stats(wm) -> str:
    """One-line WM graph summary."""
    d = wm.get_diagnostics()
    return f"{d['total_nodes']} nodes, {d['total_edges']} edges"


def run_experiment(args):
    print("=" * 70)
    print("  CROSS-DOMAIN UNIFIED WM EXPERIMENT")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Load teaching sets ──
    print("\n  Loading teaching data...")
    t0 = time.time()

    domains = {}

    # Math
    domains["math"] = {
        "teach": starter_library("standard", domain="math"),
        "expand": starter_library("comprehensive", domain="math"),
        "make_env": lambda: TokenMathEnv(difficulty=1),
    }

    # Facts
    domains["facts"] = {
        "teach": facts_starter_library("standard"),
        "expand": facts_starter_library("comprehensive"),
        "make_env": lambda: FactsQAEnv(difficulty=1),
    }

    # Text
    domains["text"] = {
        "teach": text_starter_library("standard"),
        "expand": text_starter_library("comprehensive"),
        "make_env": lambda: TextPredictionEnv(difficulty=1),
    }

    # Image (optional)
    if not args.skip_image:
        domains["image"] = {
            "teach": mnist_starter_library(args.tier),
            "expand": mnist_starter_library("comprehensive"),
            "make_env": lambda: ImageClassificationEnv(difficulty=1, split="test"),
        }

    for name, d in domains.items():
        print(f"    {name}: {len(d['teach'])} teach, {len(d['expand'])} expand")
    print(f"  Data loaded in {time.time() - t0:.1f}s")

    # ── Build unified teaching set ──
    combined_teach = []
    combined_expand = []
    for d in domains.values():
        combined_teach.extend(d["teach"])
        combined_expand.extend(d["expand"])
    random.shuffle(combined_teach)
    random.shuffle(combined_expand)
    print(f"  Combined: {len(combined_teach)} teach, {len(combined_expand)} expand")

    # ── Phase 1: Single-domain baselines ──
    print("\n" + "-" * 70)
    print("  PHASE 1: Single-Domain Baselines")
    print("-" * 70)

    baselines = {}
    for name, d in domains.items():
        print(f"\n  [{name.upper()}] Single-domain WM -> {name} task...")
        wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm.pre_teach(d["teach"], verbose=False)
        print(f"    WM: {wm_stats(wm)}")
        env = d["make_env"]()
        acc = train_and_evaluate(wm, env, args.train, args.eval,
                                 interleaved_data=d["expand"],
                                 interleaved_rounds=args.rounds,
                                 use_transformer=args.transformer)
        baselines[name] = acc
        print(f"    Accuracy: {acc:.1%}")

    # ── Phase 2: Unified WM ──
    print("\n" + "-" * 70)
    print("  PHASE 2: Unified WM (all domains)")
    print("-" * 70)

    wm_unified = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_unified.pre_teach(combined_teach, verbose=False)
    print(f"\n  Unified WM: {wm_stats(wm_unified)}")

    unified = {}
    for name, d in domains.items():
        print(f"\n  [UNIFIED -> {name.upper()}] All-domain WM -> {name} task...")
        # Clone unified WM so interleaved expansion for one domain
        # doesn't pollute the base for others
        wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy.load_state_dict(wm_unified.state_dict())
        env = d["make_env"]()
        # Interleave with domain-specific expansion data
        acc = train_and_evaluate(wm_copy, env, args.train, args.eval,
                                 interleaved_data=d["expand"],
                                 interleaved_rounds=args.rounds,
                                 use_transformer=args.transformer)
        unified[name] = acc
        print(f"    Accuracy: {acc:.1%}")

    # ── Phase 3: Unified WM with ALL-domain interleaved expansion ──
    print("\n" + "-" * 70)
    print("  PHASE 3: Unified WM + All-Domain Interleaved Expansion")
    print("-" * 70)

    unified_all_expand = {}
    for name, d in domains.items():
        print(f"\n  [UNIFIED+ALL -> {name.upper()}] All-domain WM + all-domain expand -> {name} task...")
        wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy.load_state_dict(wm_unified.state_dict())
        env = d["make_env"]()
        acc = train_and_evaluate(wm_copy, env, args.train, args.eval,
                                 interleaved_data=combined_expand,
                                 interleaved_rounds=args.rounds,
                                 use_transformer=args.transformer)
        unified_all_expand[name] = acc
        print(f"    Accuracy: {acc:.1%}")

    # ── Results ──
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)

    domain_names = list(domains.keys())

    print(f"\n  {'Domain':<12} {'Baseline':>10} {'Unified':>10} {'Uni+AllExp':>10} "
          f"{'Delta(U)':>10} {'Delta(UAE)':>10}")
    print(f"  {'─' * 64}")

    deltas_u = {}
    deltas_uae = {}
    for name in domain_names:
        b = baselines[name]
        u = unified[name]
        uae = unified_all_expand[name]
        du = u - b
        duae = uae - b
        deltas_u[name] = du
        deltas_uae[name] = duae
        print(f"  {name:<12} {b:>9.1%} {u:>9.1%} {uae:>9.1%} "
              f"{du:>+9.1%} {duae:>+9.1%}")

    print(f"  {'─' * 64}")

    # Averages
    avg_b = sum(baselines[n] for n in domain_names) / len(domain_names)
    avg_u = sum(unified[n] for n in domain_names) / len(domain_names)
    avg_uae = sum(unified_all_expand[n] for n in domain_names) / len(domain_names)
    print(f"  {'AVERAGE':<12} {avg_b:>9.1%} {avg_u:>9.1%} {avg_uae:>9.1%} "
          f"{avg_u - avg_b:>+9.1%} {avg_uae - avg_b:>+9.1%}")

    # Interpretation
    print(f"\n  WM Graph Sizes:")
    for name, d in domains.items():
        wm_single = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_single.pre_teach(d["teach"], verbose=False)
        ds = wm_single.get_diagnostics()
        print(f"    {name}: {ds['total_nodes']} nodes, {ds['total_edges']} edges")
    du = wm_unified.get_diagnostics()
    print(f"    UNIFIED: {du['total_nodes']} nodes, {du['total_edges']} edges")

    print()
    all_deltas = list(deltas_u.values()) + list(deltas_uae.values())
    if any(d > 0.02 for d in all_deltas):
        pos = [n for n in domain_names
               if deltas_u[n] > 0.02 or deltas_uae[n] > 0.02]
        print(f"  POSITIVE TRANSFER in: {', '.join(pos)}")
    if any(d < -0.05 for d in all_deltas):
        neg = [n for n in domain_names
               if deltas_u[n] < -0.05 or deltas_uae[n] < -0.05]
        print(f"  NEGATIVE INTERFERENCE in: {', '.join(neg)}")
    if all(-0.05 <= d <= 0.02 for d in all_deltas):
        print("  NEUTRAL: all domains coexist without significant interaction")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Domain Unified WM Experiment")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=15,
                        help="Eval episodes per condition")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Interleaved expansion rounds")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--tier", type=str, default="standard",
                        choices=["minimal", "standard", "comprehensive"],
                        help="Teaching set tier")
    parser.add_argument("--skip-image", action="store_true",
                        help="Skip image domain (if MNIST not available)")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_experiment(args)
