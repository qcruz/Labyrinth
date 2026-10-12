"""
Multi-Hop Traversal Test — Can the AN reason through equivalence chains?

Tests whether multi-hop WM queries enable the AN to solve problems that
require chaining through intermediate values.

Example: 7 + 3 = 2 * ?
  Hop 0: triangulate [7, +, 3] → finds intermediate value 10
  Hop 1: filter sequences containing [2, *] AND 10 → finds answer 5

Compares:
  1. Single-hop baseline (standard compact state — expected to fail on diff 2+)
  2. Multi-hop state (hop 0 + hop 1 relevance — should improve diff 2+)

Usage:
    python3 -m experiments.multi_hop_test
    python3 -m experiments.multi_hop_test --train 2000 --difficulty 2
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
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.token_math import generate_arithmetic_examples
from src.data_generators import starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains,
    generate_proof_sequences,
    equivalence_starter_library,
)


def evaluate(wm, an, env, num_episodes=10, use_multi_hop=False):
    """Run eval episodes, return accuracy."""
    correct = 0
    total = 0

    for _ in range(num_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False

        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()

            if use_multi_hop:
                hop_contexts = env.get_multi_hop_contexts()
                if hop_contexts:
                    state = wm.get_multi_hop_compact_state_tensor(
                        option_tokens, hop_contexts, max_hops=2
                    )
                else:
                    # Single-hop problem, use standard context
                    context = env.get_context_tokens()
                    state = wm.get_multi_hop_compact_state_tensor(
                        option_tokens, [context], max_hops=2
                    )
            else:
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context
                )

            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct", False):
                correct += 1

    return correct / max(total, 1)


def train_an(wm, an, env, num_episodes=200, batch_size=5, lr=3e-4,
             entropy_coeff=0.05, use_multi_hop=False, print_every=100):
    """Train AN with PPO."""
    optimizer = torch.optim.Adam(an.parameters(), lr=lr)
    gamma = 0.99
    gae_lambda = 0.95
    clip_epsilon = 0.2

    updates = num_episodes // batch_size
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

                if use_multi_hop:
                    hop_contexts = env.get_multi_hop_contexts()
                    if hop_contexts:
                        state = wm.get_multi_hop_compact_state_tensor(
                            option_tokens, hop_contexts, max_hops=2
                        )
                    else:
                        context = env.get_context_tokens()
                        state = wm.get_multi_hop_compact_state_tensor(
                            option_tokens, [context], max_hops=2
                        )
                else:
                    context = env.get_context_tokens()
                    state = wm.get_compact_state_tensor(
                        option_tokens, context_tokens=context
                    )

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

        for _ in range(4):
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

        ep = (update_i + 1) * batch_size
        if ep % print_every == 0:
            print(f"    Episode {ep:4d} | Entropy: {entropy.item():.3f}")


def diagnose_multi_hop(wm, env, num_problems=20):
    """Check whether multi-hop actually produces signal for specific problems."""
    print(f"\n  Multi-hop signal diagnosis ({num_problems} problems):")
    print(f"  {'Problem':<30} {'Hop0 best':>10} {'Hop1 best':>10} {'Answer':>8} {'H0 ok':>6} {'H1 ok':>6}")
    print(f"  {'─' * 72}")

    hop0_correct = 0
    hop1_correct = 0
    hop1_has_signal = 0

    for _ in range(num_problems):
        env._generate_problem()
        tokens = env.get_problem_tokens()
        option_tokens = env.get_option_tokens()
        hop_contexts = env.get_multi_hop_contexts()
        correct_idx = env.correct_idx
        answer = env.correct_answer

        wm.reset_memory()
        wm.observe_tokens(tokens, read_only=True)

        if not hop_contexts or len(hop_contexts) < 2:
            continue

        # Hop 0: what intermediate value does the left side produce?
        flat_options = [t[0] for t in option_tokens]
        hop0_scores = wm.query_token_relevance(flat_options, context_tokens=hop_contexts[0])

        # Also check what the LEFT side evaluates to (the target/pivot)
        # The target should be in the WM — check if any option matches it
        hop0_best_idx = max(range(len(hop0_scores)), key=lambda i: hop0_scores[i])
        hop0_best = flat_options[hop0_best_idx]
        hop0_has = max(hop0_scores) > 0

        # Hop 1: use best hop0 result as pivot
        pivot = hop0_best if hop0_has else "0"
        filter_tokens = hop_contexts[1] + [pivot]
        hop1_scores = wm.query_with_pivot(filter_tokens, option_tokens)
        hop1_best_idx = max(range(len(hop1_scores)), key=lambda i: hop1_scores[i])
        hop1_best = flat_options[hop1_best_idx]
        hop1_has = max(hop1_scores) > 0

        if hop1_has:
            hop1_has_signal += 1

        h0_ok = hop0_best_idx == correct_idx
        h1_ok = hop1_best_idx == correct_idx
        if h0_ok:
            hop0_correct += 1
        if h1_ok:
            hop1_correct += 1

        problem_str = " ".join(tokens)
        if len(problem_str) > 28:
            problem_str = problem_str[:25] + "..."
        print(f"  {problem_str:<30} {hop0_best:>10} {hop1_best:>10} {answer:>8} "
              f"{'✓' if h0_ok else '✗':>6} {'✓' if h1_ok else '✗':>6}")

    print(f"\n  Hop 0 correct: {hop0_correct}/{num_problems} ({hop0_correct/num_problems:.0%})")
    print(f"  Hop 1 correct: {hop1_correct}/{num_problems} ({hop1_correct/num_problems:.0%})")
    print(f"  Hop 1 has signal: {hop1_has_signal}/{num_problems}")


def run_test(args):
    print("=" * 70)
    print("  MULTI-HOP TRAVERSAL TEST")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Pre-teach WM with arithmetic + equivalence data ──
    print(f"\n  Pre-teaching WM...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64,
                               context_window=5, hops=2)

    # Standard arithmetic (needed for both hops)
    arith_data = generate_arithmetic_examples(args.pre_teach, max_val=40)
    wm.pre_teach(arith_data, verbose=False)

    # Equivalence chains and proof sequences
    equiv_data = equivalence_starter_library("standard")
    wm.pre_teach(equiv_data, verbose=False)

    proof_data = generate_proof_sequences(2000, max_val=30)
    wm.pre_teach(proof_data, verbose=False)

    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Diagnose multi-hop signal before training ──
    env = EquivalenceProofEnv(difficulty=args.difficulty)
    diagnose_multi_hop(wm, env, num_problems=20)

    # ── Train and compare: single-hop vs multi-hop ──
    num_options = 5
    rounds = args.rounds
    eps_per_round = args.train // rounds
    expand_per_round = args.pre_teach // rounds

    # --- Single-hop baseline ---
    print(f"\n  {'─' * 60}")
    print(f"  SINGLE-HOP BASELINE (difficulty {args.difficulty})")
    print(f"  {'─' * 60}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Fresh WM copy for fair comparison
    wm_single = TokenGraphWorldModel(node_dim=32, max_window_nodes=64,
                                      context_window=5, hops=2)
    wm_single.pre_teach(arith_data, verbose=False)
    wm_single.pre_teach(equiv_data, verbose=False)
    wm_single.pre_teach(proof_data, verbose=False)

    input_size_single = wm_single.compact_output_size(num_options=num_options)
    if args.transformer:
        an_single = TransformerActionNetwork(
            input_size=input_size_single, num_actions=num_options,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=wm_single.compact_component_splits())
    else:
        an_single = ActionNetwork(input_size=input_size_single,
                                   num_actions=num_options, hidden_size=128,
                                   component_splits=wm_single.compact_component_splits())

    env_single = EquivalenceProofEnv(difficulty=args.difficulty)
    print(f"  Training single-hop AN ({args.train} episodes, {rounds} rounds)...")
    for r in range(rounds):
        extra = generate_arithmetic_examples(expand_per_round, max_val=40)
        wm_single.pre_teach(extra, verbose=False)
        extra_proof = generate_proof_sequences(expand_per_round, max_val=30)
        wm_single.pre_teach(extra_proof, verbose=False)

        train_an(wm_single, an_single, env_single, num_episodes=eps_per_round,
                 use_multi_hop=False, print_every=200)

        if (r + 1) % 2 == 0 or r == rounds - 1:
            acc = evaluate(wm_single, an_single, env_single,
                          num_episodes=args.eval, use_multi_hop=False)
            print(f"    Round {r + 1}/{rounds}: {acc:.1%}")

    baseline_acc = evaluate(wm_single, an_single, env_single,
                           num_episodes=args.eval, use_multi_hop=False)

    # --- Multi-hop ---
    print(f"\n  {'─' * 60}")
    print(f"  MULTI-HOP (difficulty {args.difficulty})")
    print(f"  {'─' * 60}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Fresh WM copy
    wm_multi = TokenGraphWorldModel(node_dim=32, max_window_nodes=64,
                                     context_window=5, hops=2)
    wm_multi.pre_teach(arith_data, verbose=False)
    wm_multi.pre_teach(equiv_data, verbose=False)
    wm_multi.pre_teach(proof_data, verbose=False)

    input_size_multi = wm_multi.multi_hop_compact_output_size(
        num_options=num_options, max_hops=2
    )
    if args.transformer:
        an_multi = TransformerActionNetwork(
            input_size=input_size_multi, num_actions=num_options,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=wm_multi.multi_hop_compact_component_splits(
                num_options=num_options, max_hops=2))
    else:
        an_multi = ActionNetwork(
            input_size=input_size_multi, num_actions=num_options, hidden_size=128,
            component_splits=wm_multi.multi_hop_compact_component_splits(
                num_options=num_options, max_hops=2))

    env_multi = EquivalenceProofEnv(difficulty=args.difficulty)
    print(f"  Training multi-hop AN ({args.train} episodes, {rounds} rounds)...")
    print(f"  State size: {input_size_multi} dims "
          f"(vs {input_size_single} single-hop)")

    for r in range(rounds):
        extra = generate_arithmetic_examples(expand_per_round, max_val=40)
        wm_multi.pre_teach(extra, verbose=False)
        extra_proof = generate_proof_sequences(expand_per_round, max_val=30)
        wm_multi.pre_teach(extra_proof, verbose=False)

        train_an(wm_multi, an_multi, env_multi, num_episodes=eps_per_round,
                 use_multi_hop=True, print_every=200)

        if (r + 1) % 2 == 0 or r == rounds - 1:
            acc = evaluate(wm_multi, an_multi, env_multi,
                          num_episodes=args.eval, use_multi_hop=True)
            print(f"    Round {r + 1}/{rounds}: {acc:.1%}")

    multi_acc = evaluate(wm_multi, an_multi, env_multi,
                        num_episodes=args.eval, use_multi_hop=True)

    # ── Results ──
    print(f"\n{'=' * 70}")
    print(f"  RESULTS — Equivalence Proof (difficulty {args.difficulty})")
    print(f"{'=' * 70}")
    print(f"  Single-hop accuracy: {baseline_acc:.1%}")
    print(f"  Multi-hop accuracy:  {multi_acc:.1%}")
    delta = multi_acc - baseline_acc
    print(f"  Delta:               {delta:+.1%}")
    print()

    if delta > 0.05:
        print(f"  POSITIVE — Multi-hop traversal improves equivalence proof reasoning!")
    elif delta > -0.05:
        print(f"  NEUTRAL — No significant difference. May need more training or data.")
    else:
        print(f"  NEGATIVE — Multi-hop hurts. Investigate signal quality.")

    print(f"  Random baseline:     20.0% (5 options)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Hop Traversal Test")
    parser.add_argument("--difficulty", type=int, default=2,
                        help="Equivalence proof difficulty (1-4)")
    parser.add_argument("--pre_teach", type=int, default=5000,
                        help="Arithmetic pre-teaching examples")
    parser.add_argument("--train", type=int, default=2000,
                        help="Total AN training episodes")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Interleaved training rounds")
    parser.add_argument("--eval", type=int, default=20,
                        help="Eval episodes per measurement")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_test(args)
