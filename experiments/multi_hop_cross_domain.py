"""
Multi-Hop Cross-Domain Test — Generalized multi-hop across all v2 domains.

Validates that multi-hop traversal:
  1. Does NOT regress single-hop domains (TokenMath, FactsQA, TextPrediction)
  2. DOES improve multi-hop domains (EquivalenceProof)

Uses WM-derived pivot candidates (find_pivot_candidates) rather than
answer-option pivots, making the mechanism domain-agnostic.

Usage:
    python3 -m experiments.multi_hop_cross_domain
    python3 -m experiments.multi_hop_cross_domain --train 2000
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
from src.environments.token_math import TokenMathEnv, generate_arithmetic_examples
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.text_prediction import TextPredictionEnv
from src.data_generators import (
    starter_library,
    generate_text_teaching_set, text_starter_library,
    generate_facts_teaching_set, facts_starter_library,
    generate_equivalence_chains, equivalence_starter_library,
)
from src.data_generators.equivalence_generator import generate_proof_sequences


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
             entropy_coeff=0.05, use_multi_hop=False, print_every=200):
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
            print(f"      Episode {ep:4d} | Entropy: {entropy.item():.3f}")


def train_domain(wm, env, train_eps, rounds, expand_fn, use_multi_hop,
                 label="", use_transformer=False):
    """Train AN on a single domain with interleaved WM expansion."""
    num_options = 5
    if use_multi_hop:
        input_size = wm.multi_hop_compact_output_size(num_options, max_hops=2)
        splits = wm.multi_hop_compact_component_splits(num_options, max_hops=2)
    else:
        input_size = wm.compact_output_size(num_options)
        splits = wm.compact_component_splits(num_options)

    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=num_options,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=num_options,
                           hidden_size=128, component_splits=splits)

    eps_per_round = train_eps // rounds
    for r in range(rounds):
        expand_fn(wm)
        train_an(wm, an, env, num_episodes=eps_per_round,
                 use_multi_hop=use_multi_hop, print_every=500)

        if (r + 1) == rounds:
            acc = evaluate(wm, an, env, num_episodes=10,
                          use_multi_hop=use_multi_hop)
            print(f"    {label} round {r+1}/{rounds}: {acc:.1%}")

    final = evaluate(wm, an, env, num_episodes=20, use_multi_hop=use_multi_hop)
    return final


def run_test(args):
    print("=" * 70)
    print("  MULTI-HOP CROSS-DOMAIN TEST")
    print("=" * 70)

    # ── Build shared WM with all-domain knowledge ──
    print(f"\n  Pre-teaching WM across all domains...")

    def build_wm():
        wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64,
                                   context_window=5, hops=2)
        # Math
        math_data = starter_library("standard", domain="math")
        wm.pre_teach(math_data, verbose=False)
        arith_data = generate_arithmetic_examples(3000, max_val=40)
        wm.pre_teach(arith_data, verbose=False)

        # Equivalence
        equiv_data = equivalence_starter_library("standard")
        wm.pre_teach(equiv_data, verbose=False)
        proof_data = generate_proof_sequences(2000, max_val=30)
        wm.pre_teach(proof_data, verbose=False)

        # Facts
        facts_data = facts_starter_library("standard")
        wm.pre_teach(facts_data, verbose=False)

        # Text
        text_data = text_starter_library("standard")
        wm.pre_teach(text_data, verbose=False)

        return wm

    wm_template = build_wm()
    diag = wm_template.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Domain configs ──
    domains = {
        "TokenMath (d1)": {
            "env_fn": lambda: TokenMathEnv(difficulty=1),
            "expand_fn": lambda wm: wm.pre_teach(
                generate_arithmetic_examples(500, max_val=40), verbose=False
            ),
            "train_eps": args.train,
            "is_multi_hop": False,
        },
        "FactsQA": {
            "env_fn": lambda: FactsQAEnv(),
            "expand_fn": lambda wm: wm.pre_teach(
                generate_facts_teaching_set(200), verbose=False
            ),
            "train_eps": args.train,
            "is_multi_hop": False,
        },
        "TextPrediction": {
            "env_fn": lambda: TextPredictionEnv(),
            "expand_fn": lambda wm: wm.pre_teach(
                generate_text_teaching_set(200), verbose=False
            ),
            "train_eps": args.train,
            "is_multi_hop": False,
        },
        "EquivProof (d2)": {
            "env_fn": lambda: EquivalenceProofEnv(difficulty=2),
            "expand_fn": lambda wm: (
                wm.pre_teach(generate_arithmetic_examples(500, max_val=40), verbose=False),
                wm.pre_teach(generate_proof_sequences(500, max_val=30), verbose=False),
            ),
            "train_eps": args.train,
            "is_multi_hop": True,
        },
    }

    results = {}

    for domain_name, config in domains.items():
        print(f"\n  {'─' * 60}")
        print(f"  {domain_name}")
        print(f"  {'─' * 60}")

        env = config["env_fn"]()

        # Single-hop
        print(f"  [single-hop]")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        wm_s = build_wm()
        acc_single = train_domain(
            wm_s, env, config["train_eps"], args.rounds,
            config["expand_fn"], use_multi_hop=False,
            label=f"{domain_name} single",
            use_transformer=args.transformer,
        )

        # Multi-hop
        print(f"  [multi-hop]")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        wm_m = build_wm()
        acc_multi = train_domain(
            wm_m, env, config["train_eps"], args.rounds,
            config["expand_fn"], use_multi_hop=True,
            label=f"{domain_name} multi",
            use_transformer=args.transformer,
        )

        results[domain_name] = {
            "single": acc_single,
            "multi": acc_multi,
            "is_multi_hop": config["is_multi_hop"],
        }

    # ── Results ──
    print(f"\n{'=' * 70}")
    print(f"  RESULTS — Cross-Domain Multi-Hop Comparison")
    print(f"{'=' * 70}")
    print(f"  {'Domain':<22} {'Type':<12} {'Single':>10} {'Multi':>10} {'Delta':>10}")
    print(f"  {'─' * 66}")

    regressions = 0
    improvements = 0

    for name, r in results.items():
        dtype = "multi-hop" if r["is_multi_hop"] else "single-hop"
        delta = r["multi"] - r["single"]

        if not r["is_multi_hop"] and delta < -0.05:
            regressions += 1
            verdict = " ← REGRESSION"
        elif r["is_multi_hop"] and delta > 0.05:
            improvements += 1
            verdict = " ← IMPROVED"
        else:
            verdict = ""

        print(f"  {name:<22} {dtype:<12} {r['single']:>9.1%} {r['multi']:>9.1%} "
              f"{delta:>+9.1%}{verdict}")

    print(f"\n  Random baseline: 20.0%")
    print()

    if regressions == 0 and improvements > 0:
        print(f"  PASS — Multi-hop helps target domains without regressing others.")
    elif regressions == 0:
        print(f"  NEUTRAL — No regressions, but no improvements either.")
        print(f"  Multi-hop state is safely additive. Signal quality may need work.")
    else:
        print(f"  ISSUE — {regressions} single-hop domain(s) regressed.")
        print(f"  Multi-hop state may add noise that confuses single-hop AN.")

    print(f"{'=' * 70}")

    # ── Pivot candidate diagnosis ──
    print(f"\n  Pivot candidate diagnosis (WM-derived pivots):")
    wm_diag = build_wm()
    test_contexts = [
        ("Math:  7 + 3", ["7", "+", "3"]),
        ("Math:  5 * 4", ["5", "*", "4"]),
        ("Facts: France has_capital", ["France", "has_capital"]),
        ("Text:  the cat", ["the", "cat"]),
    ]
    for label, ctx in test_contexts:
        token_ids = [wm_diag.vocab[t] for t in ctx if t in wm_diag.vocab]
        wm_diag.activate(token_ids)
        pivots = wm_diag.find_pivot_candidates(ctx, k=5)
        pivot_str = ", ".join(f"{t}({s:.2f})" for t, s in pivots[:5])
        print(f"    {label:<30} → {pivot_str if pivot_str else '(no signal)'}")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Hop Cross-Domain Test")
    parser.add_argument("--train", type=int, default=1000,
                        help="Training episodes per domain")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Interleaved training rounds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_test(args)
