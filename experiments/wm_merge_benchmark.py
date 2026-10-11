"""
WM Merge Benchmark — Can agents absorb each other's knowledge?

Tests the Agario concept: two agents with non-overlapping knowledge
merge their WMs. The key question: can the AN use newly-merged
knowledge WITHOUT retraining?

Protocol:
  1. Create Agent A (geography) and Agent B (taxonomy)
  2. Train each AN on their own domain
  3. Evaluate each on BOTH domains (baseline — expect failure on other's domain)
  4. Merge B's knowledge into A's WM
  5. Re-evaluate A on both domains WITHOUT retraining AN
  6. Compare: merged accuracy vs baseline

If the AN can use merged knowledge without retraining, the architecture
supports knowledge absorption through graph integration.

Usage:
    python3 -m experiments.wm_merge_benchmark
    python3 -m experiments.wm_merge_benchmark --transformer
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
from src.data_generators.facts_generator import (
    facts_starter_library, _geography_sequences, _taxonomy_sequences,
    _temporal_sequences, _science_sequences,
)
from src.environments.facts_qa import FactsQAEnv


class DomainFactsQAEnv(FactsQAEnv):
    """FactsQA restricted to specific relation types."""

    def __init__(self, relations: list[str], difficulty: int = 1):
        super().__init__(difficulty=difficulty)
        self._target_relations = set(relations)
        # Filter questions to only include target relations
        self.questions = [
            q for q in self.questions
            if q[0][1] in self._target_relations
        ]
        if not self.questions:
            raise ValueError(f"No questions found for relations: {relations}")


def train_an(wm, env, train_episodes=500, use_transformer=False):
    """Train a fresh AN on env using WM."""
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

        if not all_states:
            continue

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

    return an


def evaluate(wm, an, env, eval_episodes=15):
    """Evaluate AN on env without training."""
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


def run_benchmark(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 65)
    print(f"  WM MERGE BENCHMARK (Agario) — {an_type} AN")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Domain A: Geography (capitals, continents)
    # Domain B: Taxonomy (animals, categories)
    geo_data = _geography_sequences()
    tax_data = _taxonomy_sequences()
    temp_data = _temporal_sequences()
    sci_data = _science_sequences()

    print(f"\n  Domain A (geography): {len(geo_data)} sequences")
    print(f"  Domain B (taxonomy):  {len(tax_data)} sequences")

    # Build separate WMs
    print("\n  Building Agent A (geography only)...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(geo_data + temp_data, verbose=False)  # geo + temporal
    diag_a = wm_a.get_diagnostics()
    print(f"    WM-A: {diag_a['total_nodes']} nodes, {diag_a['total_edges']} edges")

    print("  Building Agent B (taxonomy only)...")
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_b.pre_teach(tax_data + sci_data, verbose=False)  # taxonomy + science
    diag_b = wm_b.get_diagnostics()
    print(f"    WM-B: {diag_b['total_nodes']} nodes, {diag_b['total_edges']} edges")

    # Create domain-specific envs
    geo_env = DomainFactsQAEnv(["has_capital", "is_capital_of"], difficulty=1)
    tax_env = DomainFactsQAEnv(["is_a"], difficulty=1)

    # Train Agent A on geography
    print(f"\n  Training Agent A on geography ({args.train} eps)...")
    an_a = train_an(wm_a, geo_env, args.train, args.transformer)

    # ── Baseline: Agent A on both domains ──
    print("\n  ── BASELINE (before merge) ──")
    acc_a_geo = evaluate(wm_a, an_a, geo_env, args.eval)
    acc_a_tax = evaluate(wm_a, an_a, tax_env, args.eval)
    print(f"    Agent A on geography:  {acc_a_geo:.1%}")
    print(f"    Agent A on taxonomy:   {acc_a_tax:.1%}  (no knowledge)")

    # ── Merge: Add B's knowledge to A's WM ──
    print("\n  ── MERGE (absorb Agent B's knowledge) ──")
    wm_a.pre_teach(tax_data + sci_data, verbose=False)
    diag_merged = wm_a.get_diagnostics()
    print(f"    WM-A after merge: {diag_merged['total_nodes']} nodes, "
          f"{diag_merged['total_edges']} edges")
    print(f"    (+{diag_merged['total_nodes'] - diag_a['total_nodes']} nodes, "
          f"+{diag_merged['total_edges'] - diag_a['total_edges']} edges)")

    # ── Post-merge: Agent A on both domains WITHOUT retraining ──
    print("\n  ── POST-MERGE (no AN retraining) ──")
    acc_merged_geo = evaluate(wm_a, an_a, geo_env, args.eval)
    acc_merged_tax = evaluate(wm_a, an_a, tax_env, args.eval)
    print(f"    Agent A on geography:  {acc_merged_geo:.1%}  "
          f"(was {acc_a_geo:.1%}, Δ{acc_merged_geo-acc_a_geo:+.1%})")
    print(f"    Agent A on taxonomy:   {acc_merged_tax:.1%}  "
          f"(was {acc_a_tax:.1%}, Δ{acc_merged_tax-acc_a_tax:+.1%})")

    # ── Retrained: Agent A on merged WM ──
    print(f"\n  ── RETRAINED on merged WM ({args.train} eps) ──")
    # Train on geography (same domain) but with merged WM
    an_a_retrained = train_an(wm_a, geo_env, args.train, args.transformer)
    acc_retrained_geo = evaluate(wm_a, an_a_retrained, geo_env, args.eval)
    acc_retrained_tax = evaluate(wm_a, an_a_retrained, tax_env, args.eval)
    print(f"    Agent A on geography:  {acc_retrained_geo:.1%}")
    print(f"    Agent A on taxonomy:   {acc_retrained_tax:.1%}")

    # ── Summary ──
    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Condition':<25} {'Geography':>12} {'Taxonomy':>12}")
    print(f"  {'─' * 50}")
    print(f"  {'Baseline (A only)':<25} {acc_a_geo:>11.1%} {acc_a_tax:>11.1%}")
    print(f"  {'After merge (no retrain)':<25} {acc_merged_geo:>11.1%} {acc_merged_tax:>11.1%}")
    print(f"  {'After merge (retrained)':<25} {acc_retrained_geo:>11.1%} {acc_retrained_tax:>11.1%}")
    print(f"  {'─' * 50}")

    # Key metrics
    transfer = acc_merged_tax - acc_a_tax
    retention = acc_merged_geo - acc_a_geo
    print(f"\n  Knowledge transfer (taxonomy): {transfer:+.1%}")
    print(f"  Knowledge retention (geography): {retention:+.1%}")

    if transfer > 0.1:
        print(f"\n  ✓ Successful knowledge absorption — AN uses merged "
              f"knowledge without retraining")
    elif transfer > 0.0:
        print(f"\n  ~ Partial transfer — AN benefits from merge but "
              f"needs retraining for full use")
    else:
        print(f"\n  ✗ No transfer — AN cannot use merged knowledge "
              f"without retraining")

    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WM Merge Benchmark")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=15,
                        help="Eval episodes per condition")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transformer", action="store_true",
                        help="Use TransformerActionNetwork")
    args = parser.parse_args()
    run_benchmark(args)
