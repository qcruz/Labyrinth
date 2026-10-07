"""
Cross-Domain Experiment

Tests whether pre-teaching the WM on multiple domains helps, hurts, or
has no effect on single-domain task performance.

Conditions:
  A) Math-only WM → Math task (baseline)
  B) Text-only WM → Text task (baseline)
  C) Math+Text WM → Math task (cross-domain effect on math)
  D) Math+Text WM → Text task (cross-domain effect on text)

If C > A or D > B, cross-domain pre-teaching provides transfer benefit.
If C < A or D < B, domains interfere with each other.

Usage:
    python3 -m experiments.cross_domain
    python3 -m experiments.cross_domain --train 500 --eval 15
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork
from src.environments.token_math import TokenMathEnv
from src.environments.text_prediction import TextPredictionEnv
from src.data_generators import starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv


def train_and_evaluate(wm, env, train_episodes=200, eval_episodes=10,
                       interleaved_data=None, interleaved_rounds=3):
    """Train AN on env using WM, return accuracy. Optionally do interleaved training."""
    use_compact = True
    input_size = wm.compact_output_size(num_options=5)
    component_splits = wm.compact_component_splits()
    an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(), hidden_size=128,
                       component_splits=component_splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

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
                context = tokens[:-1]  # exclude trailing marker ("?" or "→")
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
        if interleaved_data and (update_i + 1) % (updates // max(interleaved_rounds, 1)) == 0:
            chunk_size = len(interleaved_data) // interleaved_rounds
            start = ((update_i + 1) // (updates // interleaved_rounds) - 1) * chunk_size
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
            context = tokens[:-1]
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total_problems += 1
            if info.get("correct"):
                total_correct += 1

    return total_correct / max(total_problems, 1)


def run_experiment(args):
    print("=" * 70)
    print("  CROSS-DOMAIN EXPERIMENT")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load teaching sets
    math_data = starter_library("standard", domain="math")
    text_data = text_starter_library("standard")
    facts_data = facts_starter_library("standard")
    combined_data = list(math_data) + list(text_data) + list(facts_data)
    random.shuffle(combined_data)

    print(f"\n  Teaching sets: math={len(math_data)}, text={len(text_data)}, "
          f"facts={len(facts_data)}, combined={len(combined_data)}")

    # Expansion data for interleaved training
    math_expand = starter_library("comprehensive", domain="math")
    text_expand = text_starter_library("comprehensive")
    facts_expand = facts_starter_library("comprehensive")

    results = {}

    # ── Condition A: Math-only WM → Math task ──
    print("\n  [A] Math-only WM → Math task...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(math_data, verbose=False)
    diag_a = wm_a.get_diagnostics()
    print(f"      Graph: {diag_a['total_nodes']} nodes, {diag_a['total_edges']} edges")
    env_math = TokenMathEnv(difficulty=1)
    results["A"] = train_and_evaluate(wm_a, env_math, args.train, args.eval,
                                       interleaved_data=math_expand)
    print(f"      Accuracy: {results['A']:.1%}")

    # ── Condition B: Text-only WM → Text task ──
    print("\n  [B] Text-only WM → Text task...")
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_b.pre_teach(text_data, verbose=False)
    diag_b = wm_b.get_diagnostics()
    print(f"      Graph: {diag_b['total_nodes']} nodes, {diag_b['total_edges']} edges")
    env_text = TextPredictionEnv(difficulty=1)
    results["B"] = train_and_evaluate(wm_b, env_text, args.train, args.eval,
                                       interleaved_data=text_expand)
    print(f"      Accuracy: {results['B']:.1%}")

    # ── Condition C: Math+Text WM → Math task ──
    print("\n  [C] Math+Text WM → Math task...")
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(combined_data, verbose=False)
    diag_c = wm_c.get_diagnostics()
    print(f"      Graph: {diag_c['total_nodes']} nodes, {diag_c['total_edges']} edges")
    results["C"] = train_and_evaluate(wm_c, TokenMathEnv(difficulty=1), args.train, args.eval,
                                       interleaved_data=math_expand + text_expand)
    print(f"      Accuracy: {results['C']:.1%}")

    # ── Condition D: Math+Text WM → Text task ──
    print("\n  [D] Math+Text WM → Text task...")
    wm_d = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_d.pre_teach(combined_data, verbose=False)
    results["D"] = train_and_evaluate(wm_d, TextPredictionEnv(difficulty=1), args.train, args.eval,
                                       interleaved_data=math_expand + text_expand)
    print(f"      Accuracy: {results['D']:.1%}")

    # ── Condition E: Facts-only WM → Facts task ──
    print("\n  [E] Facts-only WM → Facts task...")
    wm_e = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_e.pre_teach(facts_data, verbose=False)
    diag_e = wm_e.get_diagnostics()
    print(f"      Graph: {diag_e['total_nodes']} nodes, {diag_e['total_edges']} edges")
    results["E"] = train_and_evaluate(wm_e, FactsQAEnv(difficulty=1), args.train, args.eval,
                                       interleaved_data=facts_expand)
    print(f"      Accuracy: {results['E']:.1%}")

    # ── Condition F: All-domain WM → Facts task ──
    print("\n  [F] All-domain WM → Facts task...")
    wm_f = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_f.pre_teach(combined_data, verbose=False)
    results["F"] = train_and_evaluate(wm_f, FactsQAEnv(difficulty=1), args.train, args.eval,
                                       interleaved_data=math_expand + text_expand + facts_expand)
    print(f"      Accuracy: {results['F']:.1%}")

    # ── Results ──
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  {'Condition':<45} {'Accuracy':>10}")
    print(f"  {'─' * 57}")
    print(f"  {'[A] Math WM → Math task (baseline)':<45} {results['A']:>9.1%}")
    print(f"  {'[B] Text WM → Text task (baseline)':<45} {results['B']:>9.1%}")
    print(f"  {'[C] Math+Text+Facts WM → Math task':<45} {results['C']:>9.1%}")
    print(f"  {'[D] Math+Text+Facts WM → Text task':<45} {results['D']:>9.1%}")
    print(f"  {'[E] Facts WM → Facts task (baseline)':<45} {results['E']:>9.1%}")
    print(f"  {'[F] All-domain WM → Facts task':<45} {results['F']:>9.1%}")
    print(f"  {'─' * 57}")

    math_delta = results["C"] - results["A"]
    text_delta = results["D"] - results["B"]
    facts_delta = results["F"] - results["E"]
    print(f"  Cross-domain effect on math:  {math_delta:+.1%}")
    print(f"  Cross-domain effect on text:  {text_delta:+.1%}")
    print(f"  Cross-domain effect on facts: {facts_delta:+.1%}")

    deltas = [math_delta, text_delta, facts_delta]
    if any(d > 0.02 for d in deltas):
        print("\n  POSITIVE TRANSFER detected in at least one domain")
    if any(d < -0.05 for d in deltas):
        print("  NEGATIVE INTERFERENCE detected in at least one domain")
    if all(-0.05 <= d <= 0.02 for d in deltas):
        print("\n  NEUTRAL — domains coexist without significant interaction")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Domain Experiment")
    parser.add_argument("--train", type=int, default=300, help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=10, help="Eval episodes per condition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    run_experiment(args)
