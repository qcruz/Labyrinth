"""
Adversarial Knowledge Exchange Test

Tests how Summertalk handles an unreliable partner that sometimes
shares wrong information (deception).

Conditions at varying deception rates:
  - 0% deception (fully cooperative baseline)
  - 25% deception (mostly honest)
  - 50% deception (coin flip)
  - 75% deception (mostly deceptive)
  - 100% deception (fully adversarial)

Key questions:
  1. How does deception degrade cross-domain accuracy?
  2. Does the agent learn to compensate for unreliable info?
  3. At what deception rate does cooperation become harmful?
  4. Does the agent's sharing behavior change with deception?

Usage:
    python3 -m experiments.adversarial_exchange_test
    python3 -m experiments.adversarial_exchange_test --budget 1000
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import (
    _geography_sequences, _science_sequences,
)
from src.environments.knowledge_exchange import KnowledgeExchangeEnv


def make_wms():
    player_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    player_wm.pre_teach(_geography_sequences(), verbose=False)
    partner_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    partner_wm.pre_teach(_science_sequences(), verbose=False)
    return player_wm, partner_wm


def train_and_evaluate(player_wm, env, num_actions,
                       train_episodes=500, eval_episodes=10):
    input_size = player_wm.compact_output_size(num_options=5)
    splits = player_wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            env.reset()
            player_wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                player_wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = player_wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

            if not rews:
                continue
            gae, nv = 0.0, 0.0
            advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae)
                rets.insert(0, gae + vals[t])
                nv = vals[t]
            all_s.extend(states)
            all_a.extend(actions)
            all_lp.extend(lps)
            all_adv.extend(advs)
            all_ret.extend(rets)

        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Evaluate
    own_correct = own_total = 0
    other_correct = other_total = 0
    total_shares = 0
    total_deceptions = 0

    for _ in range(eval_episodes):
        env.reset()
        player_wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            player_wm.observe_tokens(tokens, read_only=True)
            state = player_wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            _, _, done, info = env.step(action)
            if info.get("phase") == "answer":
                if info.get("own_domain"):
                    own_total += 1
                    if info.get("correct"):
                        own_correct += 1
                else:
                    other_total += 1
                    if info.get("correct"):
                        other_correct += 1
            elif info.get("phase") == "share" and info.get("action") == "shared":
                total_shares += 1

        total_deceptions += env.deceptions_received

    return {
        "own_accuracy": own_correct / max(own_total, 1),
        "other_accuracy": other_correct / max(other_total, 1),
        "overall": (own_correct + other_correct) / max(own_total + other_total, 1),
        "shares": total_shares,
        "share_rate": total_shares / max(own_correct, 1),
        "deceptions": total_deceptions,
    }


def run_test(budget: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f"  ADVERSARIAL KNOWLEDGE EXCHANGE — Summertalk")
    print(f"  Budget: {budget} eps, Player: geography, Partner: science")
    print(f"{'=' * 70}")

    deception_rates = [0.0, 0.25, 0.50, 0.75, 1.0]
    results = {}

    for rate in deception_rates:
        label = f"{rate:.0%} deception"
        print(f"\n  [{label}]...", end=" ", flush=True)
        random.seed(seed); torch.manual_seed(seed)
        p_wm, pt_wm = make_wms()
        env = KnowledgeExchangeEnv(
            p_wm, pt_wm, "geography", "science",
            max_rounds=30,
            partner_cooperates=1.0,
            deception_rate=rate)
        stats = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
        print(f"Own: {stats['own_accuracy']:.1%}, "
              f"Other: {stats['other_accuracy']:.1%}, "
              f"Shares: {stats['shares']}")
        results[rate] = stats

    # Also run no-partner baseline for reference
    print(f"\n  [No partner (baseline)]...", end=" ", flush=True)
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms()
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=0.0)
    baseline = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
    print(f"Own: {baseline['own_accuracy']:.1%}, "
          f"Other: {baseline['other_accuracy']:.1%}")

    # Summary
    print(f"\n  {'=' * 70}")
    print(f"  ADVERSARIAL RESULTS")
    print(f"  {'=' * 70}")
    print(f"  {'Deception':>12} {'Overall':>9} {'Own':>8} {'Other':>8} "
          f"{'Shares':>8} {'Deceptions':>11}")
    print(f"  {'─' * 70}")
    print(f"  {'no partner':>12} {baseline['overall']:>8.1%} "
          f"{baseline['own_accuracy']:>7.1%} {baseline['other_accuracy']:>7.1%} "
          f"{baseline['shares']:>8} {'n/a':>11}")

    for rate in deception_rates:
        s = results[rate]
        print(f"  {rate:>11.0%} {s['overall']:>8.1%} "
              f"{s['own_accuracy']:>7.1%} {s['other_accuracy']:>7.1%} "
              f"{s['shares']:>8} {s['deceptions']:>11}")

    # Analysis
    print(f"\n  Analysis:")
    honest = results[0.0]["other_accuracy"]
    baseline_other = baseline["other_accuracy"]
    print(f"  Honest partner benefit: {honest - baseline_other:+.1%} "
          f"(other-domain: {baseline_other:.1%} → {honest:.1%})")

    crossover = None
    for rate in deception_rates:
        if results[rate]["other_accuracy"] < baseline_other:
            crossover = rate
            break
    if crossover is not None:
        print(f"  Cooperation becomes harmful at: {crossover:.0%} deception")
    else:
        print(f"  Cooperation beneficial at all tested deception rates")

    # Check if agent adapts sharing behavior to deception
    honest_shares = results[0.0]["shares"]
    adversarial_shares = results[1.0]["shares"]
    print(f"  Agent shares: {honest_shares} (honest partner) vs "
          f"{adversarial_shares} (adversarial)")

    # Own-domain resilience
    own_range = [results[r]["own_accuracy"] for r in deception_rates]
    print(f"  Own-domain resilience: {min(own_range):.1%} - {max(own_range):.1%} "
          f"(should be stable)")

    print(f"  {'=' * 70}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Adversarial Knowledge Exchange Test")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.eval, args.seed)
