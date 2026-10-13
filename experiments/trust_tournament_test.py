"""
Trust Game Tournament

Train agents against different partner strategies, then cross-evaluate
each trained agent against ALL strategies. Tests which training regime
produces the most robust cooperative agent.

Training conditions:
  - trained_coop: trained against always_cooperate
  - trained_defect: trained against always_defect
  - trained_tft: trained against tit_for_tat
  - trained_mixed: trained against mixed population
  - trained_mixed_deceptive: trained against mixed population with deception

Then each agent is evaluated against every strategy + mixed population.
The best agent maximizes cross-domain accuracy across all opponents.

Usage:
    python3 -m experiments.trust_tournament_test
    python3 -m experiments.trust_tournament_test --budget 1000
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
from src.environments.trust_game import TrustGameEnv


def make_wms():
    player_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    player_wm.pre_teach(_geography_sequences(), verbose=False)
    partner_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    partner_wm.pre_teach(_science_sequences(), verbose=False)
    return player_wm, partner_wm


def train_agent(player_wm, env, num_actions, train_episodes):
    """Train an agent and return the trained AN."""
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

    return an


def evaluate_agent(an, player_wm, env, eval_episodes):
    """Evaluate a trained AN against a specific environment config."""
    own_correct = own_total = 0
    other_correct = other_total = 0
    player_shares = share_opps = 0
    partner_shares = 0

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
                    if info.get("partner_shared"):
                        partner_shares += 1
            elif info.get("phase") == "share":
                share_opps += 1
                if info.get("action") == "shared":
                    player_shares += 1

    return {
        "own_acc": own_correct / max(own_total, 1),
        "other_acc": other_correct / max(other_total, 1),
        "overall": (own_correct + other_correct) / max(own_total + other_total, 1),
        "share_rate": player_shares / max(share_opps, 1),
        "partner_shares": partner_shares,
    }


def run_test(budget: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 75}")
    print(f"  TRUST GAME TOURNAMENT — Summertalk")
    print(f"  Budget: {budget} eps each, Eval: {eval_eps} eps each matchup")
    print(f"{'=' * 75}")

    # Training conditions
    train_configs = [
        ("trained_coop", "always_cooperate"),
        ("trained_defect", "always_defect"),
        ("trained_tft", "tit_for_tat"),
        ("trained_mixed", "mixed"),
    ]

    # Evaluation opponents
    eval_strategies = [
        "always_cooperate", "always_defect",
        "tit_for_tat", "generous_tit_for_tat",
        "proportional", "pavlov", "grudge", "random", "mixed",
    ]

    # Train all agents
    agents = {}
    for name, strategy in train_configs:
        print(f"\n  Training [{name}] against {strategy}...", end=" ", flush=True)
        random.seed(seed); torch.manual_seed(seed)
        p_wm, pt_wm = make_wms()
        env = TrustGameEnv(
            p_wm, pt_wm, "geography", "science",
            max_rounds=30, partner_strategy=strategy)
        an = train_agent(p_wm, env, 6, budget)
        agents[name] = an
        print("done")

    # Cross-evaluate all agents against all strategies
    print(f"\n  Cross-evaluating {len(agents)} agents × {len(eval_strategies)} opponents...")

    # results[agent_name][eval_strategy] = stats
    results = {}
    for agent_name, _ in train_configs:
        results[agent_name] = {}
        for eval_strat in eval_strategies:
            random.seed(seed + hash(eval_strat) % 10000)
            torch.manual_seed(seed)
            p_wm, pt_wm = make_wms()
            env = TrustGameEnv(
                p_wm, pt_wm, "geography", "science",
                max_rounds=30, partner_strategy=eval_strat)
            stats = evaluate_agent(agents[agent_name], p_wm, env, eval_eps)
            results[agent_name][eval_strat] = stats

    # Results table: overall accuracy
    print(f"\n  {'=' * 75}")
    print(f"  TOURNAMENT: Overall Accuracy")
    print(f"  {'=' * 75}")
    header = f"  {'Opponent':<20}"
    for name, _ in train_configs:
        header += f" {name:>14}"
    print(header)
    print(f"  {'─' * 75}")

    for strat in eval_strategies:
        row = f"  {strat:<20}"
        for name, _ in train_configs:
            row += f" {results[name][strat]['overall']:>13.1%}"
        print(row)

    # Average across all opponents
    print(f"  {'─' * 75}")
    row = f"  {'AVERAGE':<20}"
    agent_averages = {}
    for name, _ in train_configs:
        avg = sum(results[name][s]["overall"] for s in eval_strategies) / len(eval_strategies)
        agent_averages[name] = avg
        row += f" {avg:>13.1%}"
    print(row)

    # Results table: share rates
    print(f"\n  {'=' * 75}")
    print(f"  TOURNAMENT: Share Rates")
    print(f"  {'=' * 75}")
    header = f"  {'Opponent':<20}"
    for name, _ in train_configs:
        header += f" {name:>14}"
    print(header)
    print(f"  {'─' * 75}")

    for strat in eval_strategies:
        row = f"  {strat:<20}"
        for name, _ in train_configs:
            row += f" {results[name][strat]['share_rate']:>13.0%}"
        print(row)

    # Cross-domain accuracy (the key metric)
    print(f"\n  {'=' * 75}")
    print(f"  TOURNAMENT: Cross-Domain Accuracy (knowledge from cooperation)")
    print(f"  {'=' * 75}")
    header = f"  {'Opponent':<20}"
    for name, _ in train_configs:
        header += f" {name:>14}"
    print(header)
    print(f"  {'─' * 75}")

    for strat in eval_strategies:
        row = f"  {strat:<20}"
        for name, _ in train_configs:
            row += f" {results[name][strat]['other_acc']:>13.1%}"
        print(row)

    print(f"  {'─' * 75}")
    row = f"  {'AVERAGE':<20}"
    agent_cross_avgs = {}
    for name, _ in train_configs:
        avg = sum(results[name][s]["other_acc"] for s in eval_strategies) / len(eval_strategies)
        agent_cross_avgs[name] = avg
        row += f" {avg:>13.1%}"
    print(row)

    # Winner
    print(f"\n  Analysis:")
    best = max(agent_averages, key=agent_averages.get)
    print(f"  Best overall agent: {best} ({agent_averages[best]:.1%} average)")
    best_cross = max(agent_cross_avgs, key=agent_cross_avgs.get)
    print(f"  Best cross-domain: {best_cross} ({agent_cross_avgs[best_cross]:.1%} average)")

    # Cooperation emergence
    mixed_results = {name: results[name]["mixed"] for name, _ in train_configs}
    print(f"\n  Mixed population performance (generalization test):")
    for name, _ in train_configs:
        m = mixed_results[name]
        print(f"    {name:<20} overall: {m['overall']:.1%}, "
              f"cross: {m['other_acc']:.1%}, share: {m['share_rate']:.0%}")

    # Robustness: worst-case opponent
    print(f"\n  Worst-case opponent for each agent:")
    for name, _ in train_configs:
        worst_strat = min(eval_strategies,
                         key=lambda s: results[name][s]["overall"])
        worst = results[name][worst_strat]
        print(f"    {name:<20} worst vs {worst_strat}: {worst['overall']:.1%}")

    print(f"  {'=' * 75}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trust Game Tournament")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--eval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.eval, args.seed)
