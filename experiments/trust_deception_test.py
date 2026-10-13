"""
Trust Game with Deception

Combines the trust game's reputation system with adversarial deception.
Partners may share wrong information while appearing cooperative.
Tests whether agents learn to be cautious with unreliable partners
while still cooperating when beneficial.

Conditions:
  A) Mixed population, no deception (baseline)
  B) Mixed population, 25% deception
  C) Mixed population, 50% deception
  D) Mixed population, 75% deception

Key questions:
  1. Does reputation + deception create different optimal strategies?
  2. Does the agent reduce sharing when deception is high?
  3. Does cross-domain accuracy degrade gracefully with deception?
  4. Is cooperation still optimal when some partners lie?

Usage:
    python3 -m experiments.trust_deception_test
    python3 -m experiments.trust_deception_test --budget 1000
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


def train_and_evaluate(player_wm, env, num_actions,
                       train_episodes=1000, eval_episodes=20):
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
    player_shares = share_opps = partner_shares = 0
    deceptions = 0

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
        deceptions += env.deceptions_received

    return {
        "own_accuracy": own_correct / max(own_total, 1),
        "other_accuracy": other_correct / max(other_total, 1),
        "overall": (own_correct + other_correct) / max(own_total + other_total, 1),
        "player_shares": player_shares,
        "share_rate": player_shares / max(share_opps, 1),
        "partner_shares": partner_shares,
        "deceptions": deceptions,
    }


def run_test(budget: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 75}")
    print(f"  TRUST GAME + DECEPTION — Summertalk")
    print(f"  Budget: {budget} eps, Mixed population with varying deception")
    print(f"{'=' * 75}")

    deception_rates = [0.0, 0.25, 0.50, 0.75]
    results = {}

    for rate in deception_rates:
        label = f"{rate:.0%} deception"
        print(f"\n  [{label}] Mixed population...", end=" ", flush=True)
        random.seed(seed); torch.manual_seed(seed)
        p_wm, pt_wm = make_wms()
        env = TrustGameEnv(
            p_wm, pt_wm, "geography", "science",
            max_rounds=30,
            partner_strategy="mixed",
            deception_rate=rate)
        stats = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
        print(f"Own: {stats['own_accuracy']:.1%}, "
              f"Other: {stats['other_accuracy']:.1%}, "
              f"Share rate: {stats['share_rate']:.0%}, "
              f"Deceptions: {stats['deceptions']}")
        results[rate] = stats

    # Summary
    print(f"\n  {'=' * 75}")
    print(f"  TRUST + DECEPTION RESULTS")
    print(f"  {'=' * 75}")
    print(f"  {'Deception':>12} {'Overall':>9} {'Own':>8} {'Other':>8} "
          f"{'ShareRate':>10} {'Deceptions':>11}")
    print(f"  {'─' * 75}")
    for rate in deception_rates:
        s = results[rate]
        print(f"  {rate:>11.0%} {s['overall']:>8.1%} "
              f"{s['own_accuracy']:>7.1%} {s['other_accuracy']:>7.1%} "
              f"{s['share_rate']:>9.0%} {s['deceptions']:>11}")

    # Analysis
    print(f"\n  Analysis:")

    # Cooperation resilience
    honest = results[0.0]
    for rate in deception_rates[1:]:
        s = results[rate]
        delta = s["other_accuracy"] - honest["other_accuracy"]
        print(f"  {rate:.0%} deception: {delta:+.1%} cross-domain "
              f"({honest['other_accuracy']:.1%} → {s['other_accuracy']:.1%})")

    # Share rate adaptation
    print(f"\n  Share rate adaptation:")
    for rate in deception_rates:
        print(f"    {rate:.0%} deception → {results[rate]['share_rate']:.0%} share rate")

    # Is cooperation still optimal?
    honest_overall = results[0.0]["overall"]
    for rate in deception_rates[1:]:
        if results[rate]["overall"] >= honest_overall - 0.05:
            print(f"  Cooperation still beneficial at {rate:.0%} deception")
        else:
            print(f"  Cooperation degrades at {rate:.0%} deception "
                  f"({honest_overall:.1%} → {results[rate]['overall']:.1%})")

    print(f"  {'=' * 75}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trust Game with Deception")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--eval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.eval, args.seed)
