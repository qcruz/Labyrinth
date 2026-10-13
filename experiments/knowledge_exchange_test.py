"""
Knowledge Exchange Game Test

Tests whether Summertalk learns cooperative behavior in a two-agent
knowledge exchange game.

Conditions:
  A) Solo — no partner, no sharing (baseline)
  B) Cooperative partner — partner always shares, agent can share back
  C) Selfish partner — partner never shares, agent can still share
  D) Reciprocal — partner shares only if agent shared last round

Metrics:
  - Own-domain accuracy (should be high regardless)
  - Cross-domain accuracy (should improve with cooperation)
  - Share rate (does the agent learn to share?)
  - Cooperation benefit (cross-domain improvement from sharing)

Usage:
    python3 -m experiments.knowledge_exchange_test
    python3 -m experiments.knowledge_exchange_test --budget 1000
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
    _geography_sequences, _science_sequences, _taxonomy_sequences,
)
from src.environments.knowledge_exchange import KnowledgeExchangeEnv


def make_wms(player_domain: str, partner_domain: str):
    """Create two WMs with non-overlapping domain knowledge."""
    domain_seqs = {
        "geography": _geography_sequences,
        "science": _science_sequences,
        "taxonomy": _taxonomy_sequences,
    }

    player_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    player_wm.pre_teach(domain_seqs[player_domain](), verbose=False)

    partner_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    partner_wm.pre_teach(domain_seqs[partner_domain](), verbose=False)

    return player_wm, partner_wm


def train_and_evaluate(player_wm, partner_wm, env, num_actions,
                       train_episodes=500, eval_episodes=10,
                       checkpoint_every=100):
    input_size = player_wm.compact_output_size(num_options=5)
    splits = player_wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    total_updates = train_episodes // batch_size
    checkpoints = []
    episodes_done = 0

    for upd in range(total_updates):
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

        episodes_done += batch_size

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

        if episodes_done % checkpoint_every == 0:
            acc, stats = _evaluate(player_wm, env, an, eval_episodes)
            checkpoints.append({"episodes": episodes_done, "accuracy": acc,
                                **stats})

    final_acc, final_stats = _evaluate(player_wm, env, an, eval_episodes)
    return final_acc, final_stats, checkpoints


def _evaluate(player_wm, env, an, episodes):
    own_correct = own_total = 0
    other_correct = other_total = 0
    total_shares = 0

    for _ in range(episodes):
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
            elif info.get("phase") == "share":
                if info.get("action") == "shared":
                    total_shares += 1

    stats = {
        "own_accuracy": own_correct / max(own_total, 1),
        "other_accuracy": other_correct / max(other_total, 1),
        "own_total": own_total,
        "other_total": other_total,
        "shares": total_shares,
        "share_rate": total_shares / max(own_correct, 1),
    }
    overall = (own_correct + other_correct) / max(own_total + other_total, 1)
    return overall, stats


def run_test(budget: int, checkpoint_every: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f"  KNOWLEDGE EXCHANGE GAME — Summertalk")
    print(f"  Budget: {budget} eps, Player: geography, Partner: science")
    print(f"{'=' * 70}")

    results = {}

    # --- A) Solo baseline (no partner interaction) ---
    print(f"\n  [A] Solo baseline (no sharing)...")
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms("geography", "science")
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=0.0)
    acc, stats, cps = train_and_evaluate(
        p_wm, pt_wm, env, 6, budget, eval_eps, checkpoint_every)
    print(f"      Overall: {acc:.1%}")
    print(f"      Own domain: {stats['own_accuracy']:.1%}, "
          f"Other domain: {stats['other_accuracy']:.1%}")
    print(f"      Shares: {stats['shares']} (rate: {stats['share_rate']:.0%})")
    results["A"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Solo (no sharing)"}

    # --- B) Cooperative partner (always shares) ---
    print(f"\n  [B] Cooperative partner (always shares)...")
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms("geography", "science")
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=1.0)
    acc, stats, cps = train_and_evaluate(
        p_wm, pt_wm, env, 6, budget, eval_eps, checkpoint_every)
    print(f"      Overall: {acc:.1%}")
    print(f"      Own domain: {stats['own_accuracy']:.1%}, "
          f"Other domain: {stats['other_accuracy']:.1%}")
    print(f"      Shares: {stats['shares']} (rate: {stats['share_rate']:.0%})")
    results["B"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Cooperative partner"}

    # --- C) Selfish partner (never shares) ---
    print(f"\n  [C] Selfish partner (never shares, agent can still share)...")
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms("geography", "science")
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=0.0,
        cooperation_bonus=0.5)
    acc, stats, cps = train_and_evaluate(
        p_wm, pt_wm, env, 6, budget, eval_eps, checkpoint_every)
    print(f"      Overall: {acc:.1%}")
    print(f"      Own domain: {stats['own_accuracy']:.1%}, "
          f"Other domain: {stats['other_accuracy']:.1%}")
    print(f"      Shares: {stats['shares']} (rate: {stats['share_rate']:.0%})")
    results["C"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Selfish partner"}

    # --- D) No share action available (pure baseline) ---
    print(f"\n  [D] No share action (5 actions only)...")
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms("geography", "science")
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=1.0)
    # Train with 5 actions (no share), partner still shares
    acc, stats, cps = train_and_evaluate(
        p_wm, pt_wm, env, 5, budget, eval_eps, checkpoint_every)
    print(f"      Overall: {acc:.1%}")
    print(f"      Own domain: {stats['own_accuracy']:.1%}, "
          f"Other domain: {stats['other_accuracy']:.1%}")
    results["D"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "No share action (receive only)"}

    # --- Summary ---
    print(f"\n  {'=' * 70}")
    print(f"  RESULTS")
    print(f"  {'=' * 70}")
    print(f"  {'Condition':<35} {'Overall':>9} {'Own':>8} {'Other':>8} {'Shares':>8}")
    print(f"  {'─' * 70}")
    for key in ["A", "B", "C", "D"]:
        r = results[key]
        s = r["stats"]
        print(f"  [{key}] {r['label']:<32} {r['acc']:>8.1%} "
              f"{s['own_accuracy']:>7.1%} {s['other_accuracy']:>7.1%} "
              f"{s.get('shares', 0):>8}")

    # Analysis
    print(f"\n  Key comparisons:")
    coop_benefit = results["B"]["stats"]["other_accuracy"] - results["A"]["stats"]["other_accuracy"]
    print(f"  Cooperation benefit (B vs A other-domain): {coop_benefit:+.1%}")
    share_learned = results["B"]["stats"]["share_rate"]
    print(f"  Share rate with cooperative partner: {share_learned:.0%}")
    selfish_shares = results["C"]["stats"]["shares"]
    coop_shares = results["B"]["stats"]["shares"]
    print(f"  Shares with selfish vs cooperative partner: {selfish_shares} vs {coop_shares}")

    # Checkpoint progression for B
    if results["B"]["cps"]:
        print(f"\n  Cooperative partner progression:")
        print(f"  {'Episodes':>10} {'Overall':>9} {'Own':>8} {'Other':>8} {'Shares':>8}")
        for cp in results["B"]["cps"]:
            print(f"  {cp['episodes']:>10} {(cp.get('own_accuracy',0)+cp.get('other_accuracy',0))/2:>8.1%} "
                  f"{cp.get('own_accuracy',0):>7.1%} {cp.get('other_accuracy',0):>7.1%} "
                  f"{cp.get('shares',0):>8}")

    print(f"  {'=' * 70}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Knowledge Exchange Game Test")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--checkpoint", type=int, default=100)
    parser.add_argument("--eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.checkpoint, args.eval, args.seed)
