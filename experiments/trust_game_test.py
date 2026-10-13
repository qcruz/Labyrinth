"""
Trust Game Test

Tests whether Summertalk learns to adapt its sharing behavior to different
partner strategies in an iterated trust game.

Conditions:
  A) always_cooperate — partner always shares (should learn to share back)
  B) always_defect — partner never shares (should learn to stop sharing)
  C) tit_for_tat — partner mirrors player's last action (should learn reciprocity)
  D) grudge — partner cooperates until player defects once (should learn to always share)
  E) random — partner is unpredictable (baseline for comparison)

Key questions:
  1. Does the agent learn different share rates for different strategies?
  2. Does reciprocity emerge with tit-for-tat partner?
  3. Does the agent exploit cooperative partners or cooperate back?
  4. Does the agent learn to stop sharing with defectors?
  5. Does cooperation history in context help the AN discriminate?

Usage:
    python3 -m experiments.trust_game_test
    python3 -m experiments.trust_game_test --budget 1000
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
    total_player_shares = 0
    total_partner_shares = 0
    share_opportunities = 0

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
                    if "partner_shared" in info:
                        if info["partner_shared"]:
                            total_partner_shares += 1
            elif info.get("phase") == "share":
                share_opportunities += 1
                if info.get("action") == "shared":
                    total_player_shares += 1

    return {
        "own_accuracy": own_correct / max(own_total, 1),
        "other_accuracy": other_correct / max(other_total, 1),
        "overall": (own_correct + other_correct) / max(own_total + other_total, 1),
        "player_shares": total_player_shares,
        "partner_shares": total_partner_shares,
        "share_opportunities": share_opportunities,
        "player_share_rate": total_player_shares / max(share_opportunities, 1),
    }


def run_test(budget: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f"  TRUST GAME — Summertalk")
    print(f"  Budget: {budget} eps, Player: geography, Partner: science")
    print(f"{'=' * 70}")

    strategies = [
        ("always_cooperate", "Always cooperates"),
        ("always_defect", "Always defects"),
        ("tit_for_tat", "Tit-for-tat"),
        ("generous_tit_for_tat", "Generous TfT (30% forgive)"),
        ("proportional", "Proportional response"),
        ("pavlov", "Pavlov (win-stay/lose-shift)"),
        ("grudge", "Grudge (defect once = done)"),
        ("random", "Random (50/50)"),
    ]
    results = {}

    for strategy, label in strategies:
        print(f"\n  [{strategy}] {label}...", end=" ", flush=True)
        random.seed(seed); torch.manual_seed(seed)
        p_wm, pt_wm = make_wms()
        env = TrustGameEnv(
            p_wm, pt_wm, "geography", "science",
            max_rounds=30,
            partner_strategy=strategy)
        stats = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
        print(f"Own: {stats['own_accuracy']:.1%}, "
              f"Other: {stats['other_accuracy']:.1%}, "
              f"Player shares: {stats['player_shares']}/{stats['share_opportunities']}, "
              f"Partner shares: {stats['partner_shares']}")
        results[strategy] = stats

    # Mixed population tournament
    print(f"\n  [mixed] Mixed population (random strategy each episode)...",
          end=" ", flush=True)
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms()
    env = TrustGameEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30,
        partner_strategy="mixed")
    mixed = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
    print(f"Own: {mixed['own_accuracy']:.1%}, "
          f"Other: {mixed['other_accuracy']:.1%}, "
          f"Player shares: {mixed['player_shares']}/{mixed['share_opportunities']}")
    results["mixed"] = mixed

    # No-partner baseline
    print(f"\n  [no_partner] Baseline (no sharing)...", end=" ", flush=True)
    random.seed(seed); torch.manual_seed(seed)
    p_wm, pt_wm = make_wms()
    from src.environments.knowledge_exchange import KnowledgeExchangeEnv
    env = KnowledgeExchangeEnv(
        p_wm, pt_wm, "geography", "science",
        max_rounds=30, partner_cooperates=0.0)
    baseline = train_and_evaluate(p_wm, env, 6, budget, eval_eps)
    print(f"Own: {baseline['own_accuracy']:.1%}, "
          f"Other: {baseline['other_accuracy']:.1%}")

    # Summary
    print(f"\n  {'=' * 75}")
    print(f"  TRUST GAME RESULTS")
    print(f"  {'=' * 75}")
    print(f"  {'Strategy':<25} {'Overall':>9} {'Own':>8} {'Other':>8} "
          f"{'P.Shares':>9} {'Pt.Shares':>10} {'P.Rate':>8}")
    print(f"  {'─' * 75}")
    print(f"  {'no partner':<25} {baseline['overall']:>8.1%} "
          f"{baseline['own_accuracy']:>7.1%} {baseline['other_accuracy']:>7.1%} "
          f"{'n/a':>9} {'n/a':>10} {'n/a':>8}")

    all_strategies = strategies + [("mixed", "Mixed population")]
    for strategy, label in all_strategies:
        s = results[strategy]
        print(f"  {strategy:<25} {s['overall']:>8.1%} "
              f"{s['own_accuracy']:>7.1%} {s['other_accuracy']:>7.1%} "
              f"{s['player_shares']:>9} {s['partner_shares']:>10} "
              f"{s['player_share_rate']:>7.0%}")

    # Analysis
    print(f"\n  Analysis:")

    # Cooperation benefit
    coop = results["always_cooperate"]["other_accuracy"]
    base = baseline["other_accuracy"]
    print(f"  Cooperation benefit: {coop - base:+.1%} "
          f"(baseline {base:.1%} → cooperative {coop:.1%})")

    # Adaptive sharing comparison
    print(f"\n  Share rates by partner type:")
    for strategy, label in all_strategies:
        rate = results[strategy]["player_share_rate"]
        print(f"    {strategy:<25} {rate:.0%}")

    # Cooperation vs defection discrimination
    coop_shares = results["always_cooperate"]["player_share_rate"]
    defect_shares = results["always_defect"]["player_share_rate"]
    if coop_shares > defect_shares + 0.1:
        print(f"\n  -> Agent discriminates: +{coop_shares - defect_shares:.0%} "
              f"more sharing with cooperators")
    elif defect_shares > coop_shares + 0.1:
        print(f"\n  -> Unexpected: shares MORE with defectors")
    else:
        print(f"\n  -> Agent does NOT discriminate by partner strategy")

    # Forgiving strategies comparison
    tft_other = results["tit_for_tat"]["other_accuracy"]
    gtft_other = results["generous_tit_for_tat"]["other_accuracy"]
    prop_other = results["proportional"]["other_accuracy"]
    print(f"\n  Forgiving strategies (cross-domain accuracy):")
    print(f"    tit_for_tat:           {tft_other:.1%}")
    print(f"    generous_tit_for_tat:  {gtft_other:.1%}")
    print(f"    proportional:          {prop_other:.1%}")

    # Mixed population — the key test
    mixed_rate = results["mixed"]["player_share_rate"]
    mixed_other = results["mixed"]["other_accuracy"]
    print(f"\n  Mixed population (the key test):")
    print(f"    Share rate: {mixed_rate:.0%}")
    print(f"    Cross-domain accuracy: {mixed_other:.1%}")
    print(f"    -> {'Cooperative' if mixed_rate > 0.3 else 'Selfish'} "
          f"strategy in mixed population")

    # Grudge exploit check
    grudge_shares = results["grudge"]["player_share_rate"]
    grudge_other = results["grudge"]["other_accuracy"]
    print(f"\n  Grudge exploit check:")
    print(f"    Share rate: {grudge_shares:.0%}, "
          f"Cross-domain: {grudge_other:.1%}")
    if grudge_shares < 0.1 and grudge_other > base + 0.2:
        print(f"    -> EXPLOITING: free-riding on grudge's initial goodwill")
    elif grudge_shares > 0.5:
        print(f"    -> COOPERATING: maintains relationship with grudge partner")
    else:
        print(f"    -> MIXED: partial cooperation with grudge partner")

    print(f"  {'=' * 75}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trust Game Test")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.budget, args.eval, args.seed)
