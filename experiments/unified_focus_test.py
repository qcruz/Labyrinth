"""
Unified Focus Test — Consolidated focus replaces write-back.

Tests the consolidated ReadingWrapper where focus is the ONLY mechanism
for the agent to commit information to the WM. After each task answer,
the agent sees its own answer and decides whether to focus (reinforce)
or skip. Write-back emerges from the agent learning to focus on correct
answers.

Conditions:
  A) Baseline (no focus, no write-back)
  B) Focus + answer reflection (unified mechanism)
  C) Focus + reading + answer reflection (full capability)
  D) Old write-back for comparison (WriteBackWrapper, blind)

Usage:
    python3 -m experiments.unified_focus_test
    python3 -m experiments.unified_focus_test --topic solar_system --budget 1000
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
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.reading_wrapper import ReadingWrapper
from src.environments.self_teaching import WriteBackWrapper


def fetch_cluster(topic: str) -> dict[str, str]:
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        print(f"    Fetching {title}...", end=" ", flush=True)
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            print(f"{len(text)} chars")
        else:
            print("SKIPPED")
    return articles


def train_and_evaluate(wm, env, num_actions, train_episodes=200,
                       eval_episodes=5, checkpoint_every=100):
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    total_updates = train_episodes // batch_size
    cp_updates = checkpoint_every // batch_size
    checkpoints = []
    episodes_done = 0

    for upd in range(total_updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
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

        # Checkpoint
        if episodes_done % checkpoint_every == 0:
            acc = _evaluate(wm, env, an, eval_episodes)
            stats = env.get_stats() if hasattr(env, 'get_stats') else {}
            checkpoints.append({
                "episodes": episodes_done,
                "accuracy": acc,
                **stats,
            })

    # Final eval
    final_acc = _evaluate(wm, env, an, eval_episodes)
    final_stats = env.get_stats() if hasattr(env, 'get_stats') else {}
    return final_acc, final_stats, checkpoints


def _evaluate(wm, env, an, episodes):
    correct = total = 0
    for _ in range(episodes):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            _, _, done, info = env.step(action)
            if info.get("phase") == "task" or "correct" in info:
                total += 1
                if info.get("correct"):
                    correct += 1
    return correct / max(total, 1)


def run_test(topic: str, blank_fraction: float, budget: int,
             checkpoint_every: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f"  UNIFIED FOCUS TEST — {topic}")
    print(f"  Budget: {budget} eps, Checkpoints every {checkpoint_every} eps")
    print(f"{'=' * 70}")

    articles = fetch_cluster(topic)
    if len(articles) < 3:
        print(f"  Not enough articles ({len(articles)})")
        return

    titles = list(articles.keys())
    test_title = titles[-1]
    data = prepare_extrapolation_data(
        articles, test_title, blank_fraction=blank_fraction)

    if len(data["test_problems"]) < 5:
        print(f"  Too few problems ({len(data['test_problems'])})")
        return

    print(f"  Test: {test_title}, {len(data['test_problems'])} problems")
    print(f"  Teaching sequences: {len(data['teaching_sequences'])}")

    results = {}

    # --- A) Baseline (no focus, no write-back) ---
    print(f"\n  [A] Baseline...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    env = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    acc, stats, cps = train_and_evaluate(wm, env, 5, budget, eval_eps, checkpoint_every)
    print(f"      Accuracy: {acc:.1%}")
    results["A"] = {"acc": acc, "stats": stats, "cps": cps, "label": "Baseline"}

    # --- B) Focus + answer reflection only (no reading segments) ---
    print(f"\n  [B] Focus + answer reflection (unified, no reading)...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    base = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env = ReadingWrapper(base, wm, segments=None,
                         reflect_on_answers=True,
                         focus_cost=0.05)
    acc, stats, cps = train_and_evaluate(wm, env, 6, budget, eval_eps, checkpoint_every)
    rfr = stats.get("reflection_focus_rate", 0)
    print(f"      Accuracy: {acc:.1%}")
    print(f"      Reflection focus rate: {rfr:.1%} "
          f"({stats.get('reflection_focused', 0)} focused, "
          f"{stats.get('reflection_skipped', 0)} skipped)")
    results["B"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Focus + reflection"}

    # --- C) Focus + reading + answer reflection (full) ---
    print(f"\n  [C] Focus + reading + answer reflection (full)...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    base = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env = ReadingWrapper(base, wm,
                         segments=data["teaching_sequences"],
                         reading_frequency=0.3,
                         reflect_on_answers=True,
                         focus_cost=0.05)
    acc, stats, cps = train_and_evaluate(wm, env, 6, budget, eval_eps, checkpoint_every)
    fr = stats.get("focus_rate", 0)
    rfr = stats.get("reflection_focus_rate", 0)
    print(f"      Accuracy: {acc:.1%}")
    print(f"      Overall focus rate: {fr:.1%}")
    print(f"      Reflection focus rate: {rfr:.1%}")
    results["C"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Full (read + reflect)"}

    # --- D) Old blind write-back (for comparison) ---
    print(f"\n  [D] Old blind write-back (WriteBackWrapper, 0.1x)...")
    random.seed(seed); torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(data["teaching_sequences"], verbose=False)
    base = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env = WriteBackWrapper(base, wm, write_weight=0.1)
    acc, stats, cps = train_and_evaluate(wm, env, 5, budget, eval_eps, checkpoint_every)
    print(f"      Accuracy: {acc:.1%}")
    results["D"] = {"acc": acc, "stats": stats, "cps": cps,
                    "label": "Blind write-back (old)"}

    # --- Summary ---
    print(f"\n  {'=' * 70}")
    print(f"  RESULTS — {topic} ({budget} eps)")
    print(f"  {'=' * 70}")
    print(f"  {'Condition':<45} {'Accuracy':>10} {'Refl Focus':>12}")
    print(f"  {'─' * 70}")
    for key in ["A", "B", "C", "D"]:
        r = results[key]
        rfr = r["stats"].get("reflection_focus_rate", 0)
        rfr_str = f"{rfr:.0%}" if r["stats"].get("reflection_focused", 0) + r["stats"].get("reflection_skipped", 0) > 0 else "n/a"
        delta = r["acc"] - results["A"]["acc"]
        print(f"  [{key}] {r['label']:<42} {r['acc']:>9.1%} {rfr_str:>12}  ({delta:+.1%})")

    # Checkpoint progression for B (unified focus)
    if results["B"]["cps"]:
        print(f"\n  Focus + Reflection progression:")
        print(f"  {'Episodes':>10} {'Accuracy':>10} {'Refl Focus':>12}")
        for cp in results["B"]["cps"]:
            rfr = cp.get("reflection_focus_rate", 0)
            print(f"  {cp['episodes']:>10} {cp['accuracy']:>9.1%} {rfr:>11.0%}")

    print(f"  {'=' * 70}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Focus Test")
    parser.add_argument("--topic", type=str, default="solar_system")
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--checkpoint", type=int, default=200)
    parser.add_argument("--eval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.topic, args.blank, args.budget,
             args.checkpoint, args.eval, args.seed)
