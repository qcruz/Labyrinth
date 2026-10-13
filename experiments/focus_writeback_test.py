"""
Focus + Write-Back Combined Test

Tests whether giving Summertalk focus (ReadingWrapper) and write-back
(WriteBackWrapper) capabilities during logical extrapolation leads to
emergent use of both, and whether scores improve.

Conditions:
  C) Related articles pre-taught (baseline)
  D) Pre-taught + focus available (ReadingWrapper)
  E) Pre-taught + write-back at 0.1x weight (WriteBackWrapper)
  F) Pre-taught + focus + write-back (both wrappers)

Key metrics:
  - Accuracy vs baseline
  - Focus rate (how often does the agent choose to focus?)
  - Writes made (how many write-backs occurred?)

Usage:
    python3 -m experiments.focus_writeback_test
    python3 -m experiments.focus_writeback_test --topic biology_basics --train 200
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


def fetch_cluster(topic: str, verbose: bool = True) -> dict[str, str]:
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        if verbose:
            print(f"    Fetching {title}...", end=" ", flush=True)
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            if verbose:
                print(f"{len(text)} chars")
        else:
            if verbose:
                print("SKIPPED")
    return articles


def train_and_evaluate(wm, env, num_actions, train_episodes=200,
                       eval_episodes=5):
    """PPO train and evaluate. Returns (accuracy, stats_dict)."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    # Track stats across training
    total_focus = 0
    total_skip = 0
    total_writes = 0
    total_writes_skipped = 0

    for upd in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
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

                # Set confidence for write-back filtering
                confidence = probs[action.item()].item()
                if hasattr(env, 'set_confidence'):
                    env.set_confidence(confidence)
                elif hasattr(env, 'base_env') and hasattr(env.base_env, 'set_confidence'):
                    env.base_env.set_confidence(confidence)

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

            # Collect wrapper stats
            if hasattr(env, 'get_stats'):
                stats = env.get_stats()
                total_focus += stats.get("focused", 0)
                total_skip += stats.get("skipped", 0)
            if hasattr(env, 'writes_made'):
                total_writes += env.writes_made
                total_writes_skipped += env.writes_skipped
            elif hasattr(env, 'base_env') and hasattr(env.base_env, 'writes_made'):
                total_writes += env.base_env.writes_made
                total_writes_skipped += env.base_env.writes_skipped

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
    correct = total = 0
    eval_focus = eval_skip = eval_writes = 0
    for _ in range(eval_episodes):
        obs = env.reset()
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

            # Set confidence for write-back
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                confidence = probs[action].item()
            if hasattr(env, 'set_confidence'):
                env.set_confidence(confidence)
            elif hasattr(env, 'base_env') and hasattr(env.base_env, 'set_confidence'):
                env.base_env.set_confidence(confidence)

            obs, reward, done, info = env.step(action)
            if info.get("phase") == "task" or "correct" in info:
                total += 1
                if info.get("correct"):
                    correct += 1

        if hasattr(env, 'get_stats'):
            s = env.get_stats()
            eval_focus += s.get("focused", 0)
            eval_skip += s.get("skipped", 0)
        if hasattr(env, 'writes_made'):
            eval_writes += env.writes_made
        elif hasattr(env, 'base_env') and hasattr(env.base_env, 'writes_made'):
            eval_writes += env.base_env.writes_made

    accuracy = correct / max(total, 1)
    stats = {
        "train_focus": total_focus,
        "train_skip": total_skip,
        "train_writes": total_writes,
        "train_writes_skipped": total_writes_skipped,
        "eval_focus": eval_focus,
        "eval_skip": eval_skip,
        "eval_writes": eval_writes,
    }
    return accuracy, stats


def run_test(topic: str, blank_fraction: float, train_eps: int,
             eval_eps: int, seed: int):
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n{'=' * 65}")
    print(f"  FOCUS + WRITE-BACK TEST — {topic}")
    print(f"{'=' * 65}")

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

    print(f"  Test article: {test_title}")
    print(f"  Problems: {len(data['test_problems'])}")
    print(f"  Teaching sequences: {len(data['teaching_sequences'])}")
    print(f"  Training: {train_eps} eps, Eval: {eval_eps} eps")

    results = {}

    # --- Condition C: Baseline (pre-taught, no wrappers) ---
    print(f"\n  [C] Baseline (pre-taught, no wrappers)...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(data["teaching_sequences"], verbose=False)
    diag = wm_c.get_diagnostics()
    print(f"      WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    env_c = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    acc_c, stats_c = train_and_evaluate(wm_c, env_c, 5, train_eps, eval_eps)
    print(f"      Accuracy: {acc_c:.1%}")
    results["C"] = (acc_c, stats_c)

    # --- Condition D: Focus only (ReadingWrapper) ---
    print(f"\n  [D] Focus only (ReadingWrapper, reading_freq=0.3)...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_d = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_d.pre_teach(data["teaching_sequences"], verbose=False)
    base_env_d = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env_d = ReadingWrapper(
        base_env_d, wm_d,
        segments=data["teaching_sequences"],
        reading_frequency=0.3,
        focus_repeats=3,
        focus_cost=0.05)
    acc_d, stats_d = train_and_evaluate(wm_d, env_d, 6, train_eps, eval_eps)
    focus_rate_d = stats_d["train_focus"] / max(
        stats_d["train_focus"] + stats_d["train_skip"], 1)
    print(f"      Accuracy: {acc_d:.1%}")
    print(f"      Focus rate: {focus_rate_d:.1%} "
          f"({stats_d['train_focus']} focus, {stats_d['train_skip']} skip)")
    results["D"] = (acc_d, stats_d)

    # --- Condition E: Write-back only (WriteBackWrapper at 0.1x) ---
    print(f"\n  [E] Write-back only (0.1x weight)...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_e = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_e.pre_teach(data["teaching_sequences"], verbose=False)
    base_env_e = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env_e = WriteBackWrapper(base_env_e, wm_e, write_weight=0.1)
    acc_e, stats_e = train_and_evaluate(wm_e, env_e, 5, train_eps, eval_eps)
    print(f"      Accuracy: {acc_e:.1%}")
    print(f"      Writes: {stats_e['train_writes']} made, "
          f"{stats_e['train_writes_skipped']} skipped")
    results["E"] = (acc_e, stats_e)

    # --- Condition F: Focus + Write-back (both wrappers) ---
    print(f"\n  [F] Focus + Write-back combined...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_f = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_f.pre_teach(data["teaching_sequences"], verbose=False)
    base_env_f = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    # WriteBackWrapper wraps base env (writes back answers at 0.1x)
    wb_env_f = WriteBackWrapper(base_env_f, wm_f, write_weight=0.1)
    # ReadingWrapper wraps that (adds focus action for reading segments)
    env_f = ReadingWrapper(
        wb_env_f, wm_f,
        segments=data["teaching_sequences"],
        reading_frequency=0.3,
        focus_repeats=3,
        focus_cost=0.05)
    acc_f, stats_f = train_and_evaluate(wm_f, env_f, 6, train_eps, eval_eps)
    focus_rate_f = stats_f["train_focus"] / max(
        stats_f["train_focus"] + stats_f["train_skip"], 1)
    print(f"      Accuracy: {acc_f:.1%}")
    print(f"      Focus rate: {focus_rate_f:.1%} "
          f"({stats_f['train_focus']} focus, {stats_f['train_skip']} skip)")
    print(f"      Writes: {stats_f['train_writes']} made, "
          f"{stats_f['train_writes_skipped']} skipped")
    results["F"] = (acc_f, stats_f)

    # --- Summary ---
    print(f"\n  {'=' * 60}")
    print(f"  RESULTS SUMMARY — {topic}")
    print(f"  {'=' * 60}")
    print(f"  {'Condition':<40} {'Accuracy':>10} {'Focus Rate':>12} {'Writes':>8}")
    print(f"  {'─' * 72}")

    for label, desc in [("C", "Baseline (pre-taught)"),
                        ("D", "Focus only"),
                        ("E", "Write-back only (0.1x)"),
                        ("F", "Focus + Write-back")]:
        acc, st = results[label]
        fr = st["train_focus"] / max(st["train_focus"] + st["train_skip"], 1)
        fr_str = f"{fr:.0%}" if st["train_focus"] + st["train_skip"] > 0 else "n/a"
        wr_str = str(st["train_writes"]) if st["train_writes"] > 0 else "n/a"
        print(f"  [{label}] {desc:<37} {acc:>9.1%} {fr_str:>12} {wr_str:>8}")

    print(f"  {'─' * 72}")
    acc_c = results["C"][0]
    for label, desc in [("D", "Focus"), ("E", "Write-back"),
                        ("F", "Combined")]:
        delta = results[label][0] - acc_c
        print(f"  {desc} vs baseline: {delta:+.1%}")

    print(f"  {'=' * 60}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Focus + Write-Back Combined Test")
    parser.add_argument("--topic", type=str, default="solar_system")
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_test(args.topic, args.blank, args.train, args.eval, args.seed)
