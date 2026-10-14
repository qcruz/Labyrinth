"""
Focus + Confidence-Gated Write-Back — The Full Self-Directed Loop.

Combines:
  - ReadingWrapper: AN chooses when to focus (reinforce content)
  - WriteBackWrapper with confidence_threshold: AN's answers only
    written back when confidence >= threshold

This is the complete self-directed learning pipeline:
  1. Agent sees reading material → decides to focus or skip
  2. Agent answers questions → confident answers reinforce WM
  3. Better WM → better answers → more confident write-back → virtuous cycle

Tests across multiple topics to confirm generality.

Conditions:
  A) Baseline (pre-taught, no wrappers)
  B) Focus only (ReadingWrapper)
  C) Write-back only (threshold=0.0, writes all)
  D) Write-back + confidence gate (threshold=0.7)
  E) Focus + write-back (no gate)
  F) Focus + confidence-gated write-back (threshold=0.7)
  G) Focus + high-confidence gate (threshold=0.9)

Usage:
    python3 -m experiments.focus_confidence_combined
    python3 -m experiments.focus_confidence_combined --train 200 --topics 3
"""

import argparse
import json
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.reading_wrapper import ReadingWrapper
from src.environments.self_teaching import WriteBackWrapper


def fetch_cluster(topic: str, log) -> dict[str, str]:
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        log(f"    Fetching {title}...", end=" ")
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            log(f"{len(text)} chars")
        else:
            log("SKIPPED")
    return articles


def train_and_eval(wm, env, num_actions, train_eps, eval_eps):
    """PPO train and evaluate. Returns (accuracy, stats)."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_eps // batch_size

    total_focus = total_skip = total_writes = total_writes_skipped = 0

    for _ in range(updates):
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

                confidence = probs[action.item()].item()
                # Pass confidence to whatever wrapper needs it
                for obj in [env, getattr(env, 'base_env', None)]:
                    if obj and hasattr(obj, 'set_confidence'):
                        obj.set_confidence(confidence)

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                _, reward, done, info = env.step(action.item())
                rews.append(reward)

            # Collect stats
            if hasattr(env, 'get_stats'):
                s = env.get_stats()
                total_focus += s.get("focused", 0)
                total_skip += s.get("skipped", 0)
            for obj in [env, getattr(env, 'base_env', None)]:
                if obj and hasattr(obj, 'writes_made'):
                    total_writes += obj.writes_made
                    total_writes_skipped += obj.writes_skipped
                    break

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
            lo, v = an(st)
            p = F.softmax(lo, -1)
            d = torch.distributions.Categorical(p)
            nlp = d.log_prob(at)
            ent = d.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(v, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Evaluate
    correct = total = 0
    for _ in range(eval_eps):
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
                probs = F.softmax(logits, dim=-1)
                confidence = probs[action].item()

            for obj in [env, getattr(env, 'base_env', None)]:
                if obj and hasattr(obj, 'set_confidence'):
                    obj.set_confidence(confidence)

            _, _, done, info = env.step(action)
            if info.get("phase") == "task" or "correct" in info:
                total += 1
                if info.get("correct"):
                    correct += 1

    accuracy = correct / max(total, 1)
    stats = {
        "focus": total_focus,
        "skip": total_skip,
        "writes": total_writes,
        "writes_skipped": total_writes_skipped,
        "focus_rate": total_focus / max(total_focus + total_skip, 1),
    }
    return accuracy, stats


def make_env(condition, data, wm):
    """Build environment for a given condition."""
    base = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)

    if condition == "A":  # Baseline
        return base, 5

    elif condition == "B":  # Focus only
        env = ReadingWrapper(base, wm,
                             segments=data["teaching_sequences"],
                             reading_frequency=0.3,
                             focus_repeats=3, focus_cost=0.05)
        return env, 6

    elif condition == "C":  # Write-back, no gate
        env = WriteBackWrapper(base, wm, write_weight=0.1,
                               confidence_threshold=0.0)
        return env, 5

    elif condition == "D":  # Write-back, gate=0.7
        env = WriteBackWrapper(base, wm, write_weight=0.1,
                               confidence_threshold=0.7)
        return env, 5

    elif condition == "E":  # Focus + write-back (no gate)
        wb = WriteBackWrapper(base, wm, write_weight=0.1,
                              confidence_threshold=0.0)
        env = ReadingWrapper(wb, wm,
                             segments=data["teaching_sequences"],
                             reading_frequency=0.3,
                             focus_repeats=3, focus_cost=0.05)
        return env, 6

    elif condition == "F":  # Focus + confidence gate 0.7
        wb = WriteBackWrapper(base, wm, write_weight=0.1,
                              confidence_threshold=0.7)
        env = ReadingWrapper(wb, wm,
                             segments=data["teaching_sequences"],
                             reading_frequency=0.3,
                             focus_repeats=3, focus_cost=0.05)
        return env, 6

    elif condition == "G":  # Focus + high gate 0.9
        wb = WriteBackWrapper(base, wm, write_weight=0.1,
                              confidence_threshold=0.9)
        env = ReadingWrapper(wb, wm,
                             segments=data["teaching_sequences"],
                             reading_frequency=0.3,
                             focus_repeats=3, focus_cost=0.05)
        return env, 6


CONDITIONS = [
    ("A", "Baseline"),
    ("B", "Focus only"),
    ("C", "Write-back (no gate)"),
    ("D", "Write-back (gate=0.7)"),
    ("E", "Focus + write-back"),
    ("F", "Focus + gate=0.7"),
    ("G", "Focus + gate=0.9"),
]


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg="", end="\n"):
        text = msg + end
        print(text, end="", flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  FOCUS + CONFIDENCE-GATED WRITE-BACK — Full Self-Directed Loop")
    log(f"  {args.train} train eps, {args.eval} eval eps")
    log("=" * 70)

    topics = list(TOPIC_CLUSTERS.keys())[:args.topics]
    all_results = {}

    for topic in topics:
        log(f"\n{'═' * 70}")
        log(f"  TOPIC: {topic}")
        log(f"{'═' * 70}")

        articles = fetch_cluster(topic, log)
        if len(articles) < 3:
            log(f"  Not enough articles ({len(articles)}), skipping")
            continue

        titles = list(articles.keys())
        test_title = titles[-1]
        data = prepare_extrapolation_data(
            articles, test_title, blank_fraction=0.1)

        if len(data["test_problems"]) < 5:
            log(f"  Too few problems ({len(data['test_problems'])}), skipping")
            continue

        log(f"  Test: {test_title}, {len(data['test_problems'])} problems")

        topic_results = {}
        for cond_id, cond_name in CONDITIONS:
            random.seed(args.seed)
            torch.manual_seed(args.seed)

            wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
            wm.pre_teach(data["teaching_sequences"], verbose=False)

            env, num_actions = make_env(cond_id, data, wm)
            acc, stats = train_and_eval(wm, env, num_actions,
                                        args.train, args.eval)

            fr = f"{stats['focus_rate']:.0%}" if stats['focus'] > 0 else "-"
            wr = f"{stats['writes']}" if stats['writes'] > 0 else "-"
            ws = f"/{stats['writes_skipped']}" if stats['writes_skipped'] > 0 else ""

            log(f"  [{cond_id}] {cond_name:<25} {acc:>7.1%}  "
                f"focus={fr}  writes={wr}{ws}")

            topic_results[cond_id] = {"acc": acc, "stats": stats}

        all_results[topic] = topic_results

    # ── Summary across topics ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY ACROSS TOPICS")
    log(f"{'═' * 70}")

    header = f"  {'Condition':<28}"
    for topic in all_results:
        header += f" {topic[:12]:>12}"
    header += f" {'AVG':>8}"
    log(header)
    log(f"  {'─' * (30 + 13 * len(all_results) + 8)}")

    for cond_id, cond_name in CONDITIONS:
        row = f"  [{cond_id}] {cond_name:<24}"
        accs = []
        for topic in all_results:
            if cond_id in all_results[topic]:
                acc = all_results[topic][cond_id]["acc"]
                row += f" {acc:>11.1%}"
                accs.append(acc)
            else:
                row += f" {'n/a':>11}"
        avg = sum(accs) / len(accs) if accs else 0
        row += f" {avg:>7.1%}"
        log(row)

    # Deltas vs baseline
    log(f"\n  Deltas vs Baseline:")
    for cond_id, cond_name in CONDITIONS[1:]:
        deltas = []
        for topic in all_results:
            if cond_id in all_results[topic] and "A" in all_results[topic]:
                d = all_results[topic][cond_id]["acc"] - all_results[topic]["A"]["acc"]
                deltas.append(d)
        if deltas:
            avg_d = sum(deltas) / len(deltas)
            log(f"  [{cond_id}] {cond_name:<24} avg {avg_d:+.1%}")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in [f"focus_confidence_{ts}.txt", "latest_focus_confidence.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)

    # JSON
    json_results = {}
    for topic, tr in all_results.items():
        json_results[topic] = {k: v["acc"] for k, v in tr.items()}
    with open(os.path.join(transcript_dir, f"focus_confidence_data_{ts}.json"), "w") as f:
        json.dump({"config": vars(args), "results": json_results}, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_focus_confidence.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=5)
    parser.add_argument("--topics", type=int, default=3,
                        help="Number of topics to test (max 6)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
