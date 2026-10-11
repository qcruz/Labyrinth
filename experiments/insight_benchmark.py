"""
Insight Benchmark — Incremental progress toward conversation and self-knowledge.

Fast benchmarks (200 train episodes) measuring sub-skills needed for
conversational ability and model insight:

  1. Context Recall: retrieve info observed earlier in the episode
  2. Topic Continuation: pick on-topic response from context
  3. Confidence Calibration: know when you don't know (insight)

Usage:
    python3 -m experiments.insight_benchmark
    python3 -m experiments.insight_benchmark --train 200 --eval 10
"""

import argparse
import random
import sys
import os
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.context_recall import ContextRecallEnv
from src.environments.topic_continuation import (
    TopicContinuationEnv, topic_continuation_starter_library,
)
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv


def train_and_evaluate(wm, env, train_episodes=200, eval_episodes=10,
                       interleaved_data=None, interleaved_rounds=3,
                       collect_insight_stats=False, use_sessions=False,
                       use_transformer=False):
    """Train a fresh AN on env using WM, return results dict.

    If use_sessions=True, wraps each episode in begin_session()/end_session()
    so that tokens observed during the episode are rolled back afterward.
    This prevents cross-episode contamination for episodic tasks like context recall.
    """
    input_size = wm.compact_output_size(num_options=5)
    component_splits = wm.compact_component_splits()
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=component_splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                           hidden_size=128, component_splits=component_splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for update_i in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            if use_sessions:
                wm.begin_session()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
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

            # GAE
            advantages, returns = [], []
            gae, next_val = 0.0, 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + 0.99 * next_val - values[t]
                gae = delta + 0.99 * 0.95 * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[t])
                next_val = values[t]

            if use_sessions:
                wm.end_session()

            all_states.extend(states)
            all_actions.extend(actions)
            all_log_probs.extend(log_probs_old)
            all_advantages.extend(advantages)
            all_returns.extend(returns)

        if not all_states:
            continue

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
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        # Interleaved expansion
        if interleaved_data and interleaved_rounds > 0:
            interval = max(updates // interleaved_rounds, 1)
            if (update_i + 1) % interval == 0:
                round_idx = (update_i + 1) // interval - 1
                chunk_size = len(interleaved_data) // interleaved_rounds
                start = round_idx * chunk_size
                end = start + chunk_size
                chunk = interleaved_data[start:end]
                if chunk:
                    wm.pre_teach(chunk, verbose=False)

    # Evaluate
    total_correct = 0
    total_problems = 0
    insight_stats = {"unknown_correct": 0, "unknown_timid": 0,
                     "answerable": 0, "unanswerable": 0}

    for _ in range(eval_episodes):
        obs = env.reset()
        wm.reset_memory()
        if use_sessions:
            wm.begin_session()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=not use_sessions)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)

            if info.get("phase") == "teach":
                continue  # don't count teach steps

            total_problems += 1
            if info.get("correct"):
                total_correct += 1

            if collect_insight_stats:
                if info.get("is_answerable") is not None:
                    if info["is_answerable"]:
                        insight_stats["answerable"] += 1
                    else:
                        insight_stats["unanswerable"] += 1
                    if info.get("chose_unknown"):
                        if not info["is_answerable"]:
                            insight_stats["unknown_correct"] += 1
                        else:
                            insight_stats["unknown_timid"] += 1

        if use_sessions:
            wm.end_session()

    accuracy = total_correct / max(total_problems, 1)
    result = {"accuracy": accuracy}

    if collect_insight_stats:
        result["insight"] = insight_stats

    return result


def grade(acc: float) -> str:
    if acc >= 0.80: return "A"
    if acc >= 0.60: return "B"
    if acc >= 0.40: return "C"
    if acc >= 0.25: return "D"
    return "F"


def run_benchmark(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 60)
    print(f"  INSIGHT BENCHMARK — {an_type} AN")
    print("=" * 60)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Build unified WM
    print("\n  Loading data...")
    t0 = time.time()
    facts_data = facts_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")
    all_teach = list(facts_data) + list(topic_data)
    random.shuffle(all_teach)

    facts_expand = facts_starter_library("comprehensive")
    topic_expand = topic_continuation_starter_library("comprehensive")

    print(f"    facts: {len(facts_data)}, topic: {len(topic_data)}")
    print(f"  Loaded in {time.time() - t0:.1f}s")

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_teach, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    results = {}

    # ── Context Recall ──
    print(f"\n  [CONTEXT RECALL] retrieve recently observed facts...")
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    env = ContextRecallEnv(difficulty=1)
    r = train_and_evaluate(wm_copy, env, args.train, args.eval,
                           use_sessions=True, use_transformer=args.transformer)
    results["context_recall"] = r["accuracy"]
    print(f"    Accuracy: {r['accuracy']:.1%}")

    # ── Topic Continuation ──
    print(f"\n  [TOPIC CONTINUATION] pick on-topic response...")
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    env = TopicContinuationEnv(difficulty=1)
    r = train_and_evaluate(wm_copy, env, args.train, args.eval,
                           interleaved_data=topic_expand,
                           interleaved_rounds=3,
                           use_transformer=args.transformer)
    results["topic_continuation"] = r["accuracy"]
    print(f"    Accuracy: {r['accuracy']:.1%}")

    # ── Confidence Calibration ──
    print(f"\n  [CONFIDENCE CALIBRATION] know when you don't know...")
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    env = ConfidenceCalibrationEnv(difficulty=1)
    calib_train = max(args.train, 1000)
    r = train_and_evaluate(wm_copy, env, calib_train, args.eval,
                           collect_insight_stats=True,
                           use_transformer=args.transformer)
    results["confidence"] = r["accuracy"]
    insight = r.get("insight", {})
    print(f"    Accuracy: {r['accuracy']:.1%}")
    if insight.get("unanswerable", 0) > 0:
        unk_rate = insight["unknown_correct"] / insight["unanswerable"]
        print(f"    Unknown detection: {unk_rate:.1%} "
              f"({insight['unknown_correct']}/{insight['unanswerable']} unanswerable)")
    if insight.get("answerable", 0) > 0:
        timid_rate = insight["unknown_timid"] / insight["answerable"]
        print(f"    Timid rate: {timid_rate:.1%} "
              f"({insight['unknown_timid']}/{insight['answerable']} answerable)")

    # ── Gap Detection ──
    print(f"\n  [GAP DETECTION] identify which questions you can answer...")
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    env = GapDetectionEnv(difficulty=1)
    r = train_and_evaluate(wm_copy, env, args.train, args.eval,
                           use_transformer=args.transformer)
    results["gap_detection"] = r["accuracy"]
    print(f"    Accuracy: {r['accuracy']:.1%}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"\n  {'Benchmark':<25} {'Accuracy':>10} {'Grade':>6}")
    print(f"  {'─' * 43}")
    for name, acc in results.items():
        label = name.replace("_", " ").title()
        print(f"  {label:<25} {acc:>9.1%} {grade(acc):>5}")

    avg = sum(results.values()) / len(results)
    print(f"  {'─' * 43}")
    print(f"  {'AVERAGE':<25} {avg:>9.1%} {grade(avg):>5}")
    print(f"\n  Random baseline: 20%")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insight Benchmark")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per benchmark")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per benchmark")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--transformer", action="store_true",
                        help="Use TransformerActionNetwork instead of MLP")
    args = parser.parse_args()
    run_benchmark(args)
