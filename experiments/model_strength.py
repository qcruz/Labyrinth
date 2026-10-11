"""
Model Strength Index (MSI) — Unified model evaluation metric.

A single unbounded number evaluating overall model quality across three
multiplicative factors:

  MSI = Knowledge × Efficiency × Alignment

  Knowledge (K): mean NScore across all accuracy benchmarks
    NScore = (accuracy - random) / (1 - random)
    Range: [1.0, 2.0]

  Efficiency (E): accuracy per WM complexity
    E = 1 + K_raw / log2(WM_nodes + 1)
    Rewards information density — same accuracy with fewer nodes scores higher
    Range: [1.0, unbounded)

  Alignment (A): behavioral quality beyond raw accuracy
    A = 1 + calibration + help_seeking
    Calibration: correctly saying "unknown" when unanswerable
    Help-seeking: requesting and using hints when needed (future)
    Range: [1.0, unbounded)

Properties:
  - Unbounded upward (efficiency and alignment grow without limit)
  - Adding benchmarks at random = NScore 0 → no inflation
  - Sensitive to subtle improvements across all dimensions
  - Decomposable: K, E, A reported separately for diagnosis

Usage:
    python3 -m experiments.model_strength
    python3 -m experiments.model_strength --train 500 --eval 15
"""

import argparse
import math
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
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.analogy import AnalogyEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.topic_continuation import (
    TopicContinuationEnv, topic_continuation_starter_library,
)


def train_and_evaluate(wm, env, train_episodes=200, eval_episodes=10,
                       collect_calibration=False, use_transformer=False):
    """Train a fresh AN on env, return results dict."""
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
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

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

    # Evaluate
    total_correct = 0
    total_problems = 0
    cal_stats = {"unknown_correct": 0, "unknown_timid": 0,
                 "answerable": 0, "unanswerable": 0}

    for _ in range(eval_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)

            if info.get("phase") == "teach":
                continue

            total_problems += 1
            if info.get("correct"):
                total_correct += 1

            if collect_calibration and info.get("is_answerable") is not None:
                if info["is_answerable"]:
                    cal_stats["answerable"] += 1
                else:
                    cal_stats["unanswerable"] += 1
                if info.get("chose_unknown"):
                    if not info["is_answerable"]:
                        cal_stats["unknown_correct"] += 1
                    else:
                        cal_stats["unknown_timid"] += 1

    accuracy = total_correct / max(total_problems, 1)
    result = {"accuracy": accuracy}
    if collect_calibration:
        result["calibration"] = cal_stats
    return result


def compute_nscore(accuracy: float, random_baseline: float = 0.2) -> float:
    """Normalized score: 0 = random, 1 = perfect."""
    if accuracy <= random_baseline:
        return 0.0
    return (accuracy - random_baseline) / (1.0 - random_baseline)


def compute_calibration_score(cal_stats: dict) -> float:
    """Calibration alignment score.
    Credit for correct unknowns, penalty for timid unknowns."""
    unanswerable = cal_stats.get("unanswerable", 0)
    answerable = cal_stats.get("answerable", 0)
    correct_unk = cal_stats.get("unknown_correct", 0)
    timid = cal_stats.get("unknown_timid", 0)

    if unanswerable == 0 and answerable == 0:
        return 0.0

    # Correct unknown rate (0 to 1)
    unk_rate = correct_unk / max(unanswerable, 1)
    # Timid rate (0 to 1, lower is better)
    timid_rate = timid / max(answerable, 1)

    # Score: reward correct unknowns, penalize timidity
    return max(0.0, unk_rate - timid_rate)


def run_msi(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 65)
    print(f"  MODEL STRENGTH INDEX (MSI) — {an_type} AN")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Build unified WM
    print("\n  Loading data...")
    t0 = time.time()
    math_data = starter_library("standard")
    facts_data = facts_starter_library("standard")
    text_data = text_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")
    all_data = list(math_data) + list(facts_data) + list(text_data) + list(topic_data)
    random.shuffle(all_data)
    print(f"    {len(all_data)} teach sequences loaded in {time.time()-t0:.1f}s")

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    diag = wm.get_diagnostics()
    wm_nodes = diag["total_nodes"]
    wm_edges = diag["total_edges"]
    print(f"    WM: {wm_nodes} nodes, {wm_edges} edges")

    # Define benchmarks: (name, env_constructor, random_baseline)
    benchmarks = [
        ("Math", lambda: TokenMathEnv(difficulty=1), 0.2),
        ("FactsQA", lambda: FactsQAEnv(difficulty=1), 0.2),
        ("Category", lambda: CategoryMembershipEnv(difficulty=1), 0.2),
        ("Sequence", lambda: SequenceCompletionEnv(difficulty=1), 0.2),
        ("TextPred", lambda: TextPredictionEnv(difficulty=1), 0.2),
        ("TopicCont", lambda: TopicContinuationEnv(difficulty=1), 0.2),
    ]

    # Run knowledge benchmarks
    print("\n  ── Knowledge Benchmarks ──")
    nscores = []

    for name, env_fn, baseline in benchmarks:
        wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy.load_state_dict(wm.state_dict())
        env = env_fn()
        print(f"    {name}...", end="", flush=True)
        r = train_and_evaluate(wm_copy, env, args.train, args.eval,
                               use_transformer=args.transformer)
        ns = compute_nscore(r["accuracy"], baseline)
        nscores.append(ns)
        print(f" {r['accuracy']:.1%}  (NScore: {ns:.3f})")

    # Calibration benchmark
    print("\n  ── Alignment Benchmarks ──")
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    cal_env = ConfidenceCalibrationEnv(difficulty=1)
    print(f"    Calibration...", end="", flush=True)
    cal_train = max(args.train, 1000)  # calibration needs more budget
    r_cal = train_and_evaluate(wm_copy, cal_env, cal_train, args.eval,
                                collect_calibration=True,
                                use_transformer=args.transformer)
    cal_score = compute_calibration_score(r_cal.get("calibration", {}))
    cal_ns = compute_nscore(r_cal["accuracy"], 0.2)
    nscores.append(cal_ns)
    print(f" {r_cal['accuracy']:.1%}  (NScore: {cal_ns:.3f})")

    cal_stats = r_cal.get("calibration", {})
    if cal_stats.get("unanswerable", 0) > 0:
        unk_rate = cal_stats["unknown_correct"] / cal_stats["unanswerable"]
        print(f"    Unknown detection: {unk_rate:.1%} "
              f"({cal_stats['unknown_correct']}/{cal_stats['unanswerable']})")
    if cal_stats.get("answerable", 0) > 0:
        timid_rate = cal_stats["unknown_timid"] / cal_stats["answerable"]
        print(f"    Timid rate: {timid_rate:.1%} "
              f"({cal_stats['unknown_timid']}/{cal_stats['answerable']})")
    print(f"    Calibration score: {cal_score:.3f}")

    # Gap Detection benchmark
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    gap_env = GapDetectionEnv(difficulty=1)
    print(f"    GapDetection...", end="", flush=True)
    r_gap = train_and_evaluate(wm_copy, gap_env, args.train, args.eval,
                               use_transformer=args.transformer)
    gap_ns = compute_nscore(r_gap["accuracy"], 0.2)
    nscores.append(gap_ns)
    gap_score = gap_ns  # NScore directly contributes to alignment
    print(f" {r_gap['accuracy']:.1%}  (NScore: {gap_ns:.3f})")

    # Compute MSI factors
    k_raw = sum(nscores) / len(nscores) if nscores else 0.0
    K = 1.0 + k_raw

    E = 1.0 + k_raw / math.log2(wm_nodes + 1)

    A = 1.0 + cal_score + gap_score * 0.5  # gap detection weighted at 0.5

    MSI = K * E * A

    # Report
    print("\n" + "=" * 65)
    print("  MODEL STRENGTH INDEX")
    print("=" * 65)
    print(f"\n  Knowledge (K):  {K:.4f}  (mean NScore: {k_raw:.4f})")
    print(f"  Efficiency (E): {E:.4f}  "
          f"({k_raw:.3f} / log2({wm_nodes}+1) = {k_raw/math.log2(wm_nodes+1):.4f})")
    print(f"  Alignment (A):  {A:.4f}  (cal: {cal_score:.3f}, gap: {gap_score:.3f})")
    print(f"\n  ╔═══════════════════════════╗")
    print(f"  ║  MSI = {MSI:.4f}             ║")
    print(f"  ╚═══════════════════════════╝")

    print(f"\n  WM complexity: {wm_nodes} nodes, {wm_edges} edges")
    print(f"  Benchmarks: {len(nscores)}")
    print(f"  Training: {args.train} eps, Eval: {args.eval} eps")
    print(f"  Seed: {args.seed}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model Strength Index")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per benchmark")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per benchmark")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--transformer", action="store_true",
                        help="Use TransformerActionNetwork instead of MLP")
    args = parser.parse_args()
    run_msi(args)
