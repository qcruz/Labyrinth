"""
Migration Scale Analysis — Fine-grained WM scale testing for ControlEnv migration.

Builds WMs at 8 scale points, trains a fresh AN at each scale,
evaluates one benchmark at a time to isolate WM-scale effects.

Scale points:
  1. Empty:      0 nodes (no knowledge)
  2. Partial:    ~180 nodes (facts only)
  3. Full:       ~346 nodes (structured + domain vocab)
  4. Vocab+:     ~500 nodes (+ topic continuation)
  5. 1K:         ~1000 nodes (partial corpus)
  6. 5K:         ~5000 nodes (more corpus)
  7. 15K:        ~15000 nodes (most corpus)
  8. Leading:    ~45000 nodes (full corpus)

For each benchmark:
  - Train AN from scratch at that WM scale (50 eps, fast)
  - Eval accuracy (20 eps, greedy)
  - Record: accuracy, avg reward, avg steps, control token usage

Usage:
    python3 -u experiments/migration_scale_analysis.py --benchmark FactsQA
    python3 -u experiments/migration_scale_analysis.py --benchmark all
"""

import argparse
import json
import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.room_navigation import ROOMS
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.tools.text_corpus import load_corpus
from src.environments.topic_continuation import topic_continuation_starter_library

# Benchmarks
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.topic_continuation import TopicContinuationEnv

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "migration_scale_results.json")

DOMAIN_VOCAB = [
    ["rps", "rock", "paper", "scissors", "opponent"],
    ["tictactoe", "x_center", "o_top_left", "x_top_right"],
    ["guess", "range_1", "to_100", "higher", "lower"],
    ["coin", "predict", "H", "T", "heads", "tails"],
    ["war", "your_card", "king", "queen", "jack", "ace"],
    ["play", "fold", "double", "peek", "swap"],
    ["win", "loss", "draw", "won", "lost", "tied"],
    ["sandbox", "home", "welcome", "choose"],
    ["solve", "x", "=", "equation", "answer"],
]


def log(msg):
    print(msg, flush=True)


# ── WM Builders ──

def build_empty():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    return wm, "Empty"

def build_partial():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm, "Partial"

def build_full():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    for seq in DOMAIN_VOCAB * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])
    return wm, "Full"

def build_vocab_plus():
    wm, _ = build_full()
    topic_seqs = list(topic_continuation_starter_library("standard"))
    for seq in topic_seqs:
        wm.observe_sequence(seq)
    return wm, "Vocab+"

def build_corpus_partial(target_nodes, label):
    """Build WM with corpus absorbed up to ~target_nodes."""
    wm, _ = build_vocab_plus()
    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    if not sequences:
        return wm, label

    random.shuffle(sequences)
    for seq in sequences:
        wm.observe_sequence(seq, bulk=True)
        diag = wm.get_diagnostics()
        if diag["total_nodes"] >= target_nodes:
            break
    wm.finalize_bulk(embedding_passes=3)
    return wm, label

def build_leading():
    """Load the full leading WM."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "checkpoints", "leading_wm.pt")
    if not os.path.exists(path):
        log(f"Leading WM not found at {path}")
        return build_vocab_plus()
    state = torch.load(path, weights_only=False, map_location="cpu")
    cfg = state["wm_config"]
    wm = TokenGraphWorldModel(
        node_dim=cfg["node_dim"],
        max_window_nodes=cfg["max_window_nodes"],
    )
    wm.load_state_dict(state["world_model"])
    return wm, "Leading"


WM_BUILDERS = [
    ("Empty",   build_empty),
    ("Partial", build_partial),
    ("Full",    build_full),
    ("Vocab+",  build_vocab_plus),
    ("1K",      lambda: build_corpus_partial(1000, "1K")),
    ("5K",      lambda: build_corpus_partial(5000, "5K")),
    ("15K",     lambda: build_corpus_partial(15000, "15K")),
    ("Leading", build_leading),
]


# ── Benchmark constructors ──

def make_benchmark(name, wm, an):
    """Create benchmark env and wire tools."""
    constructors = {
        "FactsQA": lambda: FactsQAEnv(difficulty=3),
        "TokenMath": lambda: TokenMathEnv(),
        "Category": lambda: CategoryMembershipEnv(),
        "Sequence": lambda: SequenceCompletionEnv(),
        "Calibration": lambda: ConfidenceCalibrationEnv(difficulty=1),
        "GapDetect": lambda: GapDetectionEnv(),
        "TextPred": lambda: TextPredictionEnv(difficulty=1),
        "TopicCont": lambda: TopicContinuationEnv(difficulty=1),
    }
    if name not in constructors:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(constructors)}")
    env = constructors[name]()
    env.set_tools(wm, an=an)
    return env


# ── Training ──

def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def train_and_eval(wm, benchmark_name, train_eps=50, eval_eps=20):
    """Train fresh AN on one benchmark at one WM scale, then eval."""
    an = build_an(wm)
    env = make_benchmark(benchmark_name, wm, an)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    # ── Train ──
    for ep in range(train_eps):
        env.reset(); wm.reset_memory(); done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            # Zero context for control-only steps
            if hasattr(env, 'should_zero_context') and env.should_zero_context():
                ctx_t = torch.zeros_like(ctx_t)
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone())
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)

        if not rews:
            continue

        # GAE
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]

        # Group by width
        by_width = {}
        for t in range(len(rews)):
            n = opts_list[t].shape[0]
            by_width.setdefault(n, []).append(t)

        all_advs = torch.tensor(advs)
        adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

        for _ in range(4):
            total_loss = torch.tensor(0.0)
            total_steps = 0
            for width, indices in by_width.items():
                ctx_b = torch.stack([ctxs[i] for i in indices])
                opt_b = torch.stack([opts_list[i] for i in indices])
                act_b = torch.tensor([actions[i] for i in indices], dtype=torch.long)
                olp_b = torch.tensor([lps[i] for i in indices])
                adv_b = (torch.tensor([advs[i] for i in indices]) - adv_mean) / adv_std
                ret_b = torch.tensor([rets[i] for i in indices])
                corr_b = torch.tensor([corrects[i] for i in indices])

                logits, v = an((ctx_b, opt_b))
                conf = an.last_confidence
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                nlp = dist.log_prob(act_b)
                ratio = torch.exp(nlp - olp_b)

                ppo = (-torch.min(ratio * adv_b,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                       + 0.5 * F.smooth_l1_loss(v, ret_b)
                       - 0.05 * dist.entropy().mean())
                bce = F.binary_cross_entropy(conf, corr_b)
                batch_loss = ppo + 0.5 * bce

                total_loss = total_loss + batch_loss * len(indices)
                total_steps += len(indices)

            if total_steps > 0:
                avg_loss = total_loss / total_steps
                optimizer.zero_grad(); avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

    # ── Eval ──
    correct_count = 0
    total_count = 0
    total_reward = 0.0
    total_steps = 0
    control_usage = {}

    for ep in range(eval_eps):
        env.reset(); wm.reset_memory(); done = False
        ep_steps = 0
        ep_reward = 0.0

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            if hasattr(env, 'should_zero_context') and env.should_zero_context():
                ctx_t = torch.zeros_like(ctx_t)
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()

            # Track control token usage
            opts = env.options
            if action < len(opts):
                chosen = opts[action]
                if chosen in ALL_CONTROL_TOKENS:
                    control_usage[chosen] = control_usage.get(chosen, 0) + 1

            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_steps += 1

            if done:
                if info.get("accuracy") is not None:
                    # Multi-round: use final accuracy
                    acc = info["accuracy"]
                    correct_count += int(acc * max(info.get("total_count", 1), 1))
                    total_count += max(info.get("total_count", 1), 1)
                elif info.get("correct", False):
                    correct_count += 1
                    total_count += 1
                else:
                    total_count += 1

        total_reward += ep_reward
        total_steps += ep_steps

    accuracy = correct_count / max(total_count, 1)
    avg_reward = total_reward / max(eval_eps, 1)
    avg_steps = total_steps / max(eval_eps, 1)

    return {
        "accuracy": round(accuracy * 100, 1),
        "avg_reward": round(avg_reward, 2),
        "avg_steps": round(avg_steps, 1),
        "control_usage": control_usage,
        "correct": correct_count,
        "total": total_count,
    }


def run_benchmark(benchmark_name, train_eps=50, eval_eps=20):
    """Run one benchmark across all WM scales."""
    log(f"\n{'='*60}")
    log(f"  BENCHMARK: {benchmark_name}")
    log(f"  Train: {train_eps} eps | Eval: {eval_eps} eps (greedy)")
    log(f"{'='*60}")

    results = {}

    for scale_name, builder in WM_BUILDERS:
        t0 = time.time()
        log(f"\n  Scale: {scale_name}...")

        random.seed(42); torch.manual_seed(42)
        wm, label = builder()
        diag = wm.get_diagnostics()
        nodes = diag["total_nodes"]
        edges = diag["total_edges"]
        log(f"    WM: {nodes} nodes, {edges} edges")

        result = train_and_eval(wm, benchmark_name,
                                train_eps=train_eps, eval_eps=eval_eps)
        elapsed = time.time() - t0
        result["nodes"] = nodes
        result["edges"] = edges
        result["time"] = round(elapsed, 1)

        log(f"    Accuracy: {result['accuracy']}%  "
            f"Reward: {result['avg_reward']}  "
            f"Steps: {result['avg_steps']}  "
            f"({elapsed:.1f}s)")
        ctrl = result["control_usage"]
        if ctrl:
            ctrl_str = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl.items()))
            log(f"    Controls: {ctrl_str}")

        results[scale_name] = result

    # Summary table
    log(f"\n  {'Scale':<10} {'Nodes':>7} {'Acc':>7} {'Reward':>8} {'Steps':>7}")
    log(f"  {'─'*45}")
    for scale_name, _ in WM_BUILDERS:
        r = results[scale_name]
        log(f"  {scale_name:<10} {r['nodes']:>7} {r['accuracy']:>6.1f}% "
            f"{r['avg_reward']:>8.2f} {r['avg_steps']:>7.1f}")

    return results


def main(args):
    benchmark_names = [
        "FactsQA", "TokenMath", "Category", "Sequence",
        "Calibration", "GapDetect", "TextPred", "TopicCont",
    ]

    if args.benchmark != "all":
        benchmark_names = [args.benchmark]

    # Load existing results
    all_results = {}
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            all_results = json.load(f)

    for bname in benchmark_names:
        results = run_benchmark(bname,
                                train_eps=args.train_eps,
                                eval_eps=args.eval_eps)
        all_results[bname] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M"),
            "train_eps": args.train_eps,
            "eval_eps": args.eval_eps,
            "scales": results,
        }

        # Save after each benchmark
        with open(RESULTS_PATH, "w") as f:
            json.dump(all_results, f, indent=2)
        log(f"\n  Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="FactsQA",
                        help="Benchmark name or 'all'")
    parser.add_argument("--train-eps", type=int, default=50,
                        help="Training episodes per scale point")
    parser.add_argument("--eval-eps", type=int, default=20,
                        help="Eval episodes per scale point")
    args = parser.parse_args()
    main(args)
