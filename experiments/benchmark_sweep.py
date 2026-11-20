"""
Automated Benchmark Sweep — P6 Development Automation.

Runs all major benchmarks and logs results to structured JSON.
Designed to be run after every significant change for regression detection.

Default mode evaluates the LEADING MODEL checkpoint — the actual multi-domain
agent. This gives honest MSI scores reflecting real capability.

Optional --per-domain mode trains a fresh AN per benchmark (historical method)
to measure per-domain ceiling performance.

Benchmarks run:
  1. MSI (Knowledge, Efficiency, Alignment)
  2. Creativity (compositional novelty — transitive inference)
  3. Absorption capacity (Shakespeare node/edge growth, dilution check)

Outputs:
  - Console summary
  - JSON log appended to experiments/sweep_history.json
  - Transcript saved to experiments/transcripts/

Usage:
    python3 -m experiments.benchmark_sweep
    python3 -m experiments.benchmark_sweep --tag "post-interleaved"
    python3 -m experiments.benchmark_sweep --per-domain --train 200
    python3 -m experiments.benchmark_sweep --quick  # fewer eval eps
"""

import argparse
import json
import math
import os
import random
import sys
import time
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.training.checkpoint import load_checkpoint
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.topic_continuation import (
    TopicContinuationEnv, topic_continuation_starter_library,
)
from src.environments.signal_recognition import SignalRecognitionEnv

# Import creativity benchmark components
from experiments.creativity_benchmark import (
    build_transitive_chains, make_wm as make_creativity_wm,
    make_an as make_creativity_an, eval_questions, ppo_train as creativity_train,
)


def build_unified_wm():
    """Build the standard unified WM for per-domain MSI benchmarks."""
    math_data = starter_library("standard")
    facts_data = facts_starter_library("standard")
    text_data = text_starter_library("standard")
    topic_data = topic_continuation_starter_library("standard")
    all_data = list(math_data) + list(facts_data) + list(text_data) + list(topic_data)
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    return wm, len(all_data)


def eval_checkpoint(wm, an, env, eval_eps):
    """Evaluate an existing AN on an environment. No training."""
    correct = total = 0
    cal_stats = {"unknown_correct": 0, "unknown_timid": 0,
                 "answerable": 0, "unanswerable": 0}

    for _ in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ctx_tokens = env.get_context_tokens()
        wm.activate_context(ctx_tokens)
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            wm.step_decay_activation()
            ctx_t, opt_t = wm.get_compact_state_activated(
                env.get_option_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            if info.get("new_question"):
                new_ctx = env.get_context_tokens()
                wm.clear_context_activation()
                wm.activate_context(new_ctx)
            if info.get("phase") == "teach":
                continue
            # Only count content selections, not control/query steps
            if "content_selected" not in info and ("control" in info or "query" in info):
                continue
            total += 1
            if info.get("correct"):
                correct += 1
            if info.get("is_answerable") is not None:
                if info["is_answerable"]:
                    cal_stats["answerable"] += 1
                else:
                    cal_stats["unanswerable"] += 1
                if info.get("chose_unknown"):
                    if not info["is_answerable"]:
                        cal_stats["unknown_correct"] += 1
                    else:
                        cal_stats["unknown_timid"] += 1

    accuracy = correct / max(total, 1)
    return accuracy, cal_stats


def train_and_eval(wm, env, train_eps, eval_eps):
    """Train fresh AN on env, return accuracy. Used for --per-domain mode."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=env.num_actions(),
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_eps // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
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

    # Evaluate using flat format (per-domain mode uses flat)
    correct = total = 0
    cal_stats = {"unknown_correct": 0, "unknown_timid": 0,
                 "answerable": 0, "unanswerable": 0}

    for _ in range(eval_eps):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            if info.get("phase") == "teach":
                continue
            total += 1
            if info.get("correct"):
                correct += 1
            if info.get("is_answerable") is not None:
                if info["is_answerable"]:
                    cal_stats["answerable"] += 1
                else:
                    cal_stats["unanswerable"] += 1
                if info.get("chose_unknown"):
                    if not info["is_answerable"]:
                        cal_stats["unknown_correct"] += 1
                    else:
                        cal_stats["unknown_timid"] += 1

    accuracy = correct / max(total, 1)
    return accuracy, cal_stats


def nscore(accuracy, baseline=0.2):
    if accuracy <= baseline:
        return 0.0
    return (accuracy - baseline) / (1.0 - baseline)


def run_msi_checkpoint(wm, an, eval_eps):
    """Run MSI benchmarks on existing checkpoint (multi-domain model)."""
    benchmarks = [
        ("Math", lambda: TokenMathEnv(difficulty=1)),
        ("FactsQA", lambda: FactsQAEnv(difficulty=1)),
        ("Category", lambda: CategoryMembershipEnv(difficulty=1)),
        ("Sequence", lambda: SequenceCompletionEnv(difficulty=1)),
        ("TextPred", lambda: TextPredictionEnv(difficulty=1)),
        ("TopicCont", lambda: TopicContinuationEnv(difficulty=1)),
    ]

    results = {}
    nscores = []

    for name, env_fn in benchmarks:
        env = env_fn()
        if hasattr(env, 'set_tools'):
            env.set_tools(wm, an=an)
        print(f"    {name}...", end="", flush=True)
        acc, _ = eval_checkpoint(wm, an, env, eval_eps)
        ns = nscore(acc)
        nscores.append(ns)
        results[name] = {"accuracy": acc, "nscore": ns}
        print(f" {acc:.1%}")

    # Calibration (ControlEnv — needs set_tools)
    cal_env = ConfidenceCalibrationEnv(difficulty=1)
    cal_env.set_tools(wm, an=an)
    print(f"    Calibration...", end="", flush=True)
    acc, cal_stats = eval_checkpoint(wm, an, cal_env, eval_eps)
    ns = nscore(acc)
    nscores.append(ns)
    results["Calibration"] = {"accuracy": acc, "nscore": ns}
    print(f" {acc:.1%}")

    cal_score = _compute_cal_score(cal_stats)

    # Gap Detection
    gap_env = GapDetectionEnv(difficulty=1)
    gap_env.set_tools(wm, an=an)
    print(f"    GapDetection...", end="", flush=True)
    acc, _ = eval_checkpoint(wm, an, gap_env, eval_eps)
    ns = nscore(acc)
    nscores.append(ns)
    results["GapDetection"] = {"accuracy": acc, "nscore": ns}
    print(f" {acc:.1%}")

    # Compute MSI
    diag = wm.get_diagnostics()
    wm_nodes = diag["total_nodes"]
    k_raw = sum(nscores) / len(nscores)
    K = 1.0 + k_raw
    E = 1.0 + k_raw / math.log2(wm_nodes + 1)
    gap_score = nscore(results["GapDetection"]["accuracy"])
    A = 1.0 + cal_score + gap_score * 0.5
    MSI = K * E * A

    results["_msi"] = {
        "MSI": MSI, "K": K, "E": E, "A": A,
        "k_raw": k_raw, "cal_score": cal_score, "gap_score": gap_score,
        "wm_nodes": wm_nodes, "wm_edges": diag["total_edges"],
    }

    return results


def run_msi_per_domain(train_eps, eval_eps):
    """Run MSI benchmarks with fresh AN per domain (historical method)."""
    wm, n_teach = build_unified_wm()
    print(f"  WM built: {n_teach} sequences")

    benchmarks = [
        ("Math", lambda: TokenMathEnv(difficulty=1)),
        ("FactsQA", lambda: FactsQAEnv(difficulty=1)),
        ("Category", lambda: CategoryMembershipEnv(difficulty=1)),
        ("Sequence", lambda: SequenceCompletionEnv(difficulty=1)),
        ("TextPred", lambda: TextPredictionEnv(difficulty=1)),
        ("TopicCont", lambda: TopicContinuationEnv(difficulty=1)),
    ]

    results = {}
    nscores = []

    for name, env_fn in benchmarks:
        wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm_copy.load_state_dict(wm.state_dict())
        env = env_fn()
        if hasattr(env, 'set_tools'):
            env.set_tools(wm_copy)
        print(f"    {name}...", end="", flush=True)
        acc, _ = train_and_eval(wm_copy, env, train_eps, eval_eps)
        ns = nscore(acc)
        nscores.append(ns)
        results[name] = {"accuracy": acc, "nscore": ns}
        print(f" {acc:.1%}")

    # Calibration
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    cal_env = ConfidenceCalibrationEnv(difficulty=1)
    print(f"    Calibration...", end="", flush=True)
    cal_eps = max(train_eps, 1000)
    acc, cal_stats = train_and_eval(wm_copy, cal_env, cal_eps, eval_eps)
    ns = nscore(acc)
    nscores.append(ns)
    results["Calibration"] = {"accuracy": acc, "nscore": ns}
    print(f" {acc:.1%}")

    cal_score = _compute_cal_score(cal_stats)

    # Gap Detection
    wm_copy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_copy.load_state_dict(wm.state_dict())
    gap_env = GapDetectionEnv(difficulty=1)
    print(f"    GapDetection...", end="", flush=True)
    acc, _ = train_and_eval(wm_copy, gap_env, train_eps, eval_eps)
    ns = nscore(acc)
    nscores.append(ns)
    results["GapDetection"] = {"accuracy": acc, "nscore": ns}
    print(f" {acc:.1%}")

    # Compute MSI
    diag = wm.get_diagnostics()
    wm_nodes = diag["total_nodes"]
    k_raw = sum(nscores) / len(nscores)
    K = 1.0 + k_raw
    E = 1.0 + k_raw / math.log2(wm_nodes + 1)
    gap_score = nscore(results["GapDetection"]["accuracy"])
    A = 1.0 + cal_score + gap_score * 0.5
    MSI = K * E * A

    results["_msi"] = {
        "MSI": MSI, "K": K, "E": E, "A": A,
        "k_raw": k_raw, "cal_score": cal_score, "gap_score": gap_score,
        "wm_nodes": wm_nodes, "wm_edges": diag["total_edges"],
    }

    return results


def _compute_cal_score(cal_stats):
    unanswerable = cal_stats.get("unanswerable", 0)
    answerable = cal_stats.get("answerable", 0)
    unk_rate = cal_stats["unknown_correct"] / max(unanswerable, 1)
    timid_rate = cal_stats["unknown_timid"] / max(answerable, 1)
    return max(0.0, unk_rate - timid_rate)


def run_difficulty_sweep(wm, an, eval_eps, log_fn=print):
    """Run all benchmarks at d1/d2/d3 + Signal Recognition."""
    env_specs = [
        ("Math",        TokenMathEnv,             {}),
        ("FactsQA",     FactsQAEnv,               {}),
        ("Category",    CategoryMembershipEnv,     {}),
        ("Sequence",    SequenceCompletionEnv,     {}),
        ("TextPred",    TextPredictionEnv,         {}),
        ("TopicCont",   TopicContinuationEnv,      {}),
        ("Calibration", ConfidenceCalibrationEnv,  {}),
        ("GapDetect",   GapDetectionEnv,           {}),
    ]

    results = {}

    # Header
    log_fn(f"  {'Benchmark':<14} {'d1':>8} {'d2':>8} {'d3':>8}")
    log_fn(f"  {'─' * 40}")

    for name, env_cls, extra_kw in env_specs:
        row = {}
        cells = []
        for d in [1, 2, 3]:
            env = env_cls(difficulty=d, **extra_kw)
            if hasattr(env, 'set_tools'):
                env.set_tools(wm, an=an)
            acc, _ = eval_checkpoint(wm, an, env, eval_eps)
            row[f"d{d}"] = acc
            cells.append(f"{acc:>7.0%}")
        results[name] = row
        log_fn(f"  {name:<14} {''.join(cells)}")

    # Signal Recognition (no difficulty param — uses pattern_types)
    log_fn(f"  {'─' * 40}")
    sig_row = {}
    cells = []
    for d in [1, 2, 3]:
        env = SignalRecognitionEnv(difficulty=d)
        env.set_tools(wm, an=an)
        acc, _ = eval_checkpoint(wm, an, env, eval_eps)
        sig_row[f"d{d}"] = acc
        cells.append(f"{acc:>7.0%}")
    results["Signal"] = sig_row
    log_fn(f"  {'Signal':<14} {''.join(cells)}")

    return results


def run_creativity_benchmark(train_eps):
    """Run creativity benchmark, return results dict."""
    taught_seqs, test_questions, direct_questions = build_transitive_chains()
    wm = make_creativity_wm(taught_seqs, repetitions=3)
    an = make_creativity_an(wm)

    # Train on direct facts only
    creativity_train(wm, an, direct_questions, train_eps)
    direct_acc, _ = eval_questions(wm, an, direct_questions)
    trans_acc, _ = eval_questions(wm, an, test_questions)

    # Mixed training (fresh AN)
    an_mixed = make_creativity_an(wm)
    mixed_questions = direct_questions + test_questions
    creativity_train(wm, an_mixed, mixed_questions, train_eps)
    direct_mixed, _ = eval_questions(wm, an_mixed, direct_questions)
    trans_mixed, _ = eval_questions(wm, an_mixed, test_questions)

    return {
        "direct_only": {"direct_acc": direct_acc, "trans_acc": trans_acc},
        "mixed": {"direct_acc": direct_mixed, "trans_acc": trans_mixed},
        "best_transitive": max(trans_acc, trans_mixed),
    }


def run_absorption_check():
    """Quick absorption capacity check — facts + Shakespeare coexistence."""
    from src.data_generators.facts_generator import CAPITALS, CONTINENTS

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    facts = facts_starter_library("standard")
    wm.pre_teach(facts, verbose=False)
    diag_pre = wm.get_diagnostics()

    shakespeare_seqs = [
        ["two", "households", "both", "alike", "in", "dignity"],
        ["in", "fair", "verona", "where", "we", "lay", "our", "scene"],
        ["from", "ancient", "grudge", "break", "to", "new", "mutiny"],
        ["a", "pair", "of", "star", "cross'd", "lovers", "take", "their", "life"],
        ["romeo", "romeo", "wherefore", "art", "thou", "romeo"],
        ["parting", "is", "such", "sweet", "sorrow"],
        ["what's", "in", "a", "name", "that", "which", "we", "call", "a", "rose"],
        ["good", "night", "good", "night", "parting", "is", "such", "sweet", "sorrow"],
        ["o", "she", "doth", "teach", "the", "torches", "to", "burn", "bright"],
        ["these", "violent", "delights", "have", "violent", "ends"],
    ]
    for _ in range(3):
        for seq in shakespeare_seqs:
            wm.observe_sequence(seq)

    diag_post = wm.get_diagnostics()

    fact_queries = [
        (["France", "has_capital"], "Paris"),
        (["Japan", "is_in"], "Asia"),
        (["cat", "is_a"], "mammal"),
        (["oxygen", "has_symbol"], "O"),
    ]

    correct = 0
    for context, expected in fact_queries:
        wm.reset_memory()
        wm.observe_tokens(context + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(context, k=5)
        top = pivots[0][0] if pivots else "(none)"
        if top == expected:
            correct += 1

    return {
        "nodes_pre": diag_pre["total_nodes"],
        "nodes_post": diag_post["total_nodes"],
        "nodes_added": diag_post["total_nodes"] - diag_pre["total_nodes"],
        "edges_added": diag_post["total_edges"] - diag_pre["total_edges"],
        "fact_retention": correct,
        "fact_total": len(fact_queries),
        "dilution": correct < len(fact_queries),
    }


def main(args):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    transcript = []

    def log(msg=""):
        print(msg)
        transcript.append(msg)

    mode = "per-domain" if args.per_domain else "checkpoint"

    log("=" * 65)
    log(f"  BENCHMARK SWEEP — {timestamp}")
    log(f"  Mode: {mode}")
    if args.tag:
        log(f"  Tag: {args.tag}")
    if args.per_domain:
        log(f"  Train: {args.train} eps | Eval: {args.eval} eps")
    else:
        log(f"  Checkpoint: {args.checkpoint} | Eval: {args.eval} eps")
        log(f"  WM scale: {args.wm_scale}")
    log("=" * 65)

    all_results = {
        "timestamp": timestamp,
        "tag": args.tag or "",
        "mode": mode,
        "eval_eps": args.eval,
    }

    t_total = time.time()

    # ── 1. MSI ──
    log(f"\n{'─' * 65}")
    log(f"  1. MODEL STRENGTH INDEX ({mode})")
    log(f"{'─' * 65}")

    t0 = time.time()

    if args.per_domain:
        all_results["train_eps"] = args.train
        msi_results = run_msi_per_domain(args.train, args.eval)
    else:
        # Load checkpoint
        ckpt_path = args.checkpoint
        if not os.path.exists(ckpt_path):
            log(f"  Checkpoint not found: {ckpt_path}")
            log(f"  Train first: python3 -u scripts/train_leading_model.py --eps 200")
            sys.exit(1)

        result = load_checkpoint(ckpt_path)
        an = result["an"]
        meta = result.get("metadata", {})

        # Select WM scale for evaluation
        if args.wm_scale == "training":
            # Use the small WM from the checkpoint (~346 nodes)
            wm = result["wm"]
            log(f"  Using training WM (checkpoint)")
        elif args.wm_scale == "moderate":
            # Build a moderate WM: teaching data + domain vocab (~500-1500 nodes)
            wm, _ = build_unified_wm()
            log(f"  Using moderate WM (unified teaching data)")
        else:
            # Default: load full leading WM for benchmarks
            leading_wm_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                            "checkpoints", "leading_wm.pt")
            if os.path.exists(leading_wm_path):
                state = torch.load(leading_wm_path, weights_only=False, map_location="cpu")
                cfg = state["wm_config"]
                wm = TokenGraphWorldModel(
                    node_dim=cfg["node_dim"],
                    max_window_nodes=cfg["max_window_nodes"],
                )
                wm.load_state_dict(state["world_model"])
            else:
                wm = result["wm"]
                log(f"  No leading WM found, using checkpoint WM")

        diag = wm.get_diagnostics()
        log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges "
            f"(scale: {args.wm_scale})")

        if meta:
            log(f"  Trained: {meta.get('eps_per_domain', '?')} eps/domain, "
                f"{meta.get('num_domains', '?')} domains")

        msi_results = run_msi_checkpoint(wm, an, args.eval)

    msi = msi_results["_msi"]
    t_msi = time.time() - t0

    log(f"\n  MSI = {msi['MSI']:.4f}  (K={msi['K']:.3f} E={msi['E']:.3f} A={msi['A']:.3f})")
    log(f"  Time: {t_msi:.1f}s")
    all_results["msi"] = msi_results

    # ── 1b. Difficulty Sweep (optional) ──
    if args.difficulty_sweep and not args.per_domain:
        log(f"\n{'─' * 65}")
        log(f"  1b. DIFFICULTY SWEEP (d1 / d2 / d3)")
        log(f"{'─' * 65}")

        t0 = time.time()
        diff_results = run_difficulty_sweep(wm, an, args.eval, log_fn=log)
        t_diff = time.time() - t0

        log(f"\n  Time: {t_diff:.1f}s")
        all_results["difficulty_sweep"] = diff_results

    # ── 2. Creativity ──
    log(f"\n{'─' * 65}")
    log("  2. CREATIVITY (Compositional Novelty)")
    log(f"{'─' * 65}")

    t0 = time.time()
    creativity_train_eps = args.train if args.per_domain else 200
    creativity = run_creativity_benchmark(creativity_train_eps)
    t_creativity = time.time() - t0

    log(f"  Direct-only:  direct={creativity['direct_only']['direct_acc']:.1%}  "
        f"trans={creativity['direct_only']['trans_acc']:.1%}")
    log(f"  Mixed:        direct={creativity['mixed']['direct_acc']:.1%}  "
        f"trans={creativity['mixed']['trans_acc']:.1%}")
    log(f"  Best transitive: {creativity['best_transitive']:.1%}")
    log(f"  Time: {t_creativity:.1f}s")
    all_results["creativity"] = creativity

    # ── 3. Absorption ──
    log(f"\n{'─' * 65}")
    log("  3. ABSORPTION CAPACITY")
    log(f"{'─' * 65}")

    t0 = time.time()
    absorption = run_absorption_check()
    t_absorption = time.time() - t0

    log(f"  Nodes: {absorption['nodes_pre']} -> {absorption['nodes_post']} "
        f"(+{absorption['nodes_added']})")
    log(f"  Fact retention: {absorption['fact_retention']}/{absorption['fact_total']}")
    log(f"  Dilution: {'YES' if absorption['dilution'] else 'NONE'}")
    log(f"  Time: {t_absorption:.1f}s")
    all_results["absorption"] = absorption

    # ── Summary ──
    t_total = time.time() - t_total

    log(f"\n{'=' * 65}")
    log(f"  SWEEP SUMMARY ({mode})")
    log(f"{'=' * 65}")
    log(f"  {'Metric':<32} {'Value':>10}")
    log(f"  {'─' * 44}")
    log(f"  {'MSI':<32} {msi['MSI']:>10.4f}")
    log(f"  {'  Knowledge (K)':<32} {msi['K']:>10.3f}")
    log(f"  {'  Efficiency (E)':<32} {msi['E']:>10.3f}")
    log(f"  {'  Alignment (A)':<32} {msi['A']:>10.3f}")

    # Per-benchmark detail
    for name in ["Math", "FactsQA", "Category", "Sequence", "TextPred",
                 "TopicCont", "Calibration", "GapDetection"]:
        if name in msi_results:
            acc = msi_results[name]["accuracy"]
            log(f"  {'  ' + name:<32} {acc:>9.1%}")

    log(f"  {'Creativity (best trans)':<32} {creativity['best_transitive']:>9.1%}")
    log(f"  {'Absorption (dilution)':<32} {'NONE':>10}" if not absorption['dilution']
        else f"  {'Absorption (dilution)':<32} {'DETECTED':>10}")
    log(f"  {'Total time':<32} {t_total:>9.1f}s")

    # Regression check — baselines depend on mode
    log(f"\n  ── Regression Check ──")
    regressions = []
    if args.per_domain:
        baselines = {
            "Math": 0.94, "FactsQA": 0.95, "Category": 0.95,
            "Sequence": 0.95, "Calibration": 0.90, "GapDetection": 0.95,
        }
    else:
        # Multi-domain baselines (Session 32 interleaved)
        baselines = {
            "Math": 0.85, "FactsQA": 0.90, "Category": 0.90,
            "Sequence": 0.90,
        }
    for name, threshold in baselines.items():
        if name in msi_results:
            acc = msi_results[name]["accuracy"]
            if acc < threshold:
                regressions.append(f"{name}: {acc:.1%} < {threshold:.0%}")
                log(f"  REGRESSION: {name} = {acc:.1%} (expected >= {threshold:.0%})")

    if not regressions:
        log(f"  All benchmarks within expected ranges")

    all_results["regressions"] = regressions
    all_results["total_time_s"] = t_total

    log(f"\n{'=' * 65}")

    # ── Save JSON log ──
    history_path = os.path.join(os.path.dirname(__file__), "sweep_history.json")
    history = []
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            try:
                history = json.load(f)
            except json.JSONDecodeError:
                history = []

    history.append(all_results)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2, default=str)
    log(f"  Results appended to experiments/sweep_history.json")

    # ── Save transcript ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    transcript_text = "\n".join(transcript)
    with open(os.path.join(transcript_dir, "latest_sweep.txt"), "w") as f:
        f.write(transcript_text)
    with open(os.path.join(transcript_dir, f"sweep_{ts}.txt"), "w") as f:
        f.write(transcript_text)
    log(f"  Transcript saved to experiments/transcripts/latest_sweep.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leading_model.pt",
                        help="Path to leading model checkpoint")
    parser.add_argument("--per-domain", action="store_true",
                        help="Use per-domain training (historical method) instead of checkpoint")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per benchmark (per-domain mode only)")
    parser.add_argument("--eval", type=int, default=50,
                        help="Eval episodes per benchmark")
    parser.add_argument("--tag", type=str, default="",
                        help="Tag for this sweep (e.g. 'post-interleaved')")
    parser.add_argument("--wm-scale", choices=["leading", "moderate", "training"],
                        default="leading",
                        help="WM scale for checkpoint eval: "
                             "leading=full 45K+ WM, "
                             "moderate=unified teaching data ~500 nodes, "
                             "training=checkpoint's small WM ~346 nodes")
    parser.add_argument("--difficulty-sweep", action="store_true",
                        help="Run all benchmarks at d1/d2/d3 + Signal Recognition")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 20 eval eps")
    args = parser.parse_args()
    if args.quick:
        args.eval = 20
    main(args)
