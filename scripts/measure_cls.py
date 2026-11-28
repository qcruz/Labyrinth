"""
Continual Learning Score (CLS) — measures how WM knowledge growth
translates to improved capability with the SAME trained AN.

Tests the leading model's AN against WM at 5 knowledge levels:
  1. Empty:    Fresh graph, no pre-teaching (0 nodes)
  2. Partial:  Facts-only pre-teaching (~180 nodes)
  3. Full:     Complete pre-teaching + domain vocab (~346 nodes)
  4. Enriched: Full WM after training absorption (~1000+ nodes)
  5. Leading:  Persistent leading WM with ALL accumulated data (~5000+ nodes)

The AN weights are FIXED across all levels — only WM content changes.

Detailed breakdown:
  - Per-benchmark accuracy at each WM level
  - Per-benchmark delta (leading - empty) = CL benefit
  - Per-tier lift (how much each data addition helps)
  - AN minimum competency: Empty WM score = what AN can do without knowledge
  - WM-driven growth: Leading - Empty = what knowledge adds
  - Continual learning achieved when: AN has minimum competency AND
    WM growth reliably improves performance across domains

Usage:
    python3 -u scripts/measure_cls.py
    python3 -u scripts/measure_cls.py --eval 100
"""

import argparse
import json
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
from src.environments.room_navigation import ROOMS
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.text_prediction import TextPredictionEnv

LEADING_WM_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "checkpoints", "leading_wm.pt")


def build_empty_wm():
    return TokenGraphWorldModel(node_dim=32, max_window_nodes=64)


def build_partial_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def build_full_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "converse", "writing"],
        ["go_home", "go_game", "go_reading", "go_converse"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])
    return wm


def build_enriched_wm(checkpoint_path):
    result = load_checkpoint(checkpoint_path)
    return result["wm"]


def load_leading_wm():
    if not os.path.exists(LEADING_WM_PATH):
        return None
    state = torch.load(LEADING_WM_PATH, weights_only=False, map_location="cpu")
    cfg = state["wm_config"]
    wm = TokenGraphWorldModel(
        node_dim=cfg["node_dim"],
        max_window_nodes=cfg["max_window_nodes"],
    )
    wm.load_state_dict(state["world_model"])
    return wm


def eval_benchmark(wm, an, env, eval_eps):
    correct = total = 0
    for _ in range(eval_eps):
        env.reset(); wm.reset_memory(); done = False
        ctx_tokens = env.get_initial_context()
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
            # Only count content selections, not control/query steps
            if "content_selected" not in info and ("control" in info or "query" in info):
                continue
            total += 1
            if info.get("correct"):
                correct += 1
            if info.get("new_question"):
                new_ctx = env.get_initial_context()
                wm.clear_context_activation()
                wm.activate_context(new_ctx)
    return correct / max(total, 1)


def main(args):
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print(f"Train first: python3 -u scripts/train_leading_model.py --eps 200")
        sys.exit(1)

    # Load AN from checkpoint (weights fixed for all levels)
    result = load_checkpoint(ckpt_path)
    an = result["an"]
    meta = result.get("metadata", {})

    print(f"AN loaded from {ckpt_path}", flush=True)
    if meta:
        print(f"  Trained: {meta.get('eps_per_domain', '?')} eps/domain, "
              f"{meta.get('num_domains', '?')} domains", flush=True)

    # Build WM at each knowledge level
    random.seed(42)
    wm_levels = [
        ("Empty", build_empty_wm()),
        ("Partial", build_partial_wm()),
        ("Full", build_full_wm()),
        ("Enriched", build_enriched_wm(ckpt_path)),
    ]

    # Add leading WM if it exists
    leading_wm = load_leading_wm()
    if leading_wm:
        wm_levels.append(("Leading", leading_wm))
    else:
        print(f"  (No leading WM at {LEADING_WM_PATH} — "
              f"run scripts/build_leading_wm.py to create)", flush=True)

    print(f"\n  WM Knowledge Levels:", flush=True)
    for name, wm in wm_levels:
        diag = wm.get_diagnostics()
        print(f"    {name:<10} {diag['total_nodes']:>5} nodes, "
              f"{diag['total_edges']:>7} edges", flush=True)

    # Benchmarks
    benchmarks = [
        ("FactsQA", lambda: FactsQAEnv(difficulty=3)),
        ("TokenMath", lambda: TokenMathEnv()),
        ("Category", lambda: CategoryMembershipEnv()),
        ("Sequence", lambda: SequenceCompletionEnv()),
        ("Calibration", lambda: ConfidenceCalibrationEnv()),
        ("GapDetect", lambda: GapDetectionEnv()),
        ("TextPred", lambda: TextPredictionEnv()),
    ]

    level_names = [name for name, _ in wm_levels]
    top_level = level_names[-1]  # Leading if available, else Enriched

    # Run all combinations
    results = {}
    print(f"\nEvaluating {len(benchmarks)} benchmarks x {len(wm_levels)} WM levels "
          f"x {args.eval} eps each...\n", flush=True)

    header = f"  {'Benchmark':<14}"
    for level_name in level_names:
        header += f" {level_name:>10}"
    header += f" {'Delta':>8}"
    print(header)
    print(f"  {'─' * (14 + 11 * len(level_names) + 9)}")

    for bench_name, env_fn in benchmarks:
        results[bench_name] = {}
        row = f"  {bench_name:<14}"

        for level_name, wm in wm_levels:
            env = env_fn()
            if hasattr(env, 'set_tools'):
                env.set_tools(wm, an=an)
            acc = eval_benchmark(wm, an, env, args.eval)
            results[bench_name][level_name] = acc
            row += f" {acc:>9.1%}"

        delta = results[bench_name][top_level] - results[bench_name]["Empty"]
        row += f" {delta:>+7.1%}"
        print(row, flush=True)

    # ── Detailed Breakdown ──
    print(f"\n{'═' * 75}")
    print(f"  CONTINUAL LEARNING SCORE — DETAILED BREAKDOWN")
    print(f"{'═' * 75}")

    # 1. AN Minimum Competency (Empty WM)
    empty_scores = [results[b]["Empty"] for b in results]
    mean_empty = sum(empty_scores) / len(empty_scores)
    random_baseline = 0.2  # 5-way choice

    print(f"\n  1. AN MINIMUM COMPETENCY (Empty WM — no knowledge)")
    print(f"     Mean accuracy: {mean_empty:.1%}  (random baseline: {random_baseline:.0%})")
    print(f"     Per-domain:")
    for bench_name in results:
        acc = results[bench_name]["Empty"]
        above = acc - random_baseline
        status = "above random" if above > 0.05 else "at random"
        print(f"       {bench_name:<14} {acc:>6.1%}  ({status})")

    min_competency_domains = sum(1 for b in results
                                  if results[b]["Empty"] > random_baseline + 0.05)
    print(f"     Domains with AN competency: {min_competency_domains}/{len(results)}")

    # 2. WM-Driven Growth (per-tier)
    print(f"\n  2. WM-DRIVEN GROWTH (per-tier lift, mean across domains)")
    for i in range(1, len(level_names)):
        prev = level_names[i - 1]
        curr = level_names[i]
        lifts = []
        for bench_name in results:
            lift = results[bench_name][curr] - results[bench_name][prev]
            lifts.append(lift)
        mean_lift = sum(lifts) / len(lifts)
        improving = sum(1 for l in lifts if l > 0.02)
        bar = "#" * max(0, int(mean_lift * 100))
        print(f"     {prev:>10} → {curr:<10} {mean_lift:>+6.1%}  "
              f"({improving}/{len(lifts)} domains improved)  {bar}")

    # 3. Per-Domain CL Profile
    print(f"\n  3. PER-DOMAIN CONTINUAL LEARNING PROFILE")
    print(f"     {'Domain':<14} {'Empty':>7} {'→':>2} {top_level:>10} "
          f"{'Delta':>8} {'CL Status'}")
    print(f"     {'─' * 60}")

    cl_achieved = 0
    for bench_name in results:
        empty = results[bench_name]["Empty"]
        top = results[bench_name][top_level]
        delta = top - empty

        # CL status: does WM growth help this domain?
        if delta > 0.5:
            status = "STRONG CL"
            cl_achieved += 1
        elif delta > 0.2:
            status = "MODERATE CL"
            cl_achieved += 1
        elif delta > 0.05:
            status = "WEAK CL"
            cl_achieved += 1
        elif delta > -0.05:
            status = "NO EFFECT"
        else:
            status = "NEGATIVE"

        print(f"     {bench_name:<14} {empty:>6.1%}  →  {top:>6.1%}  "
              f"{delta:>+7.1%}  {status}")

    # 4. Overall CLS
    all_deltas = [results[b][top_level] - results[b]["Empty"] for b in results]
    mean_delta = sum(all_deltas) / len(all_deltas)
    cls_score = mean_delta * 100

    # Top-level scores
    top_scores = [results[b][top_level] for b in results]
    mean_top = sum(top_scores) / len(top_scores)
    domains_above_50 = sum(1 for s in top_scores if s > 0.5)

    print(f"\n  4. OVERALL")
    print(f"     CLS = {cls_score:+.1f} pp  (mean delta empty → {top_level.lower()})")
    print(f"     Mean {top_level.lower()} accuracy: {mean_top:.1%}")
    print(f"     Domains with CL benefit: {cl_achieved}/{len(results)}")
    print(f"     Domains above 50% at {top_level.lower()}: {domains_above_50}/{len(results)}")

    # 5. Continual Learning Assessment
    print(f"\n  5. CONTINUAL LEARNING ASSESSMENT")
    an_ready = mean_empty > random_baseline + 0.02
    wm_helps = cl_achieved >= len(results) // 2
    goal_met = an_ready and wm_helps and domains_above_50 >= len(results) - 1

    print(f"     AN minimum competency:    {'YES' if an_ready else 'NO'} "
          f"(mean {mean_empty:.1%} vs {random_baseline:.0%} random)")
    print(f"     WM growth helps majority: {'YES' if wm_helps else 'NO'} "
          f"({cl_achieved}/{len(results)} domains benefit)")
    print(f"     High capability reached:  {'YES' if domains_above_50 >= len(results) - 1 else 'NO'} "
          f"({domains_above_50}/{len(results)} domains above 50%)")
    if goal_met:
        print(f"     >>> CONTINUAL LEARNING AGENT ACHIEVED <<<")
    else:
        blockers = []
        if not an_ready:
            blockers.append("AN needs more diverse training for base competency")
        if not wm_helps:
            low_cl = [b for b in results
                      if results[b][top_level] - results[b]["Empty"] <= 0.05]
            blockers.append(f"WM growth doesn't help: {', '.join(low_cl)}")
        if domains_above_50 < len(results) - 1:
            low = [b for b in results if results[b][top_level] <= 0.5]
            blockers.append(f"Domains below 50%: {', '.join(low)}")
        for blocker in blockers:
            print(f"     BLOCKER: {blocker}")

    print(f"{'═' * 75}")

    # Save results
    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": ckpt_path,
        "eval_eps": args.eval,
        "cls_score": round(cls_score, 2),
        "mean_delta": round(mean_delta, 4),
        "mean_empty": round(mean_empty, 4),
        "mean_top": round(mean_top, 4),
        "top_level": top_level,
        "cl_domains": cl_achieved,
        "total_domains": len(results),
        "wm_sizes": {name: wm.get_diagnostics()["total_nodes"]
                     for name, wm in wm_levels},
        "results": {bench: {level: round(acc, 4)
                           for level, acc in levels.items()}
                   for bench, levels in results.items()},
    }

    history_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "experiments", "cls_history.json")
    history = []
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            try:
                history = json.load(f)
            except json.JSONDecodeError:
                history = []
    history.append(output)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  Results saved to experiments/cls_history.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leading_model.pt")
    parser.add_argument("--eval", type=int, default=50,
                        help="Eval episodes per benchmark per WM level")
    args = parser.parse_args()
    main(args)
