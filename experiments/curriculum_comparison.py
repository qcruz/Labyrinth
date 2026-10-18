"""
Compare curriculum strategies: default vs weighted vs phased vs more-eps.

Trains each variant, benchmarks with leading WM, prints comparison table.

Usage:
    python3 -u experiments/curriculum_comparison.py
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "leading_model.pt")
LEADING_WM = os.path.join(PROJECT_ROOT, "checkpoints", "leading_wm.pt")


def run_training(curriculum, eps, label):
    """Train and return elapsed time."""
    print(f"\n{'='*60}", flush=True)
    print(f"  TRAINING: {label} (curriculum={curriculum}, eps={eps})", flush=True)
    print(f"{'='*60}", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-u", "scripts/train_leading_model.py",
           "--eps", str(eps), "--curriculum", curriculum, "--no-benchmark"]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=False, text=True)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"  WARNING: training exited with code {result.returncode}", flush=True)
    print(f"  Training time: {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)
    return elapsed


def run_benchmark():
    """Run MSI benchmark and return parsed results."""
    import torch
    import torch.nn.functional as F
    from src.world_model.token_graph_world_model import TokenGraphWorldModel
    from src.training.checkpoint import load_checkpoint
    from src.environments.facts_qa import FactsQAEnv
    from src.environments.token_math import TokenMathEnv
    from src.environments.category_membership import CategoryMembershipEnv
    from src.environments.sequence_completion import SequenceCompletionEnv
    from src.environments.confidence_calibration import ConfidenceCalibrationEnv
    from src.environments.gap_detection import GapDetectionEnv
    from src.environments.text_prediction import TextPredictionEnv
    from src.environments.topic_continuation import TopicContinuationEnv

    result = load_checkpoint(CKPT)
    an = result["an"]

    # Build empty WM for baseline
    empty_wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    # Load training WM from checkpoint
    train_wm = result["wm"]

    # Load leading WM
    state = torch.load(LEADING_WM, weights_only=False, map_location="cpu")
    cfg = state["wm_config"]
    lead_wm = TokenGraphWorldModel(
        node_dim=cfg["node_dim"],
        max_window_nodes=cfg["max_window_nodes"],
    )
    lead_wm.load_state_dict(state["world_model"])

    benchmarks = [
        ("FactsQA", lambda: FactsQAEnv(difficulty=3)),
        ("TokenMath", lambda: TokenMathEnv()),
        ("Category", lambda: CategoryMembershipEnv()),
        ("Sequence", lambda: SequenceCompletionEnv()),
        ("Calibration", lambda: ConfidenceCalibrationEnv()),
        ("GapDetect", lambda: GapDetectionEnv()),
        ("TextPred", lambda: TextPredictionEnv()),
        ("TopicCont", lambda: TopicContinuationEnv(difficulty=1)),
    ]

    eval_eps = 30  # fewer eps for speed
    results = {}

    for bench_name, env_fn in benchmarks:
        results[bench_name] = {}
        for wm_label, wm in [("Empty", empty_wm), ("Training", train_wm), ("Leading", lead_wm)]:
            env = env_fn()
            if hasattr(env, 'set_tools'):
                env.set_tools(wm, an=an)
            correct = total = 0
            for _ in range(eval_eps):
                env.reset()
                wm.reset_memory()
                done = False
                while not done:
                    tokens = env.get_problem_tokens()
                    wm.observe_tokens(tokens, read_only=True)
                    ctx_t, opt_t = wm.get_compact_state_structured(
                        env.get_option_tokens(),
                        context_tokens=env.get_context_tokens())
                    with torch.no_grad():
                        logits, _ = an((ctx_t, opt_t))
                        action = F.softmax(logits, dim=-1).argmax().item()
                    obs, reward, done, info = env.step(action)
                    if done:
                        if info.get("correct", False):
                            correct += 1
                        total += 1
            results[bench_name][wm_label] = correct / max(total, 1)

    return results


def main():
    experiments = [
        ("default", "default", 200, "A: Default (200 eps, equal)"),
        ("weighted", "weighted", 200, "B: Weighted (2x weak domains)"),
        ("phased", "phased", 200, "C: Phased (core first, then all)"),
        ("default", "default", 400, "D: More eps (400, equal)"),
    ]

    all_results = {}

    for curriculum, curriculum_arg, eps, label in experiments:
        train_time = run_training(curriculum_arg, eps, label)

        print(f"\n  Benchmarking {label}...", flush=True)
        t0 = time.time()
        bench = run_benchmark()
        bench_time = time.time() - t0
        print(f"  Benchmark time: {bench_time:.0f}s", flush=True)

        all_results[label] = {
            "train_time": round(train_time, 1),
            "bench_time": round(bench_time, 1),
            "results": bench,
        }

    # Print comparison table
    print(f"\n\n{'='*90}", flush=True)
    print(f"  CURRICULUM COMPARISON — {datetime.now().strftime('%Y-%m-%d %H:%M')}", flush=True)
    print(f"{'='*90}", flush=True)

    bench_names = list(next(iter(all_results.values()))["results"].keys())
    labels = list(all_results.keys())

    # Per-benchmark with leading WM
    print(f"\n  LEADING WM ACCURACY:", flush=True)
    header = f"  {'Benchmark':<14}"
    for label in labels:
        short = label.split(":")[0]
        header += f" {short:>10}"
    print(header, flush=True)
    print(f"  {'─' * (14 + 11 * len(labels))}", flush=True)

    for bench in bench_names:
        row = f"  {bench:<14}"
        for label in labels:
            acc = all_results[label]["results"][bench]["Leading"]
            row += f" {acc:>9.1%}"
        print(row, flush=True)

    # Means
    print(f"  {'─' * (14 + 11 * len(labels))}", flush=True)
    row = f"  {'MEAN':<14}"
    for label in labels:
        accs = [all_results[label]["results"][b]["Leading"] for b in bench_names]
        row += f" {sum(accs)/len(accs):>9.1%}"
    print(row, flush=True)

    # Training WM accuracy
    print(f"\n  TRAINING WM ACCURACY:", flush=True)
    header = f"  {'Benchmark':<14}"
    for label in labels:
        short = label.split(":")[0]
        header += f" {short:>10}"
    print(header, flush=True)
    print(f"  {'─' * (14 + 11 * len(labels))}", flush=True)

    for bench in bench_names:
        row = f"  {bench:<14}"
        for label in labels:
            acc = all_results[label]["results"][bench]["Training"]
            row += f" {acc:>9.1%}"
        print(row, flush=True)

    # Training times
    print(f"\n  TIMING:", flush=True)
    for label in labels:
        r = all_results[label]
        print(f"    {label}: train={r['train_time']}s bench={r['bench_time']}s", flush=True)

    # Save to file
    output_path = os.path.join(PROJECT_ROOT, "experiments", "curriculum_comparison.json")
    save_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiments": {}
    }
    for label, data in all_results.items():
        save_data["experiments"][label] = {
            "train_time": data["train_time"],
            "bench_time": data["bench_time"],
            "results": {b: {wm: round(acc, 4) for wm, acc in wms.items()}
                       for b, wms in data["results"].items()},
        }
    with open(output_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Results saved to experiments/curriculum_comparison.json", flush=True)


if __name__ == "__main__":
    main()
