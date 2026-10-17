"""
Streaming QA Benchmark — Temporal knowledge adaptation evaluation.

Tests whether WM absorption of new knowledge preserves old knowledge.

Protocol:
  1. Start with empty WM (or base WM)
  2. For each period P in chronological order:
     a. Absorb P's articles into WM
     b. Test ALL questions from periods 1..P
     c. Record per-period accuracy
  3. Report:
     - Per-period accuracy after each absorption
     - Backward transfer (does new knowledge hurt old accuracy?)
     - Forward transfer (does old knowledge help on new questions before absorption?)

Usage:
    python3 experiments/streaming_qa_benchmark.py
    python3 experiments/streaming_qa_benchmark.py --checkpoint checkpoints/leading_model.pt
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.training.checkpoint import load_checkpoint
from src.environments.streaming_qa import PERIODS


def evaluate_questions(wm, an, period, n_trials=3):
    """Evaluate all questions from a period, return accuracy."""
    correct = 0
    total = 0

    for q in period["questions"]:
        for _ in range(n_trials):
            context = list(q["context"])
            distractors = q["distractors"][:4]
            options = distractors + [q["answer"]]

            import random
            random.shuffle(options)
            correct_idx = options.index(q["answer"])

            # WM observe + get state
            wm.observe_tokens(context + ["?"], read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                [[opt] for opt in options],
                context_tokens=context)

            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = logits.argmax().item()

            if action == correct_idx:
                correct += 1
            total += 1

    return correct / max(total, 1), correct, total


def run_benchmark(wm, an, verbose=True):
    """Run the full streaming protocol."""
    results = {
        "periods": [],
        "accuracy_matrix": [],  # matrix[absorbed_up_to][question_period]
        "backward_transfer": [],
        "forward_transfer": [],
    }

    if verbose:
        print(f"\nStreaming QA Benchmark — {len(PERIODS)} periods")
        print("=" * 60)

    # Pre-absorption baseline (test all periods before any absorption)
    if verbose:
        print(f"\n--- Baseline (no articles absorbed) ---")
    baseline_row = []
    for period in PERIODS:
        acc, c, t = evaluate_questions(wm, an, period)
        baseline_row.append(acc)
        if verbose:
            print(f"  {period['name']}: {acc:.1%} ({c}/{t})")
    results["accuracy_matrix"].append({"absorbed": "none", "scores": baseline_row})

    # Sequential absorption
    for i, period in enumerate(PERIODS):
        # Absorb this period's articles
        for article in period["articles"]:
            wm.observe_sequence(article)

        period_name = period["name"]
        if verbose:
            print(f"\n--- After absorbing {period_name} ---")

        # Test all periods up to and including current
        row = []
        for j, test_period in enumerate(PERIODS):
            acc, c, t = evaluate_questions(wm, an, test_period)
            row.append(acc)
            marker = ""
            if j == i:
                marker = " ← new"
            elif j < i:
                marker = ""
            else:
                marker = " (future)"
            if verbose:
                print(f"  {test_period['name']}: {acc:.1%} ({c}/{t}){marker}")

        results["accuracy_matrix"].append({"absorbed": period_name, "scores": row})

    # Compute backward transfer
    # BWT = avg accuracy on period P after absorbing all periods - accuracy on P right after absorbing P
    matrix = results["accuracy_matrix"]
    n = len(PERIODS)
    bwt_scores = []
    for p_idx in range(n):
        # Accuracy on period p right after absorbing period p (row p+1)
        acc_at_absorption = matrix[p_idx + 1]["scores"][p_idx]
        # Accuracy on period p after absorbing all (last row)
        acc_final = matrix[-1]["scores"][p_idx]
        bwt = acc_final - acc_at_absorption
        bwt_scores.append(bwt)
    results["backward_transfer"] = bwt_scores
    avg_bwt = sum(bwt_scores) / max(len(bwt_scores), 1)

    # Compute forward transfer
    # FWT = accuracy on period P before absorbing P - baseline accuracy on P
    fwt_scores = []
    for p_idx in range(1, n):
        # Accuracy on period p just before absorbing it (row p, which has p-1 absorbed)
        acc_before = matrix[p_idx]["scores"][p_idx]
        # Baseline accuracy (row 0)
        acc_baseline = matrix[0]["scores"][p_idx]
        fwt = acc_before - acc_baseline
        fwt_scores.append(fwt)
    results["forward_transfer"] = fwt_scores
    avg_fwt = sum(fwt_scores) / max(len(fwt_scores), 1) if fwt_scores else 0.0

    # Final accuracy (all absorbed, all tested)
    final_scores = matrix[-1]["scores"]
    avg_final = sum(final_scores) / len(final_scores)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Final accuracy (all absorbed): {avg_final:.1%}")
        print(f"Backward transfer (BWT): {avg_bwt:+.1%}")
        print(f"  (negative = forgetting, positive = improvement)")
        for i, bwt in enumerate(bwt_scores):
            print(f"    {PERIODS[i]['name']}: {bwt:+.1%}")
        print(f"Forward transfer (FWT): {avg_fwt:+.1%}")
        print(f"  (positive = old knowledge helps new questions)")
        for i, fwt in enumerate(fwt_scores):
            print(f"    {PERIODS[i+1]['name']}: {fwt:+.1%}")

    results["summary"] = {
        "final_accuracy": avg_final,
        "backward_transfer": avg_bwt,
        "forward_transfer": avg_fwt,
        "n_periods": n,
        "n_questions_per_period": len(PERIODS[0]["questions"]),
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (default: build fresh)")
    parser.add_argument("--save", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        result = load_checkpoint(args.checkpoint)
        wm, an = result["wm"], result["an"]
        print(f"WM: {wm.get_diagnostics()['total_nodes']} nodes")
    else:
        print("Building fresh WM + AN (no pre-training)...")
        wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        an = TransformerActionNetwork(
            input_size=wm.compact_output_size(5), num_actions=5,
            hidden_size=64, num_layers=2, num_heads=4,
            context_size=wm.compact_context_size(),
            num_signals=wm.compact_num_signals(),
            component_splits=wm.compact_component_splits())

    start = time.time()
    results = run_benchmark(wm, an, verbose=True)
    elapsed = time.time() - start
    print(f"\nBenchmark completed in {elapsed:.1f}s")

    if args.save:
        with open(args.save, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.save}")


if __name__ == "__main__":
    main()
