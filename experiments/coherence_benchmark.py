"""
Coherence Benchmark — Does the WM's structural quality improve?

Measures how well the WM captures natural language structure:
  1. Bigram coherence: fraction of adjacent word pairs with WM edges
  2. Positional order: fraction of pairs in correct positional order
  3. Coverage: fraction of sentence tokens in WM vocab
  4. Sentence discrimination: can the WM distinguish real sentences
     from scrambled versions?

Run before and after absorption/focus sessions to measure
structural improvement.

Usage:
    python3 -m experiments.coherence_benchmark
    python3 -m experiments.coherence_benchmark --natural
"""

import argparse
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.natural_text_generator import natural_starter_library


# Test sentences — well-formed natural language
TEST_SENTENCES = [
    ["the", "capital", "of", "France", "is", "Paris"],
    ["Japan", "is", "a", "country", "in", "Asia"],
    ["a", "dog", "is", "a", "mammal"],
    ["hydrogen", "is", "a", "gas", "with", "symbol", "H"],
    ["Tuesday", "comes", "after", "Monday"],
    ["iron", "is", "a", "solid", "metal"],
    ["an", "eagle", "is", "a", "bird"],
    ["Germany", "is", "in", "Europe"],
    ["oxygen", "has", "atomic", "number", "8"],
    ["a", "snake", "is", "a", "reptile"],
    ["the", "capital", "of", "Brazil", "is", "Brasilia"],
    ["gold", "has", "the", "symbol", "Au"],
    ["carbon", "is", "a", "solid", "element"],
    ["Thursday", "comes", "after", "Wednesday"],
    ["India", "is", "a", "country", "in", "Asia"],
]

# Novel sentences — correct structure but about things the WM may not know
NOVEL_SENTENCES = [
    ["the", "capital", "of", "Chile", "is", "Santiago"],
    ["a", "whale", "is", "a", "mammal"],
    ["mercury", "is", "a", "liquid", "metal"],
    ["Saturday", "comes", "after", "Friday"],
    ["Peru", "is", "a", "country", "in", "South_America"],
]


def scramble(tokens: list[str]) -> list[str]:
    """Randomly scramble a sentence."""
    shuffled = list(tokens)
    random.shuffle(shuffled)
    return shuffled


def run_benchmark(wm, label: str = ""):
    """Run coherence benchmark on a WM and return scores."""
    results = {
        "bigram_avg": 0.0,
        "order_avg": 0.0,
        "coverage_avg": 0.0,
        "discrimination": 0.0,
    }

    # Coherence on test sentences
    bigram_scores = []
    order_scores = []
    coverage_scores = []

    for sent in TEST_SENTENCES:
        sc = wm.score_sequence_coherence(sent)
        bigram_scores.append(sc["bigram_score"])
        order_scores.append(sc["order_score"])
        coverage_scores.append(sc["coverage"])

    results["bigram_avg"] = sum(bigram_scores) / len(bigram_scores)
    results["order_avg"] = sum(order_scores) / len(order_scores)
    results["coverage_avg"] = sum(coverage_scores) / len(coverage_scores)

    # Discrimination: can WM tell real from scrambled?
    correct = 0
    total = 0
    for sent in TEST_SENTENCES:
        real_sc = wm.score_sequence_coherence(sent)
        scram_sc = wm.score_sequence_coherence(scramble(sent))

        # Real should score higher on bigram + order
        real_total = real_sc["bigram_score"] + real_sc["order_score"]
        scram_total = scram_sc["bigram_score"] + scram_sc["order_score"]

        if real_total > scram_total:
            correct += 1
        elif real_total == scram_total:
            correct += 0.5  # tie = partial credit
        total += 1

    results["discrimination"] = correct / max(total, 1)

    # Novel sentence coherence (structural transfer)
    novel_bigram = []
    novel_coverage = []
    for sent in NOVEL_SENTENCES:
        sc = wm.score_sequence_coherence(sent)
        novel_bigram.append(sc["bigram_score"])
        novel_coverage.append(sc["coverage"])

    results["novel_bigram"] = sum(novel_bigram) / max(len(novel_bigram), 1)
    results["novel_coverage"] = sum(novel_coverage) / max(len(novel_coverage), 1)

    return results


def print_results(results: dict, label: str = ""):
    """Pretty-print benchmark results."""
    if label:
        print(f"\n  {label}")
    print(f"    Bigram coherence:  {results['bigram_avg']:.1%}")
    print(f"    Positional order:  {results['order_avg']:.1%}")
    print(f"    Token coverage:    {results['coverage_avg']:.1%}")
    print(f"    Discrimination:    {results['discrimination']:.1%}")
    print(f"    Novel bigram:      {results['novel_bigram']:.1%}")
    print(f"    Novel coverage:    {results['novel_coverage']:.1%}")


def main(args):
    print("=" * 55)
    print("  COHERENCE BENCHMARK")
    print("=" * 55)

    random.seed(args.seed)

    # ── Condition 1: No teaching (empty WM) ──
    wm_empty = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    r_empty = run_benchmark(wm_empty)
    print_results(r_empty, "Empty WM (no teaching)")

    # ── Condition 2: Triple teaching ──
    wm_triple = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_triple.pre_teach(facts_starter_library("standard"), verbose=False)
    dt = wm_triple.get_diagnostics()
    r_triple = run_benchmark(wm_triple)
    print_results(r_triple, f"Triple teaching ({dt['total_nodes']} nodes)")

    # ── Condition 3: Natural text teaching ──
    wm_natural = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_natural.pre_teach(natural_starter_library("standard"), verbose=False)
    dn = wm_natural.get_diagnostics()
    r_natural = run_benchmark(wm_natural)
    print_results(r_natural, f"Natural text teaching ({dn['total_nodes']} nodes)")

    # ── Condition 4: Both ──
    wm_both = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_both.pre_teach(facts_starter_library("standard"), verbose=False)
    wm_both.pre_teach(natural_starter_library("standard"), verbose=False)
    db = wm_both.get_diagnostics()
    r_both = run_benchmark(wm_both)
    print_results(r_both, f"Triple + Natural ({db['total_nodes']} nodes)")

    # ── Summary ──
    print(f"\n" + "=" * 55)
    print("  COMPARISON")
    print("=" * 55)
    print(f"\n  {'Condition':<25} {'Bigram':>7} {'Order':>7} {'Cover':>7} {'Discr':>7}")
    print(f"  {'─' * 55}")
    for label, r in [
        ("Empty", r_empty),
        ("Triples", r_triple),
        ("Natural", r_natural),
        ("Both", r_both),
    ]:
        print(f"  {label:<25} {r['bigram_avg']:>6.0%} {r['order_avg']:>6.0%} "
              f"{r['coverage_avg']:>6.0%} {r['discrimination']:>6.0%}")
    print(f"  {'─' * 55}")

    improvement = r_natural["discrimination"] - r_triple["discrimination"]
    print(f"\n  Natural vs Triple discrimination: {improvement:+.0%}")

    if r_natural["bigram_avg"] > r_triple["bigram_avg"]:
        print(f"  Natural text produces better bigram coherence")
    if r_natural["discrimination"] > r_triple["discrimination"]:
        print(f"  Natural text produces better sentence discrimination")

    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coherence Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
