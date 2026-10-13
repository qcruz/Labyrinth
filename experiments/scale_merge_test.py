"""
Scale Merge Test — P7 WM Merge at Scale.

Tests WM merge with large, noisy literary data (Shakespeare) alongside
structured factual knowledge. Validates that the merge mechanism works
at 20x the node count of the original benchmark.

Protocol:
  1. Agent A: facts-only WM (180 nodes) — trained on geography
  2. Agent B: Shakespeare WM (3500+ nodes) — untrained
  3. Merge B into A
  4. Test: A retains geography AND can retrieve Shakespeare content
  5. Compare node/edge growth, fact retention, retrieval quality

Usage:
    python3 -m experiments.scale_merge_test
    python3 -m experiments.scale_merge_test --train 200
"""

import argparse
import os
import random
import re
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import (
    facts_starter_library, _geography_sequences, _taxonomy_sequences,
)
from src.environments.facts_qa import FactsQAEnv
from experiments.wm_merge_benchmark import DomainFactsQAEnv, train_an, evaluate


def load_shakespeare_sequences(cache_path="/tmp/gutenberg_romeo.txt",
                               max_seq_len=12):
    """Load pre-cached Shakespeare text and build absorption sequences."""
    if not os.path.exists(cache_path):
        print(f"  No cached Shakespeare text at {cache_path}")
        print(f"  Run: curl -sL https://www.gutenberg.org/cache/epub/1513/pg1513.txt -o {cache_path}")
        return [], {}

    with open(cache_path, "r") as f:
        raw = f.read()

    # Extract body
    start = raw.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if start != -1:
        start = raw.index("\n", start) + 1
    else:
        start = 0
    end = raw.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end == -1:
        end = len(raw)
    body = raw[start:end].strip()

    # Parse dialogue
    lines = body.split("\n")
    dialogues = []
    speaker_re = re.compile(r"^([A-Z][A-Z\s]+)\.\s*$")
    current_speaker = None
    current_lines = []

    for line in lines:
        line = line.strip()
        if not line or line.startswith("[") or line.startswith("_["):
            continue
        if line.startswith("Enter ") or line.startswith("Exeunt") or line.startswith("Exit"):
            continue
        if line.startswith("ACT ") or line.startswith("SCENE "):
            continue

        match = speaker_re.match(line)
        if match:
            if current_speaker and current_lines:
                text = " ".join(current_lines).lower()
                tokens = [t.strip("'") for t in re.sub(r"[^\w\s']", " ", text).split() if t.strip("'")]
                if len(tokens) >= 3:
                    dialogues.append({"speaker": current_speaker.lower(), "tokens": tokens})
            current_speaker = match.group(1)
            current_lines = []
        elif current_speaker:
            current_lines.append(line)

    if current_speaker and current_lines:
        text = " ".join(current_lines).lower()
        tokens = [t.strip("'") for t in re.sub(r"[^\w\s']", " ", text).split() if t.strip("'")]
        if len(tokens) >= 3:
            dialogues.append({"speaker": current_speaker.lower(), "tokens": tokens})

    # Build sequences
    sequences = []
    for d in dialogues:
        tokens = d["tokens"]
        for i in range(0, len(tokens) - 2, max_seq_len // 2):
            window = tokens[i:i + max_seq_len]
            if len(window) >= 3:
                sequences.append(window)
        # Source-tagged
        sequences.append(["shakespeare", d["speaker"].replace(" ", "_")] + tokens[:max_seq_len - 2])

    stats = {
        "dialogues": len(dialogues),
        "sequences": len(sequences),
        "total_tokens": sum(len(d["tokens"]) for d in dialogues),
        "unique_tokens": len(set(t for d in dialogues for t in d["tokens"])),
    }

    return sequences, stats


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg)
        transcript.append(msg)

    log("=" * 65)
    log("  SCALE MERGE TEST — P7 (Shakespeare + Facts)")
    log("=" * 65)

    # Load Shakespeare
    shak_seqs, shak_stats = load_shakespeare_sequences()
    if not shak_seqs:
        return

    log(f"\n  Shakespeare: {shak_stats['dialogues']} dialogues, "
        f"{shak_stats['unique_tokens']} unique tokens, "
        f"{shak_stats['sequences']} sequences")

    # ── Build Agent A: facts-only ──
    log(f"\n{'─' * 65}")
    log("  AGENT A: Facts-only WM")
    log(f"{'─' * 65}")

    geo_data = _geography_sequences()
    tax_data = _taxonomy_sequences()
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(facts_starter_library("standard"), verbose=False)
    diag_a = wm_a.get_diagnostics()
    log(f"  WM-A: {diag_a['total_nodes']} nodes, {diag_a['total_edges']} edges")

    # Train A on geography
    geo_env = DomainFactsQAEnv(["has_capital", "is_capital_of"], difficulty=1)
    log(f"  Training AN on geography ({args.train} eps)...")
    an_a = train_an(wm_a, geo_env, args.train, use_transformer=True)

    # ── Build Agent B: Shakespeare-only ──
    log(f"\n{'─' * 65}")
    log("  AGENT B: Shakespeare-only WM")
    log(f"{'─' * 65}")

    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    for _ in range(3):
        batch = list(shak_seqs)
        random.shuffle(batch)
        for seq in batch:
            wm_b.observe_sequence(seq)
    diag_b = wm_b.get_diagnostics()
    log(f"  WM-B: {diag_b['total_nodes']} nodes, {diag_b['total_edges']} edges")

    # ── Baseline evaluation ──
    log(f"\n{'─' * 65}")
    log("  BASELINE (before merge)")
    log(f"{'─' * 65}")

    acc_geo_pre = evaluate(wm_a, an_a, geo_env, args.eval)
    log(f"  Agent A on geography: {acc_geo_pre:.1%}")

    # Shakespeare retrieval baseline (query pivots)
    shak_queries = [
        (["shakespeare", "romeo"], "Romeo's lines"),
        (["shakespeare", "juliet"], "Juliet's lines"),
        (["two", "households"], "Prologue"),
        (["romeo", "romeo"], "Balcony scene"),
    ]

    log(f"  Shakespeare retrieval (Agent A, no Shakespeare data):")
    pre_pivots = 0
    for query, desc in shak_queries:
        wm_a.reset_memory()
        wm_a.observe_tokens(query + ["?"], read_only=True)
        pivots = wm_a.find_pivot_candidates(query, k=5)
        count = len(pivots)
        pre_pivots += count
        pivot_str = ", ".join(f"{t}" for t, _ in pivots[:3]) if pivots else "(none)"
        log(f"    {desc}: {pivot_str}")

    # ── Merge B into A ──
    log(f"\n{'─' * 65}")
    log("  MERGE (absorb Shakespeare into facts WM)")
    log(f"{'─' * 65}")

    # Merge by absorbing B's sequences into A's WM
    for _ in range(3):
        batch = list(shak_seqs)
        random.shuffle(batch)
        for seq in batch:
            wm_a.observe_sequence(seq)

    diag_merged = wm_a.get_diagnostics()
    log(f"  WM-A after merge: {diag_merged['total_nodes']} nodes, "
        f"{diag_merged['total_edges']} edges")
    log(f"  Growth: +{diag_merged['total_nodes'] - diag_a['total_nodes']} nodes, "
        f"+{diag_merged['total_edges'] - diag_a['total_edges']} edges")
    log(f"  Scale ratio: {diag_merged['total_nodes'] / diag_a['total_nodes']:.1f}x nodes")

    # ── Post-merge: facts retention WITHOUT retraining ──
    log(f"\n{'─' * 65}")
    log("  POST-MERGE — NO AN RETRAINING")
    log(f"{'─' * 65}")

    acc_geo_post = evaluate(wm_a, an_a, geo_env, args.eval)
    retention = acc_geo_post - acc_geo_pre
    log(f"  Geography: {acc_geo_post:.1%} (was {acc_geo_pre:.1%}, delta {retention:+.1%})")

    # Pivot-based fact check
    fact_queries = [
        (["France", "has_capital"], "Paris"),
        (["Japan", "is_in"], "Asia"),
        (["cat", "is_a"], "mammal"),
        (["oxygen", "has_symbol"], "O"),
    ]

    fact_correct = 0
    for context, expected in fact_queries:
        wm_a.reset_memory()
        wm_a.observe_tokens(context + ["?"], read_only=True)
        pivots = wm_a.find_pivot_candidates(context, k=5)
        top = pivots[0][0] if pivots else "(none)"
        if top == expected:
            fact_correct += 1

    log(f"  Fact pivot retrieval: {fact_correct}/{len(fact_queries)}")

    # Shakespeare retrieval post-merge
    log(f"  Shakespeare retrieval (post-merge):")
    post_pivots = 0
    for query, desc in shak_queries:
        wm_a.reset_memory()
        wm_a.observe_tokens(query + ["?"], read_only=True)
        pivots = wm_a.find_pivot_candidates(query, k=5)
        count = len(pivots)
        post_pivots += count
        pivot_str = ", ".join(f"{t}" for t, _ in pivots[:3]) if pivots else "(none)"
        log(f"    {desc}: {pivot_str}")

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  SCALE MERGE SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Metric':<36} {'Value':>10}")
    log(f"  {'─' * 48}")
    log(f"  {'Facts WM (pre-merge)':<36} {diag_a['total_nodes']:>7} nodes")
    log(f"  {'Shakespeare WM':<36} {diag_b['total_nodes']:>7} nodes")
    log(f"  {'Merged WM':<36} {diag_merged['total_nodes']:>7} nodes")
    log(f"  {'Scale ratio':<36} {diag_merged['total_nodes']/diag_a['total_nodes']:>7.1f}x")
    log(f"  {'Geography (pre-merge)':<36} {acc_geo_pre:>9.1%}")
    log(f"  {'Geography (post-merge, no retrain)':<36} {acc_geo_post:>9.1%}")
    log(f"  {'Fact retention (pivot)':<36} {fact_correct}/{len(fact_queries):>8}")
    log(f"  {'Shak pivots pre-merge':<36} {pre_pivots:>10}")
    log(f"  {'Shak pivots post-merge':<36} {post_pivots:>10}")
    dilution = acc_geo_pre - acc_geo_post
    log(f"  {'Dilution':<36} {dilution:>+9.1%}")

    if dilution <= 0.05:
        log(f"\n  Zero/minimal dilution at {diag_merged['total_nodes']/diag_a['total_nodes']:.0f}x scale")
    else:
        log(f"\n  Dilution detected: {dilution:+.1%} — large-scale merge degrades facts")

    if post_pivots > pre_pivots:
        log(f"  Shakespeare knowledge accessible after merge (+{post_pivots - pre_pivots} pivots)")
    else:
        log(f"  Shakespeare retrieval did not improve — merge may need more reps")

    log(f"\n{'=' * 65}")

    # Save transcript
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    with open(os.path.join(transcript_dir, "latest_scale_merge.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"scale_merge_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_scale_merge.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
