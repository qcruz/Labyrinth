"""
Agent Distillation Test — P7 Knowledge Extraction from Agent Outputs.

Tests whether Summertalk can extract knowledge from another agent's outputs
(not direct WM merge). Compares three transfer methods:

  A) No transfer (baseline) — Agent A has no access to B's knowledge
  B) Direct WM merge — Gold standard, absorb B's WM sequences directly
  C) Output distillation — A observes B's generated answers as sequences

Protocol:
  1. Agent A: geography-only WM + trained AN
  2. Agent B: science-only WM + trained AN
  3. Generate B's outputs: query B on science questions, collect answers
  4. A absorbs B's output sequences via observe_sequence()
  5. Test: can A now answer science questions?

Usage:
    python3 -m experiments.agent_distillation_test
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import (
    facts_starter_library, _geography_sequences, _science_sequences,
    _taxonomy_sequences, CAPITALS, ELEMENTS, CATEGORIES,
)
from src.environments.facts_qa import FactsQAEnv
from experiments.wm_merge_benchmark import DomainFactsQAEnv, train_an, evaluate


def generate_agent_outputs(wm, an, env, num_queries: int = 50) -> list[list[str]]:
    """Query an agent and collect its answer sequences.

    Returns list of [context + chosen_answer] sequences — what the agent
    would "say" in response to questions.
    """
    outputs = []
    for _ in range(num_queries):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            context = env.get_context_tokens()
            options = env.get_option_tokens()
            state = wm.get_compact_state_tensor(
                options, context_tokens=context)
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            # Capture the agent's answer as a sequence
            if action < len(options):
                answer_seq = context + options[action]
                outputs.append(answer_seq)
            _, _, done, info = env.step(action)
    return outputs


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  AGENT DISTILLATION TEST — P7")
    log("  Can A learn from B's outputs (not B's WM)?")
    log("=" * 65)

    # ── Build Agent A: geography only ──
    log(f"\n{'─' * 65}")
    log("  AGENT A: Geography specialist")
    log(f"{'─' * 65}")

    geo_seqs = _geography_sequences()
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(geo_seqs * 3, verbose=False)
    diag_a = wm_a.get_diagnostics()
    log(f"  WM-A: {diag_a['total_nodes']} nodes, {diag_a['total_edges']} edges")

    geo_env = DomainFactsQAEnv(["has_capital", "is_capital_of"], difficulty=1)
    log(f"  Training A on geography ({args.train} eps)...")
    an_a = train_an(wm_a, geo_env, args.train, use_transformer=True)

    # ── Build Agent B: science only ──
    log(f"\n{'─' * 65}")
    log("  AGENT B: Science specialist")
    log(f"{'─' * 65}")

    sci_seqs = _science_sequences() + _taxonomy_sequences()
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_b.pre_teach(sci_seqs * 3, verbose=False)
    diag_b = wm_b.get_diagnostics()
    log(f"  WM-B: {diag_b['total_nodes']} nodes, {diag_b['total_edges']} edges")

    sci_env = DomainFactsQAEnv(["has_symbol", "is_a"], difficulty=2)
    log(f"  Training B on science ({args.train} eps)...")
    an_b = train_an(wm_b, sci_env, args.train, use_transformer=True)

    # ── Baseline: A on science (no transfer) ──
    log(f"\n{'─' * 65}")
    log("  CONDITION A: No transfer (baseline)")
    log(f"{'─' * 65}")

    acc_geo_base = evaluate(wm_a, an_a, geo_env, args.eval)
    acc_sci_base = evaluate(wm_a, an_a, sci_env, args.eval)
    log(f"  A on geography: {acc_geo_base:.1%}")
    log(f"  A on science:   {acc_sci_base:.1%} (no science knowledge)")

    # Also check B's performance
    acc_b_sci = evaluate(wm_b, an_b, sci_env, args.eval)
    log(f"  B on science:   {acc_b_sci:.1%} (specialist)")

    # ── Generate B's outputs ──
    log(f"\n{'─' * 65}")
    log("  Generating Agent B's outputs...")
    log(f"{'─' * 65}")

    b_outputs = generate_agent_outputs(wm_b, an_b, sci_env, num_queries=100)
    log(f"  Generated {len(b_outputs)} answer sequences from B")
    # Show a few examples
    for seq in b_outputs[:3]:
        log(f"    {' '.join(seq)}")

    # ── Condition B: Direct WM merge ──
    log(f"\n{'─' * 65}")
    log("  CONDITION B: Direct WM merge")
    log(f"{'─' * 65}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_merge = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_merge.pre_teach(geo_seqs * 3, verbose=False)
    # Merge B's teaching data directly
    for seq in sci_seqs * 3:
        wm_merge.observe_sequence(seq)
    diag_merge = wm_merge.get_diagnostics()
    log(f"  WM after merge: {diag_merge['total_nodes']} nodes")

    # Retrain AN on merged WM
    an_merge = train_an(wm_merge, geo_env, args.train, use_transformer=True)
    acc_geo_merge = evaluate(wm_merge, an_merge, geo_env, args.eval)
    acc_sci_merge = evaluate(wm_merge, an_merge, sci_env, args.eval)
    log(f"  Merged A on geography: {acc_geo_merge:.1%}")
    log(f"  Merged A on science:   {acc_sci_merge:.1%}")

    # ── Condition C: Output distillation ──
    log(f"\n{'─' * 65}")
    log("  CONDITION C: Output distillation (absorb B's answers)")
    log(f"{'─' * 65}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_distill = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_distill.pre_teach(geo_seqs * 3, verbose=False)
    # Absorb B's outputs (3x repetition)
    for rep in range(3):
        batch = list(b_outputs)
        random.shuffle(batch)
        for seq in batch:
            wm_distill.observe_sequence(seq)
    diag_distill = wm_distill.get_diagnostics()
    log(f"  WM after distillation: {diag_distill['total_nodes']} nodes")

    # Retrain AN on distilled WM
    an_distill = train_an(wm_distill, geo_env, args.train, use_transformer=True)
    acc_geo_distill = evaluate(wm_distill, an_distill, geo_env, args.eval)
    acc_sci_distill = evaluate(wm_distill, an_distill, sci_env, args.eval)
    log(f"  Distilled A on geography: {acc_geo_distill:.1%}")
    log(f"  Distilled A on science:   {acc_sci_distill:.1%}")

    # ── Condition D: Distillation with more queries ──
    log(f"\n{'─' * 65}")
    log("  CONDITION D: Heavy distillation (200 queries, 5x reps)")
    log(f"{'─' * 65}")

    random.seed(args.seed + 1)
    torch.manual_seed(args.seed + 1)
    b_outputs_heavy = generate_agent_outputs(wm_b, an_b, sci_env, num_queries=200)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_heavy = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_heavy.pre_teach(geo_seqs * 3, verbose=False)
    for rep in range(5):
        batch = list(b_outputs_heavy)
        random.shuffle(batch)
        for seq in batch:
            wm_heavy.observe_sequence(seq)
    diag_heavy = wm_heavy.get_diagnostics()
    log(f"  WM after heavy distillation: {diag_heavy['total_nodes']} nodes")

    an_heavy = train_an(wm_heavy, geo_env, args.train, use_transformer=True)
    acc_geo_heavy = evaluate(wm_heavy, an_heavy, geo_env, args.eval)
    acc_sci_heavy = evaluate(wm_heavy, an_heavy, sci_env, args.eval)
    log(f"  Heavy A on geography: {acc_geo_heavy:.1%}")
    log(f"  Heavy A on science:   {acc_sci_heavy:.1%}")

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  DISTILLATION SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Condition':<28} {'Geography':>10} {'Science':>10} {'Sci Delta':>10}")
    log(f"  {'─' * 60}")
    log(f"  {'No transfer (baseline)':<28} {acc_geo_base:>9.1%} {acc_sci_base:>9.1%} {0:>+9.1%}")
    log(f"  {'Direct WM merge':<28} {acc_geo_merge:>9.1%} {acc_sci_merge:>9.1%} "
        f"{acc_sci_merge-acc_sci_base:>+9.1%}")
    log(f"  {'Distill (100q, 3x)':<28} {acc_geo_distill:>9.1%} {acc_sci_distill:>9.1%} "
        f"{acc_sci_distill-acc_sci_base:>+9.1%}")
    log(f"  {'Distill heavy (200q, 5x)':<28} {acc_geo_heavy:>9.1%} {acc_sci_heavy:>9.1%} "
        f"{acc_sci_heavy-acc_sci_base:>+9.1%}")
    log(f"  {'B specialist (reference)':<28} {'—':>10} {acc_b_sci:>9.1%}")

    # Efficiency ratio
    if acc_sci_merge > acc_sci_base:
        merge_gain = acc_sci_merge - acc_sci_base
        distill_gain = acc_sci_distill - acc_sci_base
        heavy_gain = acc_sci_heavy - acc_sci_base
        log(f"\n  Distillation efficiency (vs merge):")
        log(f"    Standard: {distill_gain/merge_gain:.1%} of merge benefit")
        log(f"    Heavy:    {heavy_gain/merge_gain:.1%} of merge benefit")

    geo_dilution = acc_geo_base - acc_geo_distill
    log(f"\n  Geography dilution from distillation: {geo_dilution:+.1%}")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_distillation.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"distillation_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_distillation.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
