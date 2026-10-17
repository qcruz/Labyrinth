"""
Full-Loop Benchmark — End-to-end WM+AN+TextGen pipeline evaluation.

Tests the complete decision cycle: AN retrieves from WM, prompts TextGen,
generates text output, and the output is scored for correctness.

This measures generative accuracy (can the agent produce correct answers
as text?) vs the standard option-selection accuracy (can it pick the right
option from a list?). The gap between these reveals how much capability
is lost in the generation pipeline.

Benchmark domains:
  1. FactsGen — Factual Q&A via text generation (vs FactsQA option-selection)
  2. TextReview — Quality evaluation (accept good / reject bad)
  3. TextProduction — Prompt engineering quality

Usage:
    python3 -u -m experiments.full_loop_benchmark
    python3 -u -m experiments.full_loop_benchmark --eval-eps 50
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
from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import load_corpus, corpus_stats
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators import starter_library
from src.data_generators.text_generator import text_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.facts_gen import FactsGenEnv
from src.environments.text_review import TextReviewEnv
from src.environments.text_production import TextProductionEnv


def score_text_answer(generated_tokens: list[str], expected: str,
                      question_tokens: list[str] = None) -> dict:
    """
    General text answer scoring function.

    Checks multiple levels of correctness:
      - exact: expected token appears in generated output
      - early: expected token in first 3 generated tokens
      - contextual: question tokens appear (shows comprehension)
      - precision: 1 / position of correct answer (earlier = better)

    Returns dict with all scores.
    """
    gen_lower = [t.lower() for t in generated_tokens]
    expected_lower = expected.lower()

    exact = expected_lower in gen_lower
    early = expected_lower in gen_lower[:3] if gen_lower else False

    # Position score: how early does the answer appear?
    position = None
    precision = 0.0
    for i, t in enumerate(gen_lower):
        if t == expected_lower:
            position = i
            precision = 1.0 / (i + 1)
            break

    # Contextual: do question tokens appear (shows comprehension)?
    context_hits = 0
    if question_tokens:
        q_lower = {t.lower() for t in question_tokens}
        context_hits = sum(1 for t in gen_lower if t in q_lower)

    # Diversity
    diversity = len(set(gen_lower)) / max(len(gen_lower), 1)

    return {
        "exact": exact,
        "early": early,
        "position": position,
        "precision": round(precision, 3),
        "context_hits": context_hits,
        "diversity": round(diversity, 3),
        "output_len": len(generated_tokens),
    }


def eval_facts_generation(wm, an, tg, eval_eps=50) -> dict:
    """
    Run FactsGenEnv: AN builds prompt → TextGen generates → check answer.
    Compare to FactsQA (option selection) on same knowledge.
    """
    env = FactsGenEnv(difficulty=3, max_rounds=30)
    env.set_tools(wm, tg)

    total_questions = 0
    answer_found = 0
    answer_early = 0
    total_precision = 0.0
    gen_samples = []

    for ep in range(eval_eps):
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

            if info.get("answer_found") is not None:
                total_questions += 1
                if info["answer_found"]:
                    answer_found += 1
                # Collect sample for detailed scoring
                if info.get("generated") and info.get("expected"):
                    gen_tokens = info["generated"].split()
                    prompt_tokens = info.get("question", "").split()
                    score = score_text_answer(
                        gen_tokens, info["expected"], prompt_tokens)
                    if score["exact"]:
                        total_precision += score["precision"]
                    if score["early"]:
                        answer_early += 1
                    if len(gen_samples) < 10:
                        gen_samples.append({
                            "question": info.get("question", ""),
                            "expected": info["expected"],
                            "generated": info["generated"][:80],
                            "found": info["answer_found"],
                        })

    accuracy = answer_found / max(total_questions, 1)
    early_rate = answer_early / max(total_questions, 1)
    avg_precision = total_precision / max(answer_found, 1)

    return {
        "accuracy": round(accuracy * 100, 1),
        "early_rate": round(early_rate * 100, 1),
        "avg_precision": round(avg_precision, 3),
        "total_questions": total_questions,
        "samples": gen_samples,
    }


def eval_option_baseline(wm, an, eval_eps=50) -> dict:
    """Run FactsQA (option selection) for comparison."""
    env = FactsQAEnv(difficulty=3)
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
            total += 1
            if info.get("correct"):
                correct += 1

    return {
        "accuracy": round(correct / max(total, 1) * 100, 1),
        "total": total,
    }


def eval_text_review(wm, an, tg, eval_eps=30) -> dict:
    """
    Run TextReviewEnv: generate → review → accept/reject.
    Measures: accept rate, regenerate rate, quality of accepted outputs.
    """
    env = TextReviewEnv(max_rounds=30)
    env.set_tools(wm, tg)

    total_accepts = 0
    total_regenerates = 0
    total_topics = 0
    total_quality = 0.0
    correct_decisions = 0
    total_decisions = 0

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

            if info.get("correct") is not None and info.get("phase") == "review":
                total_decisions += 1
                if info["correct"]:
                    correct_decisions += 1

            if info.get("accepted_quality") is not None:
                total_quality += info["accepted_quality"]

        total_accepts += env.accepts
        total_regenerates += env.regenerates
        total_topics += env.topics_completed

    avg_quality = total_quality / max(total_accepts, 1)
    decision_acc = correct_decisions / max(total_decisions, 1)

    return {
        "topics_completed": total_topics,
        "accept_rate": round(total_accepts / max(total_topics, 1) * 100, 1),
        "regenerate_rate": round(total_regenerates /
                                 max(total_accepts + total_regenerates, 1) * 100, 1),
        "avg_accepted_quality": round(avg_quality, 3),
        "decision_accuracy": round(decision_acc * 100, 1),
    }


def eval_text_production(wm, an, tg, eval_eps=30) -> dict:
    """
    Run TextProductionEnv: AN selects prompt tokens → TextGen generates.
    Measures: avg quality, WM coverage, diversity, coherence.
    """
    env = TextProductionEnv(max_rounds=20)
    env.set_tools(wm, tg)

    total_quality = 0.0
    total_coverage = 0.0
    total_diversity = 0.0
    total_coherence = 0.0
    num_generations = 0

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

            if info.get("quality") is not None:
                num_generations += 1
                total_quality += info["quality"]
                total_coverage += info.get("wm_coverage", 0)
                total_diversity += info.get("diversity", 0)
                total_coherence += info.get("bigram_coherence", 0)

    n = max(num_generations, 1)
    return {
        "num_generations": num_generations,
        "avg_quality": round(total_quality / n, 3),
        "avg_wm_coverage": round(total_coverage / n, 3),
        "avg_diversity": round(total_diversity / n, 3),
        "avg_coherence": round(total_coherence / n, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Full-loop benchmark")
    parser.add_argument("--eval-eps", type=int, default=50,
                        help="Evaluation episodes per domain")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/leading_model.pt")
    parser.add_argument("--tag", type=str, default="",
                        help="Tag for this run")
    args = parser.parse_args()

    print("=" * 60)
    print("FULL-LOOP BENCHMARK — WM+AN+TextGen Pipeline")
    print("=" * 60)

    # Load checkpoint
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"\nLoading checkpoint: {ckpt_path}")
    result = load_checkpoint(ckpt_path)
    wm = result["wm"]
    an = result["an"]
    an.eval()
    tg = result.get("textgen")
    print(f"  WM: {len(wm.vocab)} vocab, "
          f"{len(wm._token_pos_sequences)} sequences")
    print(f"  AN: {an.num_actions} actions, {an.d_model}d")

    # Use TextGen from checkpoint if available, otherwise train fresh
    tg_loss = None
    if tg is not None and tg._trained:
        print(f"  TextGen: loaded from checkpoint "
              f"(vocab={len(tg.token_to_id)})")
        tg_loss = 0.0  # already trained
    else:
        print("\nTextGen not in checkpoint — training from corpus...")
        corpus = load_corpus()
        sequences = corpus.get("sequences", [])
        if not sequences:
            print("ERROR: No TextGen corpus found at data/text_corpus/corpus.json")
            sys.exit(1)

        stats = corpus_stats(corpus)
        print(f"  {stats['sequences']} seqs, {stats['total_tokens']} tokens")

        tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
        tg.build_vocab(sequences)
        # Merge WM tokens into TextGen vocab
        for token in wm.vocab:
            if token not in tg.token_to_id:
                tg.token_to_id[token] = len(tg.token_to_id)
        tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}

        tg_epochs = 20
        print(f"  Training TextGen ({tg_epochs} epochs)...")
        t0 = time.time()
        tg_stats = tg.train(sequences, epochs=tg_epochs, lr=1e-3, batch_size=64,
                            max_seq_len=50, verbose=False)
        tg_loss = tg_stats["final_loss"]
        print(f"  TextGen ready: loss={tg_loss:.4f} "
              f"({time.time() - t0:.0f}s)")

    # Run benchmarks
    print(f"\nRunning benchmarks ({args.eval_eps} eps each)...")
    results = {}

    # 1. Option-selection baseline (FactsQA)
    print("\n--- FactsQA (option selection baseline) ---")
    t0 = time.time()
    baseline = eval_option_baseline(wm, an, args.eval_eps)
    print(f"  Accuracy: {baseline['accuracy']}%  ({time.time() - t0:.0f}s)")
    results["facts_option"] = baseline

    # 2. Facts Generation (full loop)
    print("\n--- FactsGen (text generation) ---")
    t0 = time.time()
    facts_gen = eval_facts_generation(wm, an, tg, args.eval_eps)
    print(f"  Answer found: {facts_gen['accuracy']}%")
    print(f"  Answer early (top 3): {facts_gen['early_rate']}%")
    print(f"  Avg precision: {facts_gen['avg_precision']}")
    print(f"  Questions: {facts_gen['total_questions']}  ({time.time() - t0:.0f}s)")
    if facts_gen["samples"]:
        print("  Samples:")
        for s in facts_gen["samples"][:5]:
            found = "OK" if s["found"] else "MISS"
            print(f"    [{found}] {s['question']} -> {s['expected']}")
            print(f"         {s['generated'][:60]}")
    results["facts_gen"] = facts_gen

    # 3. Text Review
    print("\n--- TextReview (accept/reject quality) ---")
    t0 = time.time()
    review = eval_text_review(wm, an, tg, min(args.eval_eps, 30))
    print(f"  Topics completed: {review['topics_completed']}")
    print(f"  Accept rate: {review['accept_rate']}%")
    print(f"  Regenerate rate: {review['regenerate_rate']}%")
    print(f"  Avg accepted quality: {review['avg_accepted_quality']}")
    print(f"  Decision accuracy: {review['decision_accuracy']}%  "
          f"({time.time() - t0:.0f}s)")
    results["text_review"] = review

    # 4. Text Production
    print("\n--- TextProduction (prompt engineering) ---")
    t0 = time.time()
    production = eval_text_production(wm, an, tg, min(args.eval_eps, 30))
    print(f"  Generations: {production['num_generations']}")
    print(f"  Avg quality: {production['avg_quality']}")
    print(f"  WM coverage: {production['avg_wm_coverage']}")
    print(f"  Diversity: {production['avg_diversity']}")
    print(f"  Coherence: {production['avg_coherence']}")
    print(f"  ({time.time() - t0:.0f}s)")
    results["text_production"] = production

    # Summary
    print("\n" + "=" * 60)
    print("FULL-LOOP SUMMARY")
    print("=" * 60)
    gap = baseline["accuracy"] - facts_gen["accuracy"]
    print(f"  Option selection (FactsQA):  {baseline['accuracy']}%")
    print(f"  Text generation (FactsGen):  {facts_gen['accuracy']}%")
    print(f"  Generation gap:              {gap:+.1f} pp")
    print(f"  Review decision accuracy:    {review['decision_accuracy']}%")
    print(f"  Production quality:          {production['avg_quality']}")
    print()

    # Save results
    run = {
        "timestamp": datetime.now().isoformat(),
        "tag": args.tag,
        "eval_eps": args.eval_eps,
        "textgen_loss": round(tg_loss, 4) if tg_loss else "from_checkpoint",
        "textgen_vocab": len(tg.token_to_id),
        "wm_vocab": len(wm.vocab),
        "results": results,
    }

    history_path = "experiments/full_loop_history.json"
    history = []
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
    history.append(run)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Results saved to {history_path}")


if __name__ == "__main__":
    main()
