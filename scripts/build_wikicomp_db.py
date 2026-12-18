#!/usr/bin/env python3
"""Build the WikiComp question database from corpus text.

Usage:
  python3 scripts/build_wikicomp_db.py              # Build 5000 questions
  python3 scripts/build_wikicomp_db.py --count 10000
  python3 scripts/build_wikicomp_db.py --status      # Show DB stats
  python3 scripts/build_wikicomp_db.py --dump         # Dump all questions with stats
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generators.wikicomp_db import (
    WikiCompDB, generate_questions_from_corpus, CORPUS_PATH
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dump", action="store_true")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild from scratch (discards existing)")
    args = parser.parse_args()

    db = WikiCompDB()
    db.load()

    if args.status:
        s = db.summary()
        print(f"WikiComp DB: {s['active']} active, {s['retired']} retired, "
              f"{s['total_questions']} total")
        print(f"Attempts: {s['total_attempts']}")
        print(f"Tiers: {s['tiers']}")
        return

    if args.dump:
        active = db.active_questions()
        # Sort by success rate (most accurate first)
        def _rate(q):
            if q["attempts"] == 0:
                return 0.5
            return q["correct_count"] / q["attempts"]

        active.sort(key=_rate, reverse=True)
        for i, q in enumerate(active):
            ctx = " ".join(q["context_tokens"])
            opts = [q["correct"]] + q["distractors"]
            rate = _rate(q)
            att = q["attempts"]
            cor = q["correct_count"]
            tier = q.get("difficulty_tier", "?")
            print(f"{i+1:4d}. T{tier} [{cor:3d}/{att:3d} = {rate:5.1%}] "
                  f"ctx({q['context_len']}): {ctx}")
            print(f"      answer: {q['correct']}  |  distractors: {q['distractors']}")
        print(f"\nTotal: {len(active)} active questions")
        return

    # Load corpus
    if not os.path.exists(CORPUS_PATH):
        print(f"Corpus not found: {CORPUS_PATH}")
        return

    from src.tools.text_corpus import load_corpus
    corpus = load_corpus()["sequences"]
    if not corpus:
        print("No database passages available. Keeping the existing questions.")
        return
    print(f"Corpus: {len(corpus)} sequences")

    # Optionally load WM vocab for better gap selection
    wm_vocab = None
    wm_path = "checkpoints/leading_wm.pt"
    if os.path.exists(wm_path):
        try:
            import torch
            from src.world_model.token_graph_world_model import TokenGraphWorldModel
            ckpt = torch.load(wm_path, map_location="cpu", weights_only=False)
            wm = TokenGraphWorldModel()
            wm.load_state_dict(ckpt["world_model"])
            wm_vocab = set(wm.vocab.keys())
            print(f"WM vocab: {len(wm_vocab)} tokens")
        except Exception as e:
            print(f"WM load skipped: {e}")

    if args.rebuild or not db.questions:
        print(f"Generating {args.count} questions...")
        t0 = time.time()
        questions = generate_questions_from_corpus(
            corpus, max_questions=args.count, wm_vocab=wm_vocab)
        dt = time.time() - t0
        db.questions = questions
        db.stats = {"total_attempts": 0, "last_rerank": 0}
        db.save()
        s = db.summary()
        print(f"Built {s['total_questions']} questions in {dt:.1f}s")
        print(f"Tiers: {s['tiers']}")
    else:
        # Add more questions to existing DB
        existing_ids = {q["id"] for q in db.questions}
        print(f"Existing: {len(db.questions)} questions, adding more...")
        t0 = time.time()
        new_qs = generate_questions_from_corpus(
            corpus, max_questions=args.count, wm_vocab=wm_vocab)
        added = 0
        for q in new_qs:
            if q["id"] not in existing_ids:
                db.questions.append(q)
                existing_ids.add(q["id"])
                added += 1
        db.save()
        print(f"Added {added} new questions in {time.time()-t0:.1f}s")
        s = db.summary()
        print(f"Total: {s['total_questions']} ({s['active']} active)")
        print(f"Tiers: {s['tiers']}")


if __name__ == "__main__":
    main()
