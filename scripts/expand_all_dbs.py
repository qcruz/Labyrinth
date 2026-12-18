#!/usr/bin/env python3
"""
Expand all question databases with new data.

1. Merge WikiComp questions into GenTrain and TextProd DBs
2. Generate new math questions at all levels
3. Fetch new Wikipedia passages for GenTrain
4. Fetch Simple English Wikipedia for shorter/cleaner passages

Usage:
  python3 scripts/expand_all_dbs.py              # All steps
  python3 scripts/expand_all_dbs.py --no-fetch   # Skip web fetches
  python3 scripts/expand_all_dbs.py --status      # Just show DB stats
"""

import argparse
import hashlib
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.request
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generators.gentrain_db import GenTrainDB
from src.data_generators.textprod_db import TextProdDB
from src.data_generators.math_db import MathDB, generate_all_questions
from src.data_generators.wikicomp_db import WikiCompDB

# SSL setup for macOS
try:
    _SSL_CTX = ssl.create_default_context()
except Exception:
    _SSL_CTX = ssl._create_unverified_context()
try:
    urllib.request.urlopen("https://en.wikipedia.org", timeout=5, context=_SSL_CTX)
except Exception:
    _SSL_CTX = ssl._create_unverified_context()


def _make_id(prefix: str, content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:10]
    return f"{prefix}_{h}"


# ---------------------------------------------------------------------------
# Step 1: Merge WikiComp → GenTrain + TextProd
# ---------------------------------------------------------------------------

def merge_wikicomp():
    """Convert WikiComp questions to GenTrain format and import into both DBs."""
    wc = WikiCompDB()
    wc.load()
    gt = GenTrainDB()
    gt.load()
    tp = TextProdDB()
    tp.load()

    gt_ids = {q.get("id") for q in gt.questions}
    tp_ids = {q.get("id") for q in tp.questions}

    # Count existing answers in TextProd for dedup
    tp_answer_counts: dict[str, int] = {}
    for q in tp.questions:
        ans = " ".join(q.get("masked_tokens", []))
        tp_answer_counts[ans] = tp_answer_counts.get(ans, 0) + 1

    gt_added = 0
    tp_added = 0

    for wq in wc.questions:
        if wq.get("retired"):
            continue

        correct = wq.get("correct", "")
        ctx = wq.get("context_tokens", [])
        if not correct or not ctx:
            continue

        # Build GenTrain-format question
        # WikiComp format: context has gap marked with "?", correct is the answer token
        new_id = _make_id("wc", " ".join(ctx) + "|" + correct)

        gt_question = {
            "id": new_id,
            "passage_id": "wikicomp_merge",
            "context_tokens": list(ctx),
            "masked_tokens": [correct],
            "distractors": list(wq.get("distractors", [])),
            "mask_len": 1,
            "domain_tags": ["corpus"],
            "wm_cluster": None,
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "created_at": int(time.time()),
            "retired": False,
        }

        # Add to GenTrain
        if new_id not in gt_ids:
            gt.questions.append(gt_question)
            gt_ids.add(new_id)
            gt_added += 1

        # Add to TextProd (with dedup cap)
        ans = correct
        if new_id not in tp_ids and tp_answer_counts.get(ans, 0) < 3:
            tp.questions.append({
                "id": new_id,
                "context_tokens": list(ctx),
                "masked_tokens": [correct],
                "mask_len": 1,
                "domain_tags": ["corpus"],
                "difficulty_tier": 1,
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "retired": False,
            })
            tp_ids.add(new_id)
            tp_answer_counts[ans] = tp_answer_counts.get(ans, 0) + 1
            tp_added += 1

    if gt_added:
        gt.save()
    if tp_added:
        tp.save()

    print(f"WikiComp merge: {gt_added} → GenTrain, {tp_added} → TextProd")
    return gt_added, tp_added


# ---------------------------------------------------------------------------
# Step 2: Expand Math DB
# ---------------------------------------------------------------------------

def expand_math():
    """Generate new math questions and backfill into the DB."""
    mb = MathDB()
    mb.load()
    before = len(mb.active_questions())

    added = mb.backfill()

    after = len(mb.active_questions())
    print(f"Math DB: {before} → {after} active (+{added} new)")
    return added


# ---------------------------------------------------------------------------
# Step 3: Fetch Wikipedia passages
# ---------------------------------------------------------------------------

TOPIC_SEEDS = [
    "mathematics", "physics", "chemistry", "biology", "astronomy",
    "history", "geography", "philosophy", "psychology", "economics",
    "literature", "music", "art", "computer science", "medicine",
    "ecology", "geology", "linguistics", "law", "technology",
    "ocean", "climate", "evolution", "genetics", "democracy",
    "agriculture", "nutrition", "architecture", "transportation",
    "education", "language", "culture", "trade", "energy",
    "water", "weather", "volcano", "earthquake", "planet",
    "animal", "plant", "insect", "fish", "bird",
    "iron", "gold", "carbon", "oxygen", "hydrogen",
]


def fetch_wikipedia_passages(count: int = 100) -> list[dict]:
    """Fetch passages from Wikipedia API."""
    passages = []

    # Random articles
    for _ in range(count // 2):
        try:
            url = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
            req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
            with urllib.request.urlopen(req, timeout=10, context=_SSL_CTX) as resp:
                data = json.loads(resp.read().decode())
            text = data.get("extract", "")
            if len(text.split()) >= 15:
                tokens = _clean_text(text)
                if len(tokens) >= 15:
                    passages.append({
                        "source": "wikipedia",
                        "topic": data.get("title", ""),
                        "tokens": tokens[:200],
                        "text": " ".join(tokens[:200]),
                        "fetched_at": int(time.time()),
                    })
        except Exception:
            continue
        time.sleep(0.3)

    # Topic-targeted articles
    topics = random.sample(TOPIC_SEEDS, min(count // 2, len(TOPIC_SEEDS)))
    for topic in topics:
        try:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.request.quote(topic)}"
            req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
            with urllib.request.urlopen(req, timeout=10, context=_SSL_CTX) as resp:
                data = json.loads(resp.read().decode())
            text = data.get("extract", "")
            if len(text.split()) >= 15:
                tokens = _clean_text(text)
                if len(tokens) >= 15:
                    passages.append({
                        "source": "wikipedia",
                        "topic": topic,
                        "tokens": tokens[:200],
                        "text": " ".join(tokens[:200]),
                        "fetched_at": int(time.time()),
                    })
        except Exception:
            continue
        time.sleep(0.3)

    return passages


def fetch_simple_wikipedia(count: int = 50) -> list[dict]:
    """Fetch passages from Simple English Wikipedia for shorter/cleaner text."""
    passages = []

    for _ in range(count):
        try:
            url = "https://simple.wikipedia.org/api/rest_v1/page/random/summary"
            req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
            with urllib.request.urlopen(req, timeout=10, context=_SSL_CTX) as resp:
                data = json.loads(resp.read().decode())
            text = data.get("extract", "")
            if len(text.split()) >= 10:
                tokens = _clean_text(text)
                if len(tokens) >= 10:
                    passages.append({
                        "source": "simple_wikipedia",
                        "topic": data.get("title", ""),
                        "tokens": tokens[:150],
                        "text": " ".join(tokens[:150]),
                        "fetched_at": int(time.time()),
                    })
        except Exception:
            continue
        time.sleep(0.3)

    return passages


def _clean_text(text: str) -> list[str]:
    """Clean text into tokens."""
    text = re.sub(r'\([^)]*\)', '', text)  # Remove parentheticals
    text = re.sub(r'\[[^\]]*\]', '', text)  # Remove brackets
    text = text.lower()
    tokens = text.split()
    # Keep only alphanumeric tokens and common punctuation
    clean = []
    for t in tokens:
        t = t.strip('",;:!()[]{}')
        if t and (t.isalnum() or t in {'.', ',', '-', "'"}):
            clean.append(t)
    return clean


def sample_corpus_passages(count: int = 200) -> list[dict]:
    """Sample passages from the text corpus (book library sequences)."""
    corpus_path = os.path.join(os.path.dirname(__file__), "..", "data", "text_corpus", "corpus.json")
    if not os.path.exists(corpus_path):
        return []

    with open(corpus_path) as f:
        data = json.load(f)

    sequences = data.get("sequences", [])
    if not sequences:
        return []

    # Sample longer sequences (at least 15 tokens) for better cloze questions
    candidates = [s for s in sequences if isinstance(s, list) and len(s) >= 15]
    if not candidates:
        return []

    sampled = random.sample(candidates, min(count, len(candidates)))
    passages = []
    for tokens in sampled:
        passages.append({
            "source": "book_corpus",
            "topic": "",
            "tokens": tokens[:50],
            "text": " ".join(tokens[:50]),
            "fetched_at": int(time.time()),
        })
    return passages


def add_passages_to_dbs(passages: list[dict]):
    """Add fetched passages to GenTrain DB (which TextProd imports from)."""
    if not passages:
        return 0

    gt = GenTrainDB()
    gt.load()
    added = gt.add_passages(passages)
    if added:
        gt.save()
    print(f"Added {added} new questions from {len(passages)} passages to GenTrain")

    # Also refresh TextProd (re-imports from all source DBs including GenTrain)
    tp = TextProdDB()
    tp.load()
    before = len(tp.questions)
    tp_added = tp.refresh()
    if tp_added:
        tp.save()
        print(f"  → {tp_added} new questions imported to TextProd")

    return added


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def show_status():
    """Show current DB stats."""
    for name, cls in [("GenTrain", GenTrainDB), ("TextProd", TextProdDB),
                      ("Math", MathDB), ("WikiComp", WikiCompDB)]:
        db = cls()
        db.load()
        s = db.summary()
        print(f"{name:12s}: {s['active']:5d} active / {s['total_questions']:5d} total"
              f" / {s['retired']:5d} retired  |  attempts: {s.get('total_attempts', 0)}")


def main():
    parser = argparse.ArgumentParser(description="Expand all question databases")
    parser.add_argument("--no-fetch", action="store_true", help="Skip web fetches")
    parser.add_argument("--status", action="store_true", help="Just show DB stats")
    parser.add_argument("--wiki-count", type=int, default=100, help="Wikipedia passages to fetch")
    parser.add_argument("--simple-count", type=int, default=50, help="Simple Wiki passages to fetch")
    parser.add_argument("--corpus-count", type=int, default=500, help="Book corpus passages to sample")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    print("=== Before ===")
    show_status()
    print()

    # Step 1: Merge WikiComp
    print("--- Step 1: Merge WikiComp → GenTrain + TextProd ---")
    merge_wikicomp()
    print()

    # Step 2: Expand Math
    print("--- Step 2: Expand Math DB ---")
    expand_math()
    print()

    if not args.no_fetch:
        # Step 3: Fetch Wikipedia
        print(f"--- Step 3: Fetch {args.wiki_count} Wikipedia passages ---")
        passages = fetch_wikipedia_passages(args.wiki_count)
        print(f"  Fetched {len(passages)} passages from Wikipedia")

        # Step 4: Fetch Simple Wikipedia
        print(f"--- Step 4: Fetch {args.simple_count} Simple Wikipedia passages ---")
        simple = fetch_simple_wikipedia(args.simple_count)
        print(f"  Fetched {len(simple)} passages from Simple Wikipedia")

        # Add all to DBs
        print("--- Adding web passages to GenTrain + TextProd ---")
        all_passages = passages + simple
        add_passages_to_dbs(all_passages)
    else:
        print("--- Skipping web fetches (--no-fetch) ---")

    # Step 5: Sample from book corpus
    print(f"--- Step 5: Sample {args.corpus_count} passages from book corpus ---")
    corpus_passages = sample_corpus_passages(args.corpus_count)
    if corpus_passages:
        add_passages_to_dbs(corpus_passages)
    else:
        print("  No corpus passages available")

    print()
    print("=== After ===")
    show_status()


if __name__ == "__main__":
    main()
