#!/usr/bin/env python3
"""Convert lefttosolve + OpenAI math data into TextProd DB questions.

Takes ~1000 samples, formats as next-token prediction:
  context_tokens = all tokens except last
  answer = last token
  distractors = 4 other final tokens from the pool

Adds directly to data/textprod_db.json.

Usage:
    python3 -u scripts/prep_math_statements.py
    python3 -u scripts/prep_math_statements.py --count 500
"""

import argparse
import hashlib
import json
import os
import random
import re
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LTS_PATH = os.path.join(PROJECT_ROOT, "data", "lefttosolve_raw.json")
OAI_PATH = os.path.join(PROJECT_ROOT, "data", "openai_math_raw.json")
DB_PATH = os.path.join(PROJECT_ROOT, "data", "textprod_db.json")

MIN_TOKENS = 5       # minimum tokens in excerpt to be usable
MAX_TOKENS = 40       # max context length
MIN_ANSWER_LEN = 2    # answer token must be at least 2 chars


def clean_text(text: str) -> str:
    """Clean HTML, LaTeX, and normalize whitespace."""
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove markdown LaTeX: $`...`$ or $...$
    text = re.sub(r'\$`[^`]*`\$', '', text)
    text = re.sub(r'\$[^$]*\$', '', text)
    # Remove markdown bold/italic
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Simple word tokenizer — splits on spaces and punctuation boundaries."""
    # Split on whitespace first
    tokens = []
    for word in text.split():
        # Keep punctuation attached but split long compounds
        if len(word) > 30:
            continue  # skip URLs and garbage
        tokens.append(word)
    return tokens


def make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:12]
    return f"tp_{h}"


def load_lefttosolve() -> list[dict]:
    """Load and filter lefttosolve excerpts."""
    if not os.path.exists(LTS_PATH):
        print(f"  {LTS_PATH} not found, skipping")
        return []
    with open(LTS_PATH) as f:
        data = json.load(f)

    candidates = []
    for item in data.get("items", []):
        excerpt = item.get("excerpt", "").strip()
        if not excerpt:
            continue
        text = clean_text(excerpt)
        tokens = tokenize(text)
        if len(tokens) < MIN_TOKENS:
            continue
        if len(tokens[-1]) < MIN_ANSWER_LEN:
            continue
        candidates.append({
            "tokens": tokens[-MAX_TOKENS:],  # keep last MAX_TOKENS
            "source": "lefttosolve",
            "q_type": "math_statement",
            "fields": item.get("fields", []),
        })
    return candidates


def load_openai_math() -> list[dict]:
    """Load and filter OpenAI math descriptions/abstracts."""
    if not os.path.exists(OAI_PATH):
        print(f"  {OAI_PATH} not found, skipping")
        return []
    with open(OAI_PATH) as f:
        data = json.load(f)

    candidates = []
    for item in data.get("items", []):
        text = item.get("description", "") or item.get("abstract", "")
        if not text:
            continue
        text = clean_text(text)
        tokens = tokenize(text)
        if len(tokens) < MIN_TOKENS:
            continue
        if len(tokens[-1]) < MIN_ANSWER_LEN:
            continue
        candidates.append({
            "tokens": tokens[-MAX_TOKENS:],
            "source": "openai_math",
            "q_type": "math_paper",
            "fields": [],
        })
    return candidates


def build_distractors(answer: str, all_answers: list[str], n: int = 4) -> list[str]:
    """Pick n distractors from the answer pool."""
    pool = [a for a in all_answers if a != answer and len(a) >= MIN_ANSWER_LEN]
    if len(pool) >= n:
        return random.sample(pool, n)
    # Pad with generic
    distractors = list(pool)
    while len(distractors) < n:
        distractors.append(f"wrong_{len(distractors)}")
    return distractors[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000,
                        help="Number of questions to add")
    args = parser.parse_args()

    print("Loading sources...")
    lts = load_lefttosolve()
    oai = load_openai_math()
    print(f"  LeftToSolve candidates: {len(lts)}")
    print(f"  OpenAI Math candidates: {len(oai)}")

    # Combine and sample
    all_candidates = lts + oai
    random.shuffle(all_candidates)
    selected = all_candidates[:args.count]
    print(f"  Selected: {len(selected)}")

    # Collect all final tokens for distractor pool
    all_answers = list(set(c["tokens"][-1] for c in all_candidates))
    print(f"  Unique answer tokens: {len(all_answers)}")

    # Load existing DB
    db_data = {"version": 2, "questions": [], "stats": {"total_attempts": 0}}
    if os.path.exists(DB_PATH):
        try:
            with open(DB_PATH) as f:
                db_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            pass

    existing_ids = {q.get("id") for q in db_data.get("questions", [])}
    added = 0

    for cand in selected:
        tokens = cand["tokens"]
        context = tokens[:-1]
        answer = tokens[-1]

        q_id = make_id(cand["source"] + "_" + " ".join(context) + "|" + answer)
        if q_id in existing_ids:
            continue

        distractors = build_distractors(answer, all_answers)

        db_data["questions"].append({
            "id": q_id,
            "context_tokens": context,
            "answer": answer,
            "distractors": distractors,
            "q_type": cand["q_type"],
            "source": cand["source"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct_count": 0,
            "last_used": None,
            "retired": False,
        })
        existing_ids.add(q_id)
        added += 1

    # Save
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with open(DB_PATH, "w") as f:
        json.dump(db_data, f)

    total = len(db_data["questions"])
    sources = {}
    types = {}
    for q in db_data["questions"]:
        s = q.get("source", "unknown")
        sources[s] = sources.get(s, 0) + 1
        t = q.get("q_type", "unknown")
        types[t] = types.get(t, 0) + 1

    print(f"\nAdded {added} new questions to TextProd DB")
    print(f"Total questions: {total}")
    print(f"\nBy source:")
    for s, c in sorted(sources.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c}")
    print(f"\nBy type:")
    for t, c in sorted(types.items(), key=lambda x: -x[1]):
        print(f"  {t}: {c}")

    # Show samples
    new_qs = [q for q in db_data["questions"] if q["source"] in ("lefttosolve", "openai_math")]
    samples = random.sample(new_qs, min(5, len(new_qs)))
    print(f"\nSample questions:")
    for q in samples:
        ctx = " ".join(q["context_tokens"][-8:])
        print(f"  [{q['q_type']}] ...{ctx} → {q['answer']}")
        print(f"    distractors: {q['distractors']}")


if __name__ == "__main__":
    main()
