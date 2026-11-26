"""
Backfill TextProd DB with short factual cloze questions from facts data.

Generates simple cloze questions (context + [BLANK] + answer) from
CAPITALS, CATEGORIES, ELEMENTS, DAYS, MONTHS and adds them directly
to the TextProd DB. Skips duplicates by ID.

Usage: python3 scripts/backfill_textprod_db.py
"""

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)
from src.data_generators.textprod_db import TextProdDB


def _make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:10]
    return f"tp_{h}"


def generate_factual_questions() -> list[dict]:
    """Build short cloze questions from factual data."""
    now = int(time.time())
    questions = []

    # Geography: "the capital of France is [BLANK]" → Paris
    for country, capital in CAPITALS.items():
        ctx = ["the", "capital", "of", country, "is", "[BLANK]"]
        questions.append({
            "id": _make_id(f"capital_of_{country}"),
            "context_tokens": ctx,
            "masked_tokens": [capital],
            "mask_len": 1,
            "domain_tags": ["geography"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "retired": False,
        })
        # Reverse: "Paris is the capital of [BLANK]" → France
        ctx2 = [capital, "is", "the", "capital", "of", "[BLANK]"]
        questions.append({
            "id": _make_id(f"capital_is_{capital}"),
            "context_tokens": ctx2,
            "masked_tokens": [country],
            "mask_len": 1,
            "domain_tags": ["geography"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "retired": False,
        })

    # Continents: "France is in [BLANK]" → Europe
    for continent, countries in CONTINENTS.items():
        for country in countries:
            ctx = [country, "is", "in", "[BLANK]"]
            questions.append({
                "id": _make_id(f"continent_{country}"),
                "context_tokens": ctx,
                "masked_tokens": [continent],
                "mask_len": 1,
                "domain_tags": ["geography"],
                "difficulty_tier": 1,
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "retired": False,
            })

    # Categories: "cat is a [BLANK]" → mammal
    for category, members in CATEGORIES.items():
        for member in members:
            ctx = [member, "is", "a", "[BLANK]"]
            questions.append({
                "id": _make_id(f"isa_{member}"),
                "context_tokens": ctx,
                "masked_tokens": [category],
                "mask_len": 1,
                "domain_tags": ["taxonomy"],
                "difficulty_tier": 1,
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "retired": False,
            })

    # Elements: "the symbol for oxygen is [BLANK]" → O
    for element, props in ELEMENTS.items():
        ctx = ["the", "symbol", "for", element, "is", "[BLANK]"]
        questions.append({
            "id": _make_id(f"symbol_{element}"),
            "context_tokens": ctx,
            "masked_tokens": [props["symbol"]],
            "mask_len": 1,
            "domain_tags": ["science"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "retired": False,
        })

    # Days: "after Monday comes [BLANK]" → Tuesday
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        ctx = ["after", day, "comes", "[BLANK]"]
        questions.append({
            "id": _make_id(f"day_after_{day}"),
            "context_tokens": ctx,
            "masked_tokens": [next_day],
            "mask_len": 1,
            "domain_tags": ["temporal"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "retired": False,
        })

    # Months: "after January comes [BLANK]" → February
    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        ctx = ["after", month, "comes", "[BLANK]"]
        questions.append({
            "id": _make_id(f"month_after_{month}"),
            "context_tokens": ctx,
            "masked_tokens": [next_month],
            "mask_len": 1,
            "domain_tags": ["temporal"],
            "difficulty_tier": 1,
            "attempts": 0,
            "correct": 0,
            "last_used": None,
            "retired": False,
        })

    return questions


def main():
    db = TextProdDB()
    db.load()
    before = len(db.questions)
    print(f"TextProd DB before: {before} questions ({len(db.active_questions())} active)")

    new_qs = generate_factual_questions()
    existing_ids = {q.get("id") for q in db.questions}

    added = 0
    for q in new_qs:
        if q["id"] not in existing_ids:
            db.questions.append(q)
            existing_ids.add(q["id"])
            added += 1

    if added:
        db.save()

    after = len(db.questions)
    print(f"Generated {len(new_qs)} factual questions, added {added} new")
    print(f"TextProd DB after: {after} questions ({len(db.active_questions())} active)")

    # Show breakdown
    tags = {}
    for q in new_qs:
        for t in q.get("domain_tags", []):
            tags[t] = tags.get(t, 0) + 1
    print(f"Breakdown: {tags}")


if __name__ == "__main__":
    main()
