"""
Natural Text Teaching Set Generator

Produces factual knowledge as natural language sentences instead of
relational triples. This is the next step toward training the WM
from real-world text (web pages, articles, conversations).

The same facts expressed as triples:
    ["France", "has_capital", "Paris"]
    ["Paris", "is_capital_of", "France"]

Expressed as natural text:
    ["the", "capital", "of", "France", "is", "Paris"]
    ["Paris", "is", "the", "capital", "of", "France"]
    ["France", "is", "a", "country", "in", "Europe"]

Both forms teach the same co-occurrence edges in the WM graph,
but natural text also teaches structural patterns (word order,
function words, sentence templates).
"""

import random

from .facts_generator import (
    CAPITALS, CONTINENTS, CATEGORIES, ELEMENTS, UNITS, DAYS, MONTHS,
)


def _geography_natural() -> list[list[str]]:
    """Geography facts as natural sentences."""
    seqs = []
    for country, capital in CAPITALS.items():
        seqs.append(["the", "capital", "of", country, "is", capital])
        seqs.append([capital, "is", "the", "capital", "of", country])
        seqs.append([country, "has", "capital", capital])
        seqs.append([capital, "is", "in", country])

    for continent, countries in CONTINENTS.items():
        for country in countries:
            seqs.append([country, "is", "in", continent])
            seqs.append([country, "is", "a", "country", "in", continent])
            capital = CAPITALS.get(country)
            if capital:
                seqs.append([capital, "is", "in", continent])
                seqs.append([country, "is", "in", continent, "and",
                             "its", "capital", "is", capital])

    return seqs


def _taxonomy_natural() -> list[list[str]]:
    """Taxonomy facts as natural sentences."""
    seqs = []
    for category, members in CATEGORIES.items():
        for member in members:
            seqs.append(["a", member, "is", "a", category])
            seqs.append([member, "is", "a", "type", "of", category])
            seqs.append([category, "includes", member])

    # Cross-category
    animals = ["mammal", "bird", "fish", "reptile", "insect"]
    plants = ["fruit", "vegetable"]
    for cat in animals:
        seqs.append(["a", cat, "is", "a", "type", "of", "animal"])
        seqs.append([cat, "is", "an", "animal"])
    for cat in plants:
        seqs.append(["a", cat, "is", "a", "type", "of", "food"])

    return seqs


def _science_natural() -> list[list[str]]:
    """Science facts as natural sentences."""
    seqs = []
    for element, props in ELEMENTS.items():
        seqs.append([element, "has", "the", "symbol", props["symbol"]])
        seqs.append(["the", "symbol", "for", element, "is", props["symbol"]])
        seqs.append([element, "is", "a", props["state"]])
        seqs.append([element, "has", "atomic", "number", props["number"]])
        seqs.append([element, "is", "a", props["state"], "with",
                     "symbol", props["symbol"]])
        seqs.append([element, "is", "a", props["state"], "element",
                     "with", "atomic", "number", props["number"]])

    for unit, props in UNITS.items():
        seqs.append([unit, "measures", props["measures"]])
        seqs.append(["the", "symbol", "for", unit, "is", props["symbol"]])
        seqs.append([unit, "is", "a", "unit", "of", props["measures"]])

    return seqs


def _temporal_natural() -> list[list[str]]:
    """Temporal facts as natural sentences."""
    seqs = []
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        seqs.append([next_day, "comes", "after", day])
        seqs.append([day, "comes", "before", next_day])
        seqs.append(["after", day, "comes", next_day])
        seqs.append([day, "is", "a", "day"])

    # Sliding windows (same as triple generator — these help suffix matching)
    for window in [2, 3, 4]:
        for i in range(len(DAYS)):
            seq = [DAYS[(i + j) % len(DAYS)] for j in range(window)]
            seqs.append(seq)

    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        seqs.append([next_month, "comes", "after", month])
        seqs.append([month, "comes", "before", next_month])
        seqs.append([month, "is", "a", "month"])

    for window in [2, 3, 4]:
        for i in range(len(MONTHS)):
            seq = [MONTHS[(i + j) % len(MONTHS)] for j in range(window)]
            seqs.append(seq)

    return seqs


def generate_natural_teaching_set(
    include_geography: bool = True,
    include_science: bool = True,
    include_taxonomy: bool = True,
    include_temporal: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """Generate a natural language teaching set (no relational triples)."""
    all_seqs = []

    if include_geography:
        all_seqs.extend(_geography_natural())
    if include_science:
        all_seqs.extend(_science_natural())
    if include_taxonomy:
        all_seqs.extend(_taxonomy_natural())
    if include_temporal:
        all_seqs.extend(_temporal_natural())

    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result


def natural_starter_library(tier: str = "standard") -> list[list[str]]:
    """
    Natural language teaching set (replaces facts_starter_library).

    Tiers:
        minimal:       Geography only, ~70 sequences
        standard:      All categories, ~350 sequences
        comprehensive: All categories with 5x repetition
    """
    if tier == "minimal":
        return generate_natural_teaching_set(
            include_science=False, include_taxonomy=False,
            include_temporal=False, repetitions=1)
    elif tier == "standard":
        return generate_natural_teaching_set(repetitions=1)
    elif tier == "comprehensive":
        return generate_natural_teaching_set(repetitions=5)
    else:
        raise ValueError(f"Unknown tier: {tier}")
