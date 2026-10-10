"""
Factual Knowledge Teaching Set Generator

Produces structured factual token sequences for pre-teaching the world model.
Focuses on relational knowledge: entity-relation-entity triples that build
the WM's associative graph across real-world concepts.

Sequences cover:
- Geography (capitals, continents, locations)
- Science (elements, properties, units)
- Taxonomy (categories, membership)
- Temporal (days, months, order)

Each fact is expressed in multiple forms to strengthen WM edges:
  ["Paris", "is_capital_of", "France"]
  ["France", "has_capital", "Paris"]
  ["Paris", "is_in", "Europe"]
"""

import random
from typing import Iterator


# ── Geography ──

CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Japan": "Tokyo",
    "Brazil": "Brasilia", "Egypt": "Cairo", "India": "Delhi",
    "China": "Beijing", "Russia": "Moscow", "Mexico": "Mexico_City",
    "Canada": "Ottawa", "Australia": "Canberra", "Italy": "Rome",
    "Spain": "Madrid", "Turkey": "Ankara", "Argentina": "Buenos_Aires",
    "Kenya": "Nairobi", "Thailand": "Bangkok", "Sweden": "Stockholm",
}

CONTINENTS = {
    "Europe": ["France", "Germany", "Italy", "Spain", "Sweden", "Russia", "Turkey"],
    "Asia": ["Japan", "India", "China", "Thailand"],
    "Africa": ["Egypt", "Kenya"],
    "South_America": ["Brazil", "Argentina"],
    "North_America": ["Mexico", "Canada"],
    "Oceania": ["Australia"],
}

# ── Science ──

ELEMENTS = {
    "hydrogen": {"symbol": "H", "number": "1", "state": "gas"},
    "helium": {"symbol": "He", "number": "2", "state": "gas"},
    "carbon": {"symbol": "C", "number": "6", "state": "solid"},
    "nitrogen": {"symbol": "N", "number": "7", "state": "gas"},
    "oxygen": {"symbol": "O", "number": "8", "state": "gas"},
    "iron": {"symbol": "Fe", "number": "26", "state": "solid"},
    "gold": {"symbol": "Au", "number": "79", "state": "solid"},
    "silver": {"symbol": "Ag", "number": "47", "state": "solid"},
    "copper": {"symbol": "Cu", "number": "29", "state": "solid"},
    "lead": {"symbol": "Pb", "number": "82", "state": "solid"},
}

UNITS = {
    "meter": {"measures": "length", "symbol": "m"},
    "kilogram": {"measures": "mass", "symbol": "kg"},
    "second": {"measures": "time", "symbol": "s"},
    "ampere": {"measures": "current", "symbol": "A"},
    "kelvin": {"measures": "temperature", "symbol": "K"},
    "liter": {"measures": "volume", "symbol": "L"},
}

# ── Taxonomy ──

CATEGORIES = {
    "mammal": ["cat", "dog", "horse", "whale", "bat", "elephant", "mouse"],
    "bird": ["eagle", "sparrow", "penguin", "owl", "parrot"],
    "fish": ["salmon", "tuna", "shark", "cod", "trout"],
    "reptile": ["snake", "lizard", "turtle", "crocodile"],
    "insect": ["ant", "bee", "butterfly", "beetle", "moth"],
    "fruit": ["apple", "banana", "orange", "grape", "mango"],
    "vegetable": ["carrot", "potato", "onion", "broccoli", "spinach"],
}

# ── Temporal ──

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def _geography_sequences() -> list[list[str]]:
    """Generate geography fact sequences."""
    seqs = []
    for country, capital in CAPITALS.items():
        seqs.append([capital, "is_capital_of", country])
        seqs.append([country, "has_capital", capital])
        seqs.append([capital, "is_in", country])

    for continent, countries in CONTINENTS.items():
        for country in countries:
            seqs.append([country, "is_in", continent])
            seqs.append([continent, "contains", country])
            if country in CAPITALS:
                seqs.append([CAPITALS[country], "is_in", continent])

    return seqs


def _science_sequences() -> list[list[str]]:
    """Generate science fact sequences."""
    seqs = []
    for element, props in ELEMENTS.items():
        seqs.append([element, "has_symbol", props["symbol"]])
        seqs.append([props["symbol"], "is_symbol_of", element])
        seqs.append([element, "has_number", props["number"]])
        seqs.append([element, "is_state", props["state"]])
        seqs.append([props["state"], "includes", element])

    for unit, props in UNITS.items():
        seqs.append([unit, "measures", props["measures"]])
        seqs.append([props["measures"], "measured_in", unit])
        seqs.append([unit, "has_symbol", props["symbol"]])

    return seqs


def _taxonomy_sequences() -> list[list[str]]:
    """Generate taxonomy sequences."""
    seqs = []
    for category, members in CATEGORIES.items():
        for member in members:
            seqs.append([member, "is_a", category])
            seqs.append([category, "includes", member])

    # Cross-category: animals vs plants
    animals = ["mammal", "bird", "fish", "reptile", "insect"]
    plants = ["fruit", "vegetable"]
    for cat in animals:
        seqs.append([cat, "is_a", "animal"])
        seqs.append(["animal", "includes", cat])
    for cat in plants:
        seqs.append([cat, "is_a", "plant_food"])
        seqs.append(["plant_food", "includes", cat])

    return seqs


def _temporal_sequences() -> list[list[str]]:
    """Generate temporal ordering sequences.

    Includes both relation triples (X followed_by Y) and raw ordered
    sequences (X Y Z) so the positional index has diverse access paths.
    Raw sequences enable suffix matching: context [X, Y] at pos 0,1
    uniquely identifies Z at pos 2.
    """
    seqs = []
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        seqs.append([day, "followed_by", next_day])
        seqs.append([next_day, "preceded_by", day])
        seqs.append([day, "is_a", "day"])

    # Raw ordered subsequences (sliding windows of 2, 3, and 4)
    # Multiple lengths give the suffix matcher diverse access paths:
    #   [X, Y] → suffix match for "what follows X?"
    #   [X, Y, Z] → suffix match for "what follows X, Y?"
    #   [X, Y, Z, W] → suffix match for "what follows X, Y, Z?"
    for window in [2, 3, 4]:
        for i in range(len(DAYS)):
            seq = [DAYS[(i + j) % len(DAYS)] for j in range(window)]
            seqs.append(seq)

    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        seqs.append([month, "followed_by", next_month])
        seqs.append([next_month, "preceded_by", month])
        seqs.append([month, "is_a", "month"])
        seqs.append([month, "has_position", str(i + 1)])

    # Raw ordered subsequences (sliding windows of 2, 3, and 4)
    for window in [2, 3, 4]:
        for i in range(len(MONTHS)):
            seq = [MONTHS[(i + j) % len(MONTHS)] for j in range(window)]
            seqs.append(seq)

    return seqs


def generate_facts_teaching_set(
    include_geography: bool = True,
    include_science: bool = True,
    include_taxonomy: bool = True,
    include_temporal: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """Generate a comprehensive factual knowledge teaching set."""
    all_seqs = []

    if include_geography:
        all_seqs.extend(_geography_sequences())
    if include_science:
        all_seqs.extend(_science_sequences())
    if include_taxonomy:
        all_seqs.extend(_taxonomy_sequences())
    if include_temporal:
        all_seqs.extend(_temporal_sequences())

    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result


def generate_facts_stream() -> Iterator[list[str]]:
    """Infinite generator of random factual sequences."""
    generators = [
        _geography_sequences,
        _science_sequences,
        _taxonomy_sequences,
        _temporal_sequences,
    ]
    while True:
        gen = random.choice(generators)
        seqs = gen()
        seq = random.choice(seqs)
        yield seq


def facts_starter_library(tier: str = "standard") -> list[list[str]]:
    """
    Pre-built factual knowledge teaching set.

    Tiers:
        minimal:       Geography only, ~100 sequences
        standard:      All categories, ~400 sequences
        comprehensive: All categories with 5x repetition, ~2000+ sequences
    """
    if tier == "minimal":
        return generate_facts_teaching_set(
            include_science=False, include_taxonomy=False,
            include_temporal=False, repetitions=1)
    elif tier == "standard":
        return generate_facts_teaching_set(repetitions=1)
    elif tier == "comprehensive":
        return generate_facts_teaching_set(repetitions=5)
    else:
        raise ValueError(f"Unknown tier: {tier}")
