"""
Conversation Teaching Set Generator

Produces question-answer token sequences for pre-teaching the world model.
Each sequence contains a query pattern, a REPLY delimiter, and a full-sentence
answer. This teaches the WM co-occurrence patterns between questions and their
natural language responses.

Format: [query_tokens..., "REPLY", response_tokens...]

The REPLY token acts as a structural pivot. When the chat system finds
sequences matching a user query, it extracts tokens after REPLY as the
response template.
"""

import random

from src.data_generators.facts_generator import (
    CAPITALS, CONTINENTS, CATEGORIES, ELEMENTS, UNITS, DAYS, MONTHS,
)


def _geography_conversations() -> list[list[str]]:
    """Generate geography Q&A sequences."""
    seqs = []
    for country, capital in CAPITALS.items():
        # "what is the capital of France" → "the capital of France is Paris"
        seqs.append(["what", "capital", country, "REPLY",
                      "the", "capital", "of", country, "is", capital])
        # "France has_capital" → "the capital of France is Paris"
        seqs.append([country, "has_capital", "REPLY",
                      "the", "capital", "of", country, "is", capital])
        # "where is Paris" → "Paris is in France"
        seqs.append(["where", capital, "REPLY",
                      capital, "is", "the", "capital", "of", country])

    for continent, countries in CONTINENTS.items():
        for country in countries:
            # "where is France" → "France is in Europe"
            seqs.append(["where", country, "REPLY",
                          country, "is", "in", continent])
            # "what is in Europe" → "Europe contains France Germany Italy..."
            # (one per country to avoid huge sequences)
            seqs.append(["what", "in", continent, "REPLY",
                          continent, "contains", country])

    return seqs


def _taxonomy_conversations() -> list[list[str]]:
    """Generate taxonomy Q&A sequences."""
    seqs = []
    for category, members in CATEGORIES.items():
        for member in members:
            # "what is a cat" → "a cat is a mammal"
            seqs.append(["what", member, "REPLY",
                          "a", member, "is", "a", category])
            # "cat is_a" → "a cat is a mammal"
            seqs.append([member, "is_a", "REPLY",
                          "a", member, "is", "a", category])

        # "what are mammals" → "mammals include cat dog horse..."
        # Sample a few members per sequence
        sample = random.sample(members, min(3, len(members)))
        seqs.append(["what", "are", category, "REPLY",
                      category, "include"] + sample)
        seqs.append(["examples", category, "REPLY",
                      "examples", "of", category, "include"] + sample)

    return seqs


def _science_conversations() -> list[list[str]]:
    """Generate science Q&A sequences."""
    seqs = []
    for element, props in ELEMENTS.items():
        # "what is the symbol for oxygen" → "the symbol for oxygen is O"
        seqs.append(["symbol", element, "REPLY",
                      "the", "symbol", "for", element, "is", props["symbol"]])
        # "what number is oxygen" → "oxygen has atomic number 8"
        seqs.append(["number", element, "REPLY",
                      element, "has", "atomic", "number", props["number"]])
        # "what state is oxygen" → "oxygen is a gas"
        seqs.append(["state", element, "REPLY",
                      element, "is", "a", props["state"]])

    for unit, props in UNITS.items():
        # "what does meter measure" → "meter measures length"
        seqs.append(["what", unit, "measure", "REPLY",
                      unit, "measures", props["measures"]])

    return seqs


def _temporal_conversations() -> list[list[str]]:
    """Generate temporal Q&A sequences."""
    seqs = []
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        prev_day = DAYS[(i - 1) % len(DAYS)]
        # "what comes after Monday" → "Tuesday comes after Monday"
        seqs.append(["what", "after", day, "REPLY",
                      next_day, "comes", "after", day])
        # "Monday followed_by" → "Monday is followed by Tuesday"
        seqs.append([day, "followed_by", "REPLY",
                      day, "is", "followed", "by", next_day])
        # "what comes before Tuesday" → "Monday comes before Tuesday"
        seqs.append(["what", "before", next_day, "REPLY",
                      day, "comes", "before", next_day])

    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        seqs.append(["what", "after", month, "REPLY",
                      next_month, "comes", "after", month])
        seqs.append([month, "followed_by", "REPLY",
                      month, "is", "followed", "by", next_month])

    return seqs


def _greeting_conversations() -> list[list[str]]:
    """Generate greeting/social Q&A sequences."""
    seqs = []
    greetings = [
        (["hello"], ["hello", "how", "can", "I", "help"]),
        (["hi"], ["hi", "there", "what", "would", "you", "like", "to", "know"]),
        (["hey"], ["hey", "what", "can", "I", "help", "with"]),
        (["thanks"], ["you", "are", "welcome"]),
        (["thank", "you"], ["you", "are", "welcome"]),
        (["help"], ["I", "can", "answer", "questions", "about",
                     "geography", "science", "animals", "and", "more"]),
        (["what", "can", "you", "do"], ["I", "can", "answer", "questions", "about",
                                         "geography", "science", "animals", "and", "more"]),
    ]
    for query, response in greetings:
        seqs.append(query + ["REPLY"] + response)
    return seqs


def _multi_fact_conversations() -> list[list[str]]:
    """Generate multi-fact response sequences."""
    seqs = []

    # "tell me about France" → "France is in Europe and its capital is Paris"
    for country, capital in CAPITALS.items():
        # Find continent
        continent = None
        for cont, countries in CONTINENTS.items():
            if country in countries:
                continent = cont
                break
        if continent:
            seqs.append(["tell", "about", country, "REPLY",
                          country, "is", "in", continent,
                          "and", "its", "capital", "is", capital])

    # "tell me about cats" → "a cat is a mammal"
    for category, members in CATEGORIES.items():
        for member in members[:3]:
            seqs.append(["tell", "about", member, "REPLY",
                          "a", member, "is", "a", category])

    # "tell me about oxygen" → "oxygen is a gas with symbol O and atomic number 8"
    for element, props in ELEMENTS.items():
        seqs.append(["tell", "about", element, "REPLY",
                      element, "is", "a", props["state"],
                      "with", "symbol", props["symbol"],
                      "and", "atomic", "number", props["number"]])

    return seqs


def generate_conversation_teaching_set(
    include_geography: bool = True,
    include_taxonomy: bool = True,
    include_science: bool = True,
    include_temporal: bool = True,
    include_greetings: bool = True,
    include_multi_fact: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """Generate conversational Q&A teaching sequences."""
    all_seqs = []

    if include_geography:
        all_seqs.extend(_geography_conversations())
    if include_taxonomy:
        all_seqs.extend(_taxonomy_conversations())
    if include_science:
        all_seqs.extend(_science_conversations())
    if include_temporal:
        all_seqs.extend(_temporal_conversations())
    if include_greetings:
        all_seqs.extend(_greeting_conversations())
    if include_multi_fact:
        all_seqs.extend(_multi_fact_conversations())

    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result


def conversation_starter_library(tier: str = "standard") -> list[list[str]]:
    """
    Pre-built conversational teaching set.

    Tiers:
        minimal:       Geography Q&A only, ~100 sequences
        standard:      All categories, ~500+ sequences
        comprehensive: All categories with 3x repetition, ~1500+ sequences
    """
    if tier == "minimal":
        return generate_conversation_teaching_set(
            include_taxonomy=False, include_science=False,
            include_temporal=False, include_greetings=False,
            include_multi_fact=False, repetitions=1)
    elif tier == "standard":
        return generate_conversation_teaching_set(repetitions=1)
    elif tier == "comprehensive":
        return generate_conversation_teaching_set(repetitions=3)
    else:
        raise ValueError(f"Unknown tier: {tier}")
