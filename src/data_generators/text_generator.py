"""
Text Teaching Set Generator

Produces natural language token sequences for pre-teaching the world model.
Focuses on building co-occurrence patterns the AN can learn to predict from.

The sequences cover:
- Subject-verb associations (the cat sat, the dog barked)
- Adjective-noun associations (the big house, the red car)
- Preposition-noun associations (in the house, on the table)
- Verb-object associations (eat the apple, open the door)
- Common phrases and collocations
"""

import random
from typing import Iterator


# Core vocabulary organized by role
SUBJECTS = {
    "animals": ["cat", "dog", "bird", "fish", "horse", "mouse", "rabbit", "snake"],
    "people": ["man", "woman", "child", "boy", "girl", "teacher", "doctor", "farmer"],
}

VERBS = {
    "motion": ["walked", "ran", "jumped", "flew", "swam", "climbed", "crawled", "fell"],
    "action": ["ate", "drank", "slept", "played", "sang", "read", "wrote", "built"],
    "state": ["sat", "stood", "waited", "watched", "listened", "rested", "stayed", "hid"],
}

ADJECTIVES = ["big", "small", "old", "new", "red", "blue", "green", "dark",
              "bright", "fast", "slow", "tall", "short", "happy", "sad"]

NOUNS = {
    "places": ["house", "park", "road", "river", "mountain", "forest", "garden", "city"],
    "objects": ["table", "chair", "door", "window", "book", "ball", "box", "car"],
    "nature": ["tree", "flower", "water", "sky", "sun", "moon", "star", "cloud"],
    "food": ["apple", "bread", "fish", "cake", "milk", "water", "rice", "egg"],
}

PREPOSITIONS = ["in", "on", "under", "near", "behind", "above", "beside", "around"]


def _subject_verb_sequences() -> list[list[str]]:
    """Generate subject-verb patterns."""
    seqs = []
    for category, subjects in SUBJECTS.items():
        for subj in subjects:
            for verb_cat, verbs in VERBS.items():
                for verb in verbs:
                    seqs.append(["the", subj, verb])
    return seqs


def _adjective_noun_sequences() -> list[list[str]]:
    """Generate adjective-noun patterns."""
    seqs = []
    for adj in ADJECTIVES:
        for noun_cat, nouns in NOUNS.items():
            for noun in nouns:
                seqs.append(["the", adj, noun])
                seqs.append([adj, noun])
    return seqs


def _preposition_noun_sequences() -> list[list[str]]:
    """Generate preposition-noun patterns."""
    seqs = []
    for prep in PREPOSITIONS:
        for noun_cat, nouns in NOUNS.items():
            for noun in nouns:
                seqs.append([prep, "the", noun])
    return seqs


def _verb_object_sequences() -> list[list[str]]:
    """Generate verb-object patterns."""
    seqs = []
    action_verbs = ["eat", "open", "read", "close", "find", "take", "hold", "throw"]
    for verb in action_verbs:
        for noun_cat, nouns in NOUNS.items():
            for noun in nouns:
                seqs.append([verb, "the", noun])
    return seqs


def _full_sentence_sequences() -> list[list[str]]:
    """Generate simple full sentences."""
    seqs = []
    for subj_cat, subjects in SUBJECTS.items():
        for subj in subjects:
            for verb_cat, verbs in VERBS.items():
                for verb in random.sample(verbs, min(3, len(verbs))):
                    # subject verb
                    seqs.append(["the", subj, verb])
                    # subject verb preposition noun
                    prep = random.choice(PREPOSITIONS)
                    noun_cat = random.choice(list(NOUNS.keys()))
                    noun = random.choice(NOUNS[noun_cat])
                    seqs.append(["the", subj, verb, prep, "the", noun])
    return seqs


def generate_text_teaching_set(
    include_subject_verb: bool = True,
    include_adj_noun: bool = True,
    include_prep_noun: bool = True,
    include_verb_object: bool = True,
    include_sentences: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """Generate a comprehensive text teaching set."""
    all_seqs = []

    if include_subject_verb:
        all_seqs.extend(_subject_verb_sequences())
    if include_adj_noun:
        all_seqs.extend(_adjective_noun_sequences())
    if include_prep_noun:
        all_seqs.extend(_preposition_noun_sequences())
    if include_verb_object:
        all_seqs.extend(_verb_object_sequences())
    if include_sentences:
        all_seqs.extend(_full_sentence_sequences())

    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result


def generate_text_stream(max_len: int = 5) -> Iterator[list[str]]:
    """Infinite generator of random text sequences."""
    while True:
        pattern_type = random.choice(["sv", "an", "pn", "vo", "sent"])

        if pattern_type == "sv":
            subj_cat = random.choice(list(SUBJECTS.keys()))
            subj = random.choice(SUBJECTS[subj_cat])
            verb_cat = random.choice(list(VERBS.keys()))
            verb = random.choice(VERBS[verb_cat])
            yield ["the", subj, verb]

        elif pattern_type == "an":
            adj = random.choice(ADJECTIVES)
            noun_cat = random.choice(list(NOUNS.keys()))
            noun = random.choice(NOUNS[noun_cat])
            yield ["the", adj, noun]

        elif pattern_type == "pn":
            prep = random.choice(PREPOSITIONS)
            noun_cat = random.choice(list(NOUNS.keys()))
            noun = random.choice(NOUNS[noun_cat])
            yield [prep, "the", noun]

        elif pattern_type == "vo":
            verb = random.choice(["eat", "open", "read", "close", "find", "take"])
            noun_cat = random.choice(list(NOUNS.keys()))
            noun = random.choice(NOUNS[noun_cat])
            yield [verb, "the", noun]

        else:
            subj_cat = random.choice(list(SUBJECTS.keys()))
            subj = random.choice(SUBJECTS[subj_cat])
            verb_cat = random.choice(list(VERBS.keys()))
            verb = random.choice(VERBS[verb_cat])
            prep = random.choice(PREPOSITIONS)
            noun_cat = random.choice(list(NOUNS.keys()))
            noun = random.choice(NOUNS[noun_cat])
            yield ["the", subj, verb, prep, "the", noun]


def text_starter_library(tier: str = "standard") -> list[list[str]]:
    """
    Pre-built text teaching set.

    Tiers:
        minimal:       Subject-verb only, ~400 sequences
        standard:      All pattern types, ~3000 sequences
        comprehensive: All types with 3x repetition, ~9000+ sequences
    """
    if tier == "minimal":
        return generate_text_teaching_set(
            include_adj_noun=False, include_prep_noun=False,
            include_verb_object=False, include_sentences=False,
            repetitions=1)
    elif tier == "standard":
        return generate_text_teaching_set(repetitions=1)
    elif tier == "comprehensive":
        return generate_text_teaching_set(repetitions=3)
    else:
        raise ValueError(f"Unknown tier: {tier}")
