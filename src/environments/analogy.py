"""
Analogy Completion — Relational transfer between entity pairs.

The agent sees "A relation B :: C relation ?" and must pick the answer
that completes the analogous relationship. Tests whether the WM can
generalize relational patterns across different entity pairs.

Example: "France has_capital Paris :: Germany has_capital ?" -> Berlin

This is harder than FactsQA because the agent must recognize that
the SAME relation applies to a different entity pair, not just
retrieve a single fact.

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


def _build_analogy_pairs() -> list[tuple[str, list[tuple[str, str]]]]:
    """Build groups of (relation, [(entity, value), ...]) for analogy generation."""
    groups = []

    # Capitals: same relation "has_capital" across countries
    capital_pairs = [(country, capital) for country, capital in CAPITALS.items()]
    if len(capital_pairs) >= 2:
        groups.append(("has_capital", capital_pairs))

    # Continents: same relation "is_in" across countries
    continent_pairs = []
    for continent, countries in CONTINENTS.items():
        for country in countries:
            continent_pairs.append((country, continent))
    if len(continent_pairs) >= 2:
        groups.append(("is_in", continent_pairs))

    # Element symbols: "has_symbol"
    symbol_pairs = [(elem, props["symbol"]) for elem, props in ELEMENTS.items()]
    if len(symbol_pairs) >= 2:
        groups.append(("has_symbol", symbol_pairs))

    # Element state: "is_state"
    state_pairs = [(elem, props["state"]) for elem, props in ELEMENTS.items()]
    if len(state_pairs) >= 2:
        groups.append(("is_state", state_pairs))

    # Taxonomy: "is_a"
    taxonomy_pairs = []
    for category, members in CATEGORIES.items():
        for member in members:
            taxonomy_pairs.append((member, category))
    if len(taxonomy_pairs) >= 2:
        groups.append(("is_a", taxonomy_pairs))

    # Temporal: "followed_by"
    day_pairs = [(DAYS[i], DAYS[(i + 1) % len(DAYS)]) for i in range(len(DAYS))]
    groups.append(("followed_by", day_pairs))

    month_pairs = [(MONTHS[i], MONTHS[(i + 1) % len(MONTHS)]) for i in range(len(MONTHS))]
    groups.append(("followed_by_month", month_pairs))

    return groups


class AnalogyEnv(Environment):
    """
    Analogy completion environment.

    Each round presents "A rel B :: C rel ?" with 5 answer options.
    The agent must pick the value that completes the same relation for C.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        self.problem_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        all_groups = _build_analogy_pairs()

        if difficulty <= 1:
            # Capitals + taxonomy only
            self.groups = [g for g in all_groups
                           if g[0] in ("has_capital", "is_a")]
        elif difficulty <= 2:
            # Add continents, symbols, temporal
            self.groups = [g for g in all_groups
                           if g[0] in ("has_capital", "is_a", "is_in",
                                       "has_symbol", "followed_by")]
        else:
            self.groups = all_groups

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        relation, pairs = random.choice(self.groups)

        # Pick two different pairs from the same relation group
        a_entity, a_value = random.choice(pairs)
        remaining = [(e, v) for e, v in pairs
                     if e != a_entity and v != a_value]
        if not remaining:
            remaining = [(e, v) for e, v in pairs if e != a_entity]
        c_entity, correct = random.choice(remaining)

        # Problem: "A rel B :: C rel ?"
        self.problem_tokens = [a_entity, relation, a_value, "::",
                               c_entity, relation, "?"]

        # Build options
        self.correct_idx = random.randint(0, 4)
        all_values = list(set(v for _, v in pairs))
        distractors = [v for v in all_values if v != correct]
        random.shuffle(distractors)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            elif distractors:
                self.options.append(distractors.pop())
            else:
                self.options.append(f"unknown{i}")

    def get_problem_tokens(self) -> list[str]:
        return self.problem_tokens

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        # Full analogy context — no reformatting. The AN must learn to
        # use position-invariant signals when positional matching fails.
        return self.problem_tokens[:-1]  # everything except "?"

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "streak": self.streak,
            "accuracy": accuracy,
            "score": self.correct_count,
        }

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
