"""
Analogy Completion — Relational transfer between entity pairs.

The agent sees "A relation B :: C relation ?" and must pick the answer
that completes the analogous relationship. Tests whether the WM can
generalize relational patterns across different entity pairs.

Example: "France has_capital Paris :: Germany has_capital ?" -> Berlin

This is harder than FactsQA because the agent must recognize that
the SAME relation applies to a different entity pair, not just
retrieve a single fact.

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv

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


class AnalogyEnv(ControlEnv):
    """
    Analogy completion via control tokens.

    Each round: "A rel B :: C rel ?" → retrieve → optionState → pick.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

        all_groups = _build_analogy_pairs()
        self._nl_mode = difficulty >= 6

        if difficulty <= 1:
            self.groups = [g for g in all_groups
                           if g[0] in ("has_capital", "is_a")]
        elif difficulty <= 2:
            self.groups = [g for g in all_groups
                           if g[0] in ("has_capital", "is_a", "is_in",
                                       "has_symbol", "followed_by")]
        elif difficulty <= 5:
            # D3-D5: all relation types
            self.groups = all_groups
        else:
            # D6+: all types with NL phrasing
            self.groups = all_groups

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        relation, pairs = random.choice(self.groups)

        a_entity, a_value = random.choice(pairs)
        remaining = [(e, v) for e, v in pairs
                     if e != a_entity and v != a_value]
        if not remaining:
            remaining = [(e, v) for e, v in pairs if e != a_entity]
        c_entity, correct = random.choice(remaining)

        if self._nl_mode:
            rel_nl = relation.replace("_", " ")
            self.context_tokens = [a_value, "is", "to", a_entity, "as",
                                   "what", "is", "to", c_entity, "?"]
            self.working_buffer = [a_entity, a_value, c_entity]
        else:
            self.context_tokens = [a_entity, relation, a_value, "::",
                                   c_entity, relation, "?"]
            self.working_buffer = [a_entity, relation, a_value, "::",
                                   c_entity, relation]

        # Build 5 options
        all_values = list(set(v for _, v in pairs))
        distractors = [v for v in all_values if v != correct]
        random.shuffle(distractors)

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(f"unknown{i}")

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
