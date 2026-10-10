"""
Category Membership — "Which of these is a [category]?"

The agent sees a category name and must identify which of 5 options
belongs to that category. This inverts the FactsQA structure: instead
of "cat is_a ?" -> mammal, it's "mammal includes ?" -> cat.

Tests whether the WM can answer from the "one-to-many" side of a
relation (one category, many members) rather than the "many-to-one"
side that FactsQA primarily tests.

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import (
    CATEGORIES, CONTINENTS, ELEMENTS, CAPITALS,
)


def _build_membership_questions() -> list[tuple[list[str], str, list[str]]]:
    """Build all membership questions: category -> member."""
    questions = []

    # Taxonomy: "mammal includes ?" -> cat (from many options)
    all_members = []
    for members in CATEGORIES.values():
        all_members.extend(members)

    for category, members in CATEGORIES.items():
        for member in members:
            distractors = [m for m in all_members if m not in members]
            questions.append(
                ([category, "includes"], member, distractors)
            )

    # Continents: "Europe contains ?" -> France
    all_countries = list(CAPITALS.keys())
    for continent, countries in CONTINENTS.items():
        for country in countries:
            distractors = [c for c in all_countries if c not in countries]
            questions.append(
                ([continent, "contains"], country, distractors)
            )

    # Element state: "gas includes ?" -> oxygen
    state_groups: dict[str, list[str]] = {}
    for elem, props in ELEMENTS.items():
        state_groups.setdefault(props["state"], []).append(elem)

    all_elements = list(ELEMENTS.keys())
    for state, elems in state_groups.items():
        for elem in elems:
            distractors = [e for e in all_elements if e not in elems]
            questions.append(
                ([state, "includes"], elem, distractors)
            )

    return questions


class CategoryMembershipEnv(Environment):
    """
    Category membership environment.

    Each round presents a category and 5 candidates. The agent picks
    which one belongs to that category.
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

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        all_questions = _build_membership_questions()

        if difficulty <= 1:
            # Taxonomy only
            categories = set(CATEGORIES.keys())
            self.questions = [q for q in all_questions
                              if q[0][0] in categories]
        elif difficulty <= 2:
            # Add continents
            self.questions = [q for q in all_questions
                              if q[0][1] in ("includes", "contains")]
        else:
            self.questions = all_questions

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        context, correct, distractors = random.choice(self.questions)
        self.context_tokens = list(context)

        self.correct_idx = random.randint(0, 4)
        pool = list(distractors)
        random.shuffle(pool)

        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            elif pool:
                self.options.append(pool.pop())
            else:
                self.options.append(f"unknown{i}")

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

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
