"""
Gap Detection (Insight Benchmark) — Can the AN identify what it knows?

Presents 5 questions as options. The agent must pick a question it CAN answer
(one where the WM has coverage). This tests meta-knowledge of WM contents —
the agent must recognize which domains its WM covers.

Reward structure:
  +2.0 for picking an answerable question
  -1.0 for picking an unanswerable question

Difficulty levels:
  1: 1 answerable + 4 unanswerable (clear signal)
  2: 2 answerable + 3 unanswerable (partial coverage)
  3: 3 answerable + 2 unanswerable (most are answerable)

Actions: 0-4 (select which question the agent can answer)
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import (
    CAPITALS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


# Answerable question templates (from taught domains)
def _answerable_pool() -> list[tuple[list[str], str]]:
    """Return (question_tokens, domain_label) pairs for answerable questions."""
    pool = []
    for country, capital in CAPITALS.items():
        pool.append(([country, "has_capital"], "geography"))
    for category, members in CATEGORIES.items():
        for member in members[:2]:
            pool.append(([member, "is_a"], "taxonomy"))
    for element, props in ELEMENTS.items():
        pool.append(([element, "has_symbol"], "science"))
    for i, day in enumerate(DAYS[:-1]):
        pool.append(([day, "followed_by"], "temporal"))
    return pool


# Unanswerable question templates (domains NOT in the WM)
UNTAUGHT_DOMAINS = [
    (["{planet}", "has_mass"], ["mercury", "venus", "mars", "jupiter", "saturn", "neptune"]),
    (["{body}", "orbital_period"], ["earth", "mars", "jupiter", "saturn", "neptune", "pluto"]),
    (["{person}", "born_in"], ["newton", "einstein", "darwin", "galileo", "curie", "turing"]),
    (["{person}", "discovered"], ["newton", "einstein", "darwin", "galileo", "curie", "pasteur"]),
    (["{work}", "composed_by"], ["symphony5", "moonlight", "requiem", "bohemian", "imagine"]),
    (["{city}", "population"], ["london", "mumbai", "shanghai", "lagos", "seoul", "lima"]),
    (["{material}", "melting_point"], ["glass", "plastic", "steel", "aluminum", "titanium"]),
    (["{language}", "spoken_in"], ["mandarin", "hindi", "swahili", "portuguese", "arabic"]),
    (["{disease}", "caused_by"], ["malaria", "cholera", "typhoid", "dengue", "plague"]),
    (["{mountain}", "height"], ["everest", "k2", "kangchenjunga", "lhotse", "makalu"]),
]


def _unanswerable_pool() -> list[tuple[list[str], str]]:
    """Return (question_tokens, domain_label) pairs for unanswerable questions."""
    pool = []
    for template, entities in UNTAUGHT_DOMAINS:
        for entity in entities:
            tokens = [entity if t.startswith("{") else t for t in template]
            pool.append((tokens, "untaught"))
    return pool


class GapDetectionEnv(Environment):
    """
    Gap detection environment.

    Each round presents 5 questions as options. The agent must pick one
    it can answer — one where the WM has knowledge coverage.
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
        self.options: list[list[str]] = []
        self.answerable_indices: list[int] = []

        self._answerable = _answerable_pool()
        self._unanswerable = _unanswerable_pool()

        if difficulty <= 1:
            self.num_answerable = 1
        elif difficulty <= 2:
            self.num_answerable = 2
        else:
            self.num_answerable = 3

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        self.context_tokens = ["which", "can", "you", "answer"]

        num_ans = self.num_answerable
        num_unans = 5 - num_ans

        answerable = random.sample(self._answerable, min(num_ans, len(self._answerable)))
        unanswerable = random.sample(self._unanswerable, min(num_unans, len(self._unanswerable)))

        # Build options list and track which are answerable
        items = [(q, True) for q, _ in answerable] + [(q, False) for q, _ in unanswerable]
        random.shuffle(items)

        self.options = []
        self.answerable_indices = []
        for i, (q_tokens, is_ans) in enumerate(items):
            self.options.append(q_tokens)
            if is_ans:
                self.answerable_indices.append(i)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return self.options

    def get_context_tokens(self) -> list[str]:
        # Use all option tokens as context — the WM will give higher signal
        # for options whose tokens appear in taught sequences
        flat = []
        for opt in self.options:
            flat.extend(opt)
        return flat

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1

        correct = action in self.answerable_indices

        if correct:
            self.correct_count += 1
            self.streak += 1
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
            "num_answerable": len(self.answerable_indices),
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
