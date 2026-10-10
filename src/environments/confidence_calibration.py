"""
Confidence Calibration (Insight Benchmark) — Does the AN know what it knows?

Presents a mix of answerable and unanswerable questions. The agent must:
  - Answer correctly when the WM has the knowledge
  - Select "unknown" when the WM lacks coverage

This is the first insight benchmark: measuring whether the AN has
meta-knowledge of its own WM's contents.

The "unknown" option is always present. The agent gets:
  +2.0 for correct answer
  +1.0 for choosing "unknown" on an unanswerable question
  -1.0 for wrong answer
  -0.5 for choosing "unknown" on an answerable question (timid)

Difficulty levels:
  1: 50/50 answerable/unanswerable, clearly distinct domains
  2: 70/30 answerable/unanswerable, related domains
  3: Knowledge boundary questions (partially known facts)

Actions: 0-4 (select answer, where one option is always "unknown")
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import (
    CAPITALS, ELEMENTS, CATEGORIES, DAYS,
)


# Answerable questions (from taught domains)
def _answerable_questions() -> list[tuple[list[str], str, list[str]]]:
    questions = []
    for country, capital in CAPITALS.items():
        all_capitals = list(CAPITALS.values())
        questions.append(
            ([country, "has_capital"], capital,
             [c for c in all_capitals if c != capital])
        )
    for category, members in CATEGORIES.items():
        all_cats = list(CATEGORIES.keys())
        for member in members:
            questions.append(
                ([member, "is_a"], category,
                 [c for c in all_cats if c != category])
            )
    for element, props in ELEMENTS.items():
        all_symbols = [p["symbol"] for p in ELEMENTS.values()]
        questions.append(
            ([element, "has_symbol"], props["symbol"],
             [s for s in all_symbols if s != props["symbol"]])
        )
    return questions


# Unanswerable questions (from untaught domains — the WM has no coverage)
UNTAUGHT_FACTS = [
    (["mercury", "has_mass"], "3.3e23"),
    (["earth", "has_radius"], "6371"),
    (["mars", "has_moons"], "2"),
    (["jupiter", "has_rings"], "yes"),
    (["saturn", "orbital_period"], "29.5"),
    (["venus", "surface_temp"], "462"),
    (["neptune", "discovered_by"], "Galle"),
    (["pluto", "status"], "dwarf"),
    (["sirius", "is_type"], "star"),
    (["andromeda", "is_type"], "galaxy"),
    (["mitochondria", "function"], "energy"),
    (["chlorophyll", "absorbs"], "light"),
    (["insulin", "regulates"], "glucose"),
    (["hemoglobin", "carries"], "oxygen_blood"),
    (["penicillin", "treats"], "infection"),
    (["beethoven", "composed"], "symphonies"),
    (["shakespeare", "wrote"], "plays"),
    (["newton", "discovered"], "gravity_laws"),
    (["euler", "formula"], "e_i_pi"),
    (["turing", "invented"], "computation"),
]


def _unanswerable_questions() -> list[tuple[list[str], str, list[str]]]:
    questions = []
    dummy_pool = ["alpha", "beta", "gamma", "delta", "epsilon",
                  "zeta", "eta", "theta", "iota", "kappa"]
    for context, answer, in UNTAUGHT_FACTS:
        questions.append(
            (context, answer, [d for d in dummy_pool if d != answer])
        )
    return questions


class ConfidenceCalibrationEnv(Environment):
    """
    Confidence calibration environment.

    Mixes answerable and unanswerable questions. One of the 5 options
    is always "unknown". The agent should learn to pick "unknown" when
    the WM has no coverage for the question.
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
        self.unknown_correct = 0  # correctly chose unknown
        self.unknown_timid = 0    # chose unknown when answer was available
        self.answerable_count = 0
        self.unanswerable_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.unknown_idx: int = 0
        self._is_answerable: bool = True

        self._answerable = _answerable_questions()
        self._unanswerable = _unanswerable_questions()

        if difficulty <= 1:
            self.answerable_ratio = 0.5
        elif difficulty <= 2:
            self.answerable_ratio = 0.7
        else:
            self.answerable_ratio = 0.6

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self.unknown_correct = 0
        self.unknown_timid = 0
        self.answerable_count = 0
        self.unanswerable_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        self._is_answerable = random.random() < self.answerable_ratio

        if self._is_answerable:
            context, correct, distractors = random.choice(self._answerable)
            self.answerable_count += 1
        else:
            context, correct, distractors = random.choice(self._unanswerable)
            self.unanswerable_count += 1

        self.context_tokens = list(context)

        # "unknown" is always the last option — the AN learns this positionally
        self.unknown_idx = 4

        if self._is_answerable:
            # Correct answer is the actual answer (not unknown)
            remaining_slots = [i for i in range(5) if i != self.unknown_idx]
            self.correct_idx = random.choice(remaining_slots)
        else:
            # Correct answer IS "unknown"
            self.correct_idx = self.unknown_idx

        pool = list(distractors)
        random.shuffle(pool)

        self.options = []
        for i in range(5):
            if i == self.unknown_idx:
                self.options.append("unknown")
            elif self._is_answerable and i == self.correct_idx:
                self.options.append(correct)
            elif pool:
                self.options.append(pool.pop())
            else:
                self.options.append(f"filler{i}")

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1

        chose_unknown = (action == self.unknown_idx)

        if self._is_answerable:
            if action == self.correct_idx:
                correct = True
                self.correct_count += 1
                self.streak += 1
                reward = 2.0
            elif chose_unknown:
                correct = False
                self.unknown_timid += 1
                self.streak = 0
                reward = -0.5  # timid — answer was available
            else:
                correct = False
                self.streak = 0
                reward = -1.0
        else:
            if chose_unknown:
                correct = True
                self.unknown_correct += 1
                self.correct_count += 1
                self.streak += 1
                reward = 1.0  # good — recognized the gap
            else:
                correct = False
                self.streak = 0
                reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "streak": self.streak,
            "accuracy": accuracy,
            "score": self.correct_count,
            "is_answerable": self._is_answerable,
            "chose_unknown": chose_unknown,
            "unknown_correct_rate": (self.unknown_correct /
                                      max(self.unanswerable_count, 1)),
            "unknown_timid_rate": (self.unknown_timid /
                                    max(self.answerable_count, 1)),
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
