"""
True/False — Statement verification with 2 options.

First environment to exercise variable-width (N=2).
Presents a factual statement; agent picks True or False.

Statement types:
  d1: Simple facts ("The capital of France is Paris" → True)
  d2: Negations and near-misses ("The capital of France is London" → False)
  d3: Tricky/subtle ("The Nile is the longest river" → True,
                      "The Amazon is the longest river" → False)

Actions: 0 = True, 1 = False
"""

import random
import torch
from .base import Environment


def _simple_statements() -> list[tuple[list[str], bool]]:
    """Straightforward true/false facts."""
    return [
        (["the", "capital", "of", "France", "is", "Paris"], True),
        (["the", "capital", "of", "Japan", "is", "Tokyo"], True),
        (["the", "capital", "of", "Italy", "is", "Rome"], True),
        (["the", "capital", "of", "Germany", "is", "Berlin"], True),
        (["the", "capital", "of", "Spain", "is", "Madrid"], True),
        (["water", "boils", "at", "100", "degrees", "Celsius"], True),
        (["the", "sun", "is", "a", "star"], True),
        (["humans", "have", "206", "bones"], True),
        (["the", "earth", "orbits", "the", "sun"], True),
        (["diamonds", "are", "made", "of", "carbon"], True),
        (["the", "capital", "of", "France", "is", "London"], False),
        (["the", "capital", "of", "Japan", "is", "Beijing"], False),
        (["water", "boils", "at", "50", "degrees", "Celsius"], False),
        (["the", "sun", "is", "a", "planet"], False),
        (["humans", "have", "300", "bones"], False),
        (["the", "moon", "orbits", "the", "sun"], False),
        (["diamonds", "are", "made", "of", "iron"], False),
        (["the", "earth", "is", "flat"], False),
        (["fish", "breathe", "air"], False),
        (["plants", "grow", "in", "darkness"], False),
    ]


def _negation_statements() -> list[tuple[list[str], bool]]:
    """Statements with negations and near-misses."""
    return [
        (["the", "largest", "ocean", "is", "the", "Pacific"], True),
        (["the", "largest", "ocean", "is", "the", "Atlantic"], False),
        (["the", "smallest", "planet", "is", "Mercury"], True),
        (["the", "smallest", "planet", "is", "Mars"], False),
        (["gold", "is", "a", "metal"], True),
        (["oxygen", "is", "a", "metal"], False),
        (["penguins", "can", "fly"], False),
        (["penguins", "can", "swim"], True),
        (["the", "Amazon", "is", "in", "South", "America"], True),
        (["the", "Amazon", "is", "in", "Africa"], False),
        (["light", "travels", "faster", "than", "sound"], True),
        (["sound", "travels", "faster", "than", "light"], False),
        (["ice", "is", "denser", "than", "water"], False),
        (["ice", "floats", "on", "water"], True),
        (["the", "heart", "pumps", "blood"], True),
        (["the", "liver", "pumps", "blood"], False),
    ]


def _tricky_statements() -> list[tuple[list[str], bool]]:
    """Subtle or commonly confused facts."""
    return [
        (["the", "Nile", "is", "the", "longest", "river"], True),
        (["the", "Amazon", "is", "the", "longest", "river"], False),
        (["Mount", "Everest", "is", "the", "tallest", "mountain"], True),
        (["K2", "is", "the", "tallest", "mountain"], False),
        (["Saturn", "has", "the", "most", "moons"], True),
        (["Jupiter", "has", "the", "most", "moons"], False),
        (["Australia", "is", "both", "country", "and", "continent"], True),
        (["Greenland", "is", "a", "continent"], False),
        (["a", "tomato", "is", "a", "fruit"], True),
        (["a", "tomato", "is", "a", "vegetable"], False),
        (["bats", "are", "mammals"], True),
        (["bats", "are", "birds"], False),
        (["whales", "are", "mammals"], True),
        (["whales", "are", "fish"], False),
        (["glass", "is", "a", "liquid"], False),
        (["glass", "is", "a", "solid"], True),
    ]


class TrueFalseEnv(Environment):
    """
    Statement verification with 2 options (True/False).

    Exercises variable-width: only 2 options instead of the standard 5.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 2

    def __init__(self, difficulty: int = 1, rounds: int = 50):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = ["true", "false"]
        self.correct_idx: int = 0

        self._build_pool()

    def _build_pool(self):
        if self.difficulty <= 1:
            self.statements = _simple_statements()
        elif self.difficulty <= 2:
            self.statements = _simple_statements() + _negation_statements()
        else:
            self.statements = (_simple_statements() + _negation_statements()
                               + _tricky_statements())

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self):
        tokens, is_true = random.choice(self.statements)
        self.context_tokens = list(tokens)
        self.correct_idx = 0 if is_true else 1

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [["true"], ["false"]]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.correct_count += 1
            reward = 1.0
        else:
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)
        info = {"correct": correct, "accuracy": accuracy}

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
