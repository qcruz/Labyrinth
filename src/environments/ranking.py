"""
Ranking — Pick the correct item from a variable-sized list.

Exercises variable-width with 3, 4, 6, or 7 options per round.
Each round: "Which [property] is [superlative]?" with N candidates.

Property types:
  - Numeric comparison (population, area, height)
  - Alphabetical ordering (first/last alphabetically)
  - Chronological ordering (earliest/latest year)

Actions: 0 to N-1 (select from variable option count)
"""

import random
import torch
from .base import Environment


NUMERIC_POOLS = {
    "population": [
        ("China", 1400), ("India", 1380), ("USA", 330), ("Indonesia", 270),
        ("Pakistan", 220), ("Brazil", 210), ("Nigeria", 200), ("Bangladesh", 170),
        ("Russia", 145), ("Mexico", 130), ("Japan", 125), ("Germany", 83),
        ("France", 67), ("UK", 67), ("Italy", 60), ("Canada", 38),
    ],
    "area": [
        ("Russia", 17098), ("Canada", 9985), ("USA", 9834), ("China", 9597),
        ("Brazil", 8516), ("Australia", 7692), ("India", 3287), ("Argentina", 2780),
        ("Kazakhstan", 2725), ("Algeria", 2382), ("Sudan", 1886), ("Mexico", 1964),
    ],
    "height": [
        ("Everest", 8849), ("K2", 8611), ("Kangchenjunga", 8586),
        ("Lhotse", 8516), ("Makalu", 8485), ("Cho_Oyu", 8188),
        ("Dhaulagiri", 8167), ("Manaslu", 8163), ("Nanga_Parbat", 8126),
        ("Annapurna", 8091), ("Denali", 6190), ("Kilimanjaro", 5895),
    ],
}

YEAR_POOLS = [
    ("wheel", -3500), ("writing", -3200), ("iron_smelting", -1200),
    ("printing_press", 1440), ("telescope", 1608), ("steam_engine", 1712),
    ("telephone", 1876), ("light_bulb", 1879), ("airplane", 1903),
    ("television", 1927), ("computer", 1945), ("internet", 1969),
    ("smartphone", 2007),
]

ALPHA_POOLS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
    "golf", "hotel", "india", "juliet", "kilo", "lima",
    "mike", "november", "oscar", "papa", "quebec", "romeo",
]


class RankingEnv(Environment):
    """
    Variable-width ranking environment.

    Each round presents 3-7 options; agent picks the one matching
    the superlative (largest, smallest, earliest, etc.).
    """

    OBS_SIZE = 32

    def __init__(self, difficulty: int = 1, rounds: int = 50):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self._current_num_options: int = 3

        # Option count ranges by difficulty
        if difficulty <= 1:
            self._option_range = (3, 4)
        elif difficulty <= 2:
            self._option_range = (3, 6)
        else:
            self._option_range = (3, 7)

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self):
        self._current_num_options = random.randint(*self._option_range)
        n = self._current_num_options

        ptype = random.choice(["numeric", "year", "alpha"])

        if ptype == "numeric":
            prop = random.choice(list(NUMERIC_POOLS.keys()))
            pool = NUMERIC_POOLS[prop]
            selected = random.sample(pool, min(n, len(pool)))
            direction = random.choice(["largest", "smallest"])

            if direction == "largest":
                correct_item = max(selected, key=lambda x: x[1])
            else:
                correct_item = min(selected, key=lambda x: x[1])

            self.context_tokens = ["which", "has", direction, prop]
            random.shuffle(selected)
            self.options = [item[0] for item in selected]
            self.correct_idx = self.options.index(correct_item[0])

        elif ptype == "year":
            selected = random.sample(YEAR_POOLS, min(n, len(YEAR_POOLS)))
            direction = random.choice(["earliest", "latest"])

            if direction == "earliest":
                correct_item = min(selected, key=lambda x: x[1])
            else:
                correct_item = max(selected, key=lambda x: x[1])

            self.context_tokens = ["which", "invention", "is", direction]
            random.shuffle(selected)
            self.options = [item[0] for item in selected]
            self.correct_idx = self.options.index(correct_item[0])

        else:  # alpha
            selected = random.sample(ALPHA_POOLS, min(n, len(ALPHA_POOLS)))
            direction = random.choice(["first", "last"])

            if direction == "first":
                correct = min(selected)
            else:
                correct = max(selected)

            self.context_tokens = ["which", "comes", direction, "alphabetically"]
            random.shuffle(selected)
            self.options = list(selected)
            self.correct_idx = self.options.index(correct)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)
        info = {"correct": correct, "accuracy": accuracy,
                "num_options": self._current_num_options}

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self._current_num_options

    def render(self, screen=None) -> None:
        pass
