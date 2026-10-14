"""
Number Guessing (Higher/Lower) — Binary search strategy.

A target number is chosen. The agent guesses and gets "higher" or "lower"
feedback. Teaches narrowing a search space, reading environmental feedback,
and efficient information extraction.

The agent sees the history of guesses and feedback as WM tokens.
Optimal strategy is binary search (log2(range) guesses).

Actions: 0-4 map to 5 candidate numbers computed from the current
valid range (evenly spaced).
"""

import random
import torch
from .base import Environment


class NumberGuessingEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_number: int = 100, max_guesses: int = 10,
                 rounds: int = 10):
        self.max_number = max_number
        self.max_guesses = max_guesses
        self.max_rounds = rounds

        self.target = 0
        self.low = 1
        self.high = max_number
        self.guess_count = 0
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.history: list[str] = []
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self._option_values: list[int] = []

    def _new_round(self):
        self.target = random.randint(1, self.max_number)
        self.low = 1
        self.high = self.max_number
        self.guess_count = 0
        self.history = []
        self._setup_guess()

    def _setup_guess(self):
        # Context: game state + history
        self.context_tokens = ["guess", f"range_{self.low}", f"to_{self.high}"]
        if self.history:
            self.context_tokens += self.history[-6:]  # last 3 guess-feedback pairs

        # Options: 5 evenly spaced values in current range
        span = self.high - self.low
        if span <= 0:
            self._option_values = [self.low] * 5
        elif span < 5:
            vals = list(range(self.low, self.high + 1))
            while len(vals) < 5:
                vals.append(vals[-1])
            self._option_values = vals[:5]
        else:
            step = span / 4
            self._option_values = [
                int(self.low + i * step) for i in range(5)]

        self.options = [str(v) for v in self._option_values]

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        guess = self._option_values[action] if action < len(self._option_values) else self.low
        self.guess_count += 1

        if guess == self.target:
            # Correct! Bonus for fewer guesses
            efficiency = max(0, self.max_guesses - self.guess_count) / self.max_guesses
            reward = 2.0 + 2.0 * efficiency
            self.correct_count += 1
            self.total_count += 1
            self.round += 1

            if self.round < self.max_rounds:
                self._new_round()

        elif self.guess_count >= self.max_guesses:
            # Out of guesses
            reward = -1.0
            self.total_count += 1
            self.round += 1

            if self.round < self.max_rounds:
                self._new_round()

        else:
            # Feedback
            if guess < self.target:
                feedback = "higher"
                self.low = max(self.low, guess + 1)
            else:
                feedback = "lower"
                self.high = min(self.high, guess - 1)

            self.history.extend([str(guess), feedback])
            reward = 0.1  # small reward for narrowing
            self._setup_guess()

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": guess == self.target,
            "accuracy": accuracy,
            "guesses_used": self.guess_count,
            "rounds_completed": self.round,
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
