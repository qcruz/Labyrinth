"""
Coin Prediction — Pattern detection in sequences.

A biased coin flips with hidden patterns. The agent must predict the
next flip by detecting patterns in the sequence history.

Patterns:
  - "biased": 70% heads
  - "alternating": HTHTHTHT...
  - "streak": runs of 3-5 same, then switch
  - "fibonacci": HH T HHH T HHHHH T ... (Fibonacci-length runs)
  - "mixed": rotates through patterns every 10 flips

The agent sees recent flip history as WM tokens and predicts next.
Teaches sequence pattern recognition and probabilistic reasoning.

Actions: 0=heads, 1=tails, 2=heads_confident, 3=tails_confident, 4=skip
  confident = higher reward if correct, higher penalty if wrong
  skip = small negative (opportunity cost)
"""

import random
import torch
from .base import Environment


class CoinPredictionEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, pattern: str = "mixed", max_flips: int = 50):
        self.pattern_type = pattern
        self.max_flips = max_flips

        self.flip_count = 0
        self.correct_count = 0
        self.confident_correct = 0
        self.confident_total = 0
        self.total_count = 0
        self.skips = 0

        self.history: list[str] = []
        self.context_tokens: list[str] = []
        self.options: list[str] = []

        self._patterns = ["biased", "alternating", "streak", "fibonacci"]
        self._pattern_idx = 0
        self._current_pattern = "biased"
        self._streak_count = 0
        self._streak_target = 3
        self._streak_current = "H"
        self._fib_a = 1
        self._fib_b = 1
        self._fib_pos = 0
        self._fib_current = "H"

    def _next_flip(self) -> str:
        p = self._current_pattern

        if p == "biased":
            return "H" if random.random() < 0.7 else "T"

        elif p == "alternating":
            if not self.history:
                return "H"
            return "T" if self.history[-1] == "H" else "H"

        elif p == "streak":
            self._streak_count += 1
            if self._streak_count >= self._streak_target:
                self._streak_count = 0
                self._streak_target = random.randint(3, 5)
                self._streak_current = "T" if self._streak_current == "H" else "H"
            return self._streak_current

        elif p == "fibonacci":
            self._fib_pos += 1
            if self._fib_pos > self._fib_b:
                self._fib_pos = 1
                old_b = self._fib_b
                self._fib_b = self._fib_a + self._fib_b
                self._fib_a = old_b
                self._fib_current = "T" if self._fib_current == "H" else "H"
            return self._fib_current

        return random.choice(["H", "T"])

    def reset(self) -> torch.Tensor:
        self.flip_count = 0
        self.correct_count = 0
        self.confident_correct = 0
        self.confident_total = 0
        self.total_count = 0
        self.skips = 0
        self.history = []

        self._streak_count = 0
        self._streak_target = random.randint(3, 5)
        self._streak_current = "H"
        self._fib_a = 1
        self._fib_b = 1
        self._fib_pos = 0
        self._fib_current = "H"

        if self.pattern_type == "mixed":
            self._current_pattern = self._patterns[
                self._pattern_idx % len(self._patterns)]
            self._pattern_idx += 1
        else:
            self._current_pattern = self.pattern_type

        self._setup_prediction()
        return torch.zeros(self.OBS_SIZE)

    def _setup_prediction(self):
        recent = self.history[-10:] if self.history else ["start"]
        self.context_tokens = ["coin", "predict"] + recent
        self.options = ["heads", "tails", "heads_confident",
                        "tails_confident", "skip"]

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.flip_count += 1

        actual = self._next_flip()
        self.history.append(actual)

        # Mixed mode: rotate pattern every 10 flips
        if self.pattern_type == "mixed" and self.flip_count % 10 == 0:
            self._pattern_idx += 1
            self._current_pattern = self._patterns[
                self._pattern_idx % len(self._patterns)]
            # Reset pattern state
            self._streak_count = 0
            self._streak_target = random.randint(3, 5)
            self._streak_current = actual
            self._fib_a = 1
            self._fib_b = 1
            self._fib_pos = 0
            self._fib_current = actual

        chosen = self.options[action]

        if chosen == "skip":
            reward = -0.1
            self.skips += 1
            correct = False
        else:
            is_confident = "confident" in chosen
            predicted = "H" if "heads" in chosen else "T"
            correct = (predicted == actual)

            if is_confident:
                self.confident_total += 1
                if correct:
                    reward = 2.0
                    self.confident_correct += 1
                else:
                    reward = -1.5
            else:
                if correct:
                    reward = 1.0
                else:
                    reward = -0.5

            if correct:
                self.correct_count += 1
            self.total_count += 1

        done = self.flip_count >= self.max_flips
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "accuracy": accuracy,
            "actual": actual,
            "pattern": self._current_pattern,
            "confident_accuracy": (self.confident_correct /
                                   max(self.confident_total, 1)),
            "skips": self.skips,
        }

        if not done:
            self._setup_prediction()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
