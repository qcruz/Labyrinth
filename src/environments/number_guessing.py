"""
Number Guessing (Higher/Lower) — Binary search strategy via control tokens.

A target number is chosen. The agent guesses and gets "higher" or "lower"
feedback. Teaches narrowing a search space, reading environmental feedback,
and efficient information extraction.

The agent sees the history of guesses and feedback as WM tokens.
Optimal strategy is binary search (log2(range) guesses).

Actions: Control tokens only. Content selection via optionState:
  5 candidate numbers computed from the current valid range (evenly spaced).
"""

import random
import torch
from .control_env import ControlEnv


class NumberGuessingEnv(ControlEnv):

    def __init__(self, max_number: int = 100, max_guesses: int = 10,
                 rounds: int = 10, max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_guesses * max_steps_per_round)
        self.max_number = max_number
        self.max_guesses = max_guesses
        self.max_rounds = rounds

        self.target = 0
        self.low = 1
        self.high = max_number
        self.guess_count = 0
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

        self.history: list[str] = []
        self._answer_options: list[str] = []
        self._option_values: list[int] = []
        self._answer_correct_idx: int = 0

    def _new_round(self):
        self.target = random.randint(1, self.max_number)
        self.low = 1
        self.high = self.max_number
        self.guess_count = 0
        self.history = []
        self._new_question()

    def _new_question(self):
        self.context_tokens = ["guess", f"range_{self.low}", f"to_{self.high}"]
        if self.history:
            self.context_tokens += self.history[-6:]
        self.context_tokens.append("?")
        self.working_buffer = list(self.context_tokens[:-1])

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

        self._answer_options = [str(v) for v in self._option_values]

        # Correct = closest to midpoint (binary search optimal)
        mid = (self.low + self.high) // 2
        best_dist = float('inf')
        self._answer_correct_idx = 0
        for i, v in enumerate(self._option_values):
            dist = abs(v - mid)
            if dist < best_dist:
                best_dist = dist
                self._answer_correct_idx = i

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        guess = self._option_values[idx] if idx < len(self._option_values) else self.low
        self.guess_count += 1

        if guess == self.target:
            efficiency = max(0, self.max_guesses - self.guess_count) / self.max_guesses
            reward = 2.0 + 2.0 * efficiency
            self.correct_count += 1
            self.total_count += 1
            self.round_num += 1
            info["correct"] = True
            info["guesses_used"] = self.guess_count

            if self.round_num < self.max_rounds:
                self._new_round()
            else:
                self.submitted = True

        elif self.guess_count >= self.max_guesses:
            reward = -1.0
            self.total_count += 1
            self.round_num += 1
            info["correct"] = False
            info["guesses_used"] = self.guess_count

            if self.round_num < self.max_rounds:
                self._new_round()
            else:
                self.submitted = True

        else:
            # Feedback — not a round end
            if guess < self.target:
                feedback = "higher"
                self.low = max(self.low, guess + 1)
            else:
                feedback = "lower"
                self.high = min(self.high, guess - 1)

            self.history.extend([str(guess), feedback])
            reward = 0.1
            info["feedback"] = feedback
            self._new_question()

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
