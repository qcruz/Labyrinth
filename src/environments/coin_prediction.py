"""
Coin Prediction — Pattern detection in sequences via control tokens.

A biased coin flips with hidden patterns. The agent must predict the
next flip by detecting patterns in the sequence history.

Patterns:
  - "biased": 70% heads
  - "alternating": HTHTHTHT...
  - "streak": runs of 3-5 same, then switch
  - "fibonacci": HH T HHH T HHHHH T ... (Fibonacci-length runs)
  - "mixed": rotates through patterns every 10 flips

Actions: Control tokens only. Predictions via optionState:
  heads, tails, heads_confident, tails_confident, skip
"""

import random
import torch
from .control_env import ControlEnv


class CoinPredictionEnv(ControlEnv):

    def __init__(self, pattern: str = "mixed", max_flips: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_flips * max_steps_per_round)
        self.pattern_type = pattern
        self.max_rounds = max_flips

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

        self.history: list[str] = []
        self._next_actual: str = "H"
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.confident_correct = 0
        self.confident_total = 0
        self.skips = 0

    def _compute_next_flip(self) -> str:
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

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.confident_correct = 0
        self.confident_total = 0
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

        self._new_question()

    def _new_question(self):
        self._next_actual = self._compute_next_flip()

        recent = self.history[-10:] if self.history else ["start"]
        self.context_tokens = ["coin", "predict"] + recent + ["?"]
        self.working_buffer = list(recent)

        self._answer_options = ["heads", "tails", "heads_confident",
                                "tails_confident", "skip"]
        # Correct = confident match of actual outcome
        if self._next_actual == "H":
            self._answer_correct_idx = 2  # heads_confident
        else:
            self._answer_correct_idx = 3  # tails_confident

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        actual = self._next_actual
        self.history.append(actual)

        # Rotate pattern in mixed mode
        if self.pattern_type == "mixed" and len(self.history) % 10 == 0:
            self._pattern_idx += 1
            self._current_pattern = self._patterns[
                self._pattern_idx % len(self._patterns)]
            self._streak_count = 0
            self._streak_target = random.randint(3, 5)
            self._streak_current = actual
            self._fib_a = 1
            self._fib_b = 1
            self._fib_pos = 0
            self._fib_current = actual

        if option == "skip":
            reward = -0.1
            self.skips += 1
            correct = False
        else:
            is_confident = "confident" in option
            predicted = "H" if "heads" in option else "T"
            correct = (predicted == actual)

            if is_confident:
                self.confident_total += 1
                if correct:
                    reward = 2.0
                    self.confident_correct += 1
                else:
                    reward = -1.5
            else:
                reward = 1.0 if correct else -0.5

            if correct:
                self.correct_count += 1
            self.total_count += 1

        info["correct"] = correct
        info["actual"] = actual
        info["pattern"] = self._current_pattern

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["skips"] = self.skips
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
