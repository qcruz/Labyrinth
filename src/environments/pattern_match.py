"""
PatternMatch — Pattern recognition and matching (ControlEnv version)

The agent sees a target pattern as context tokens and must pick which
option matches it. Tests perceptual discrimination via WM signals.

Difficulty:
  1: patterns length 4, differ in 2+ positions (easy, 2 options)
  2: patterns length 4, differ in 1+ positions (3 options)
  3: patterns length 6, differ in 1+ positions (4 options)
"""

import random
from .control_env import ControlEnv


# Pattern values as tokens
PAT_TOKENS = ["red", "blue", "green", "yellow"]


class PatternMatchEnv(ControlEnv):
    """Pattern recognition: match target pattern to one of N candidates."""

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 6):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(3, difficulty))
        self.pat_len = 6 if self.difficulty >= 3 else 4
        self.min_diff = 2 if self.difficulty <= 1 else 1
        self.max_rounds = max_rounds

        self._answer_options: list[list[str]] = []
        self._answer_correct_idx: int = 0
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        target = [random.choice(PAT_TOKENS) for _ in range(self.pat_len)]

        n_opts = min(1 + self.difficulty, 5)
        self._answer_correct_idx = random.randint(0, n_opts - 1)
        self._answer_options = []
        for i in range(n_opts):
            if i == self._answer_correct_idx:
                self._answer_options.append(list(target))
            else:
                self._answer_options.append(self._make_distractor(target))

        # Context: "match:" + target pattern tokens
        self.context_tokens = ["match:"] + target
        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

    def _make_distractor(self, target: list[str]) -> list[str]:
        """Create a pattern differing from target in >= min_diff positions."""
        for _ in range(50):
            distractor = list(target)
            positions = list(range(self.pat_len))
            random.shuffle(positions)
            num_flips = random.randint(self.min_diff,
                                       max(self.min_diff, self.pat_len // 2))
            for pos in positions[:num_flips]:
                choices = [v for v in PAT_TOKENS if v != target[pos]]
                distractor[pos] = random.choice(choices)

            diff = sum(1 for a, b in zip(distractor, target) if a != b)
            if diff >= self.min_diff:
                return distractor
        distractor = list(target)
        distractor[0] = random.choice([v for v in PAT_TOKENS if v != target[0]])
        return distractor

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return pattern options as flat strings for scoring."""
        flat = [" ".join(opt) for opt in self._answer_options]
        return flat, self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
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
