"""
Sequence Completion — Predict the next item in an ordered sequence.

The agent sees a partial ordered sequence and must predict what comes
next. Tests ordinal pattern recognition across different domains:
  - Days: Monday, Tuesday, Wednesday -> ?
  - Months: January, February, March -> ?
  - Numbers: 2, 4, 6 -> ?
  - Alphabet patterns: a, b, c -> ?

This differs from FactsQA's temporal questions because the agent sees
multiple sequential items as context, not just "X followed_by ?".
The WM must chain multiple "followed_by" relations.

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import DAYS, MONTHS


# Number sequences (arithmetic progressions)
def _number_sequences(max_val: int = 20) -> list[tuple[list[str], str, list[str]]]:
    """Generate arithmetic sequence completion problems."""
    questions = []
    for start in range(0, max_val - 3):
        for step in [1, 2, 3, 5]:
            seq = [start + i * step for i in range(4)]
            if seq[-1] > max_val * 2:
                continue
            context = [str(x) for x in seq[:-1]]
            correct = str(seq[-1])
            # Distractors: nearby wrong answers
            distractors = []
            for offset in [-2, -1, 1, 2, 3, -3]:
                d = seq[-1] + offset
                if d >= 0 and str(d) != correct:
                    distractors.append(str(d))
            if len(distractors) >= 4:
                questions.append((context, correct, distractors))
    return questions


class SequenceCompletionEnv(Environment):
    """
    Sequence completion environment.

    Each round presents 3+ items from an ordered sequence and 5 options
    for what comes next. Tests pattern continuation.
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

        self.questions: list[tuple[list[str], str, list[str]]] = []
        self._build_questions()

    def _build_questions(self) -> None:
        # Day sequences: 3 consecutive days -> predict 4th
        for i in range(len(DAYS)):
            context = [DAYS[(i + j) % len(DAYS)] for j in range(3)]
            correct = DAYS[(i + 3) % len(DAYS)]
            distractors = [d for d in DAYS if d != correct]
            self.questions.append((context, correct, distractors))

        # Month sequences: 3 consecutive months -> predict 4th
        for i in range(len(MONTHS)):
            context = [MONTHS[(i + j) % len(MONTHS)] for j in range(3)]
            correct = MONTHS[(i + 3) % len(MONTHS)]
            distractors = [m for m in MONTHS if m != correct]
            self.questions.append((context, correct, distractors))

        if self.difficulty >= 2:
            # Number sequences
            self.questions.extend(_number_sequences(max_val=20))

        if self.difficulty >= 3:
            # Longer number sequences
            self.questions.extend(_number_sequences(max_val=40))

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

    def get_context_tokens(self) -> list[str]:
        # Raw sequence context — no reformatting. The AN must learn to
        # use position-invariant signals when the format doesn't match
        # the taught [X, followed_by, Y] structure.
        return self.context_tokens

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
