"""
Advanced Math — Multi-step arithmetic, word problems, and algebra.

Extends beyond TokenMath with:
  d1: Two-step arithmetic (a + b - c, a * b + c)
  d2: Word problems ("Alice has 5 apples, gives 2, how many left?")
  d3: Simple algebra ("x + 3 = 7, what is x?"), fractions, percentages

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment


def _two_step_problems() -> list[tuple[list[str], int, list[int]]]:
    """Generate two-step arithmetic problems."""
    problems = []
    for _ in range(50):
        a, b, c = random.randint(1, 20), random.randint(1, 15), random.randint(1, 10)
        op1 = random.choice(["+", "-", "*"])
        op2 = random.choice(["+", "-"])

        if op1 == "+":
            mid = a + b
        elif op1 == "-":
            mid = a - b
        else:
            mid = a * b

        if op2 == "+":
            answer = mid + c
        else:
            answer = mid - c

        context = [str(a), op1, str(b), op2, str(c)]
        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            d = answer + random.randint(-10, 10)
            if d != answer:
                distractors.add(d)
            attempts += 1
        problems.append((context, answer, list(distractors)[:4]))
    return problems


def _word_problems() -> list[tuple[list[str], int, list[int]]]:
    """Generate simple word problems."""
    names = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    items = ["apples", "books", "coins", "cards", "marbles"]
    problems = []

    for _ in range(30):
        name = random.choice(names)
        item = random.choice(items)

        ptype = random.choice(["give", "receive", "combine", "split"])

        if ptype == "give":
            start = random.randint(5, 20)
            give = random.randint(1, start - 1)
            answer = start - give
            context = [name, "has", str(start), item, "gives", str(give), "away",
                       "how", "many", item, "left"]
        elif ptype == "receive":
            start = random.randint(3, 15)
            receive = random.randint(1, 10)
            answer = start + receive
            context = [name, "has", str(start), item, "gets", str(receive), "more",
                       "how", "many", item, "total"]
        elif ptype == "combine":
            a = random.randint(3, 15)
            b = random.randint(3, 15)
            answer = a + b
            name2 = random.choice([n for n in names if n != name])
            context = [name, "has", str(a), item, name2, "has", str(b), item,
                       "how", "many", item, "together"]
        else:  # split
            total = random.randint(6, 20)
            parts = random.choice([2, 3])
            answer = total // parts
            context = [name, "splits", str(total), item, "into", str(parts),
                       "equal", "groups", "how", "many", "per", "group"]

        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            d = answer + random.randint(-10, 10)
            if d != answer and d >= 0:
                distractors.add(d)
            attempts += 1
        problems.append((context, answer, list(distractors)[:4]))

    return problems


def _algebra_problems() -> list[tuple[list[str], int, list[int]]]:
    """Generate simple algebra problems."""
    problems = []

    for _ in range(30):
        ptype = random.choice(["solve_x", "percentage", "fraction"])

        if ptype == "solve_x":
            x = random.randint(1, 20)
            b = random.randint(1, 15)
            op = random.choice(["+", "-", "*"])
            if op == "+":
                result = x + b
                context = ["x", "+", str(b), "=", str(result), "what", "is", "x"]
            elif op == "-":
                result = x - b
                context = ["x", "-", str(b), "=", str(result), "what", "is", "x"]
            else:
                result = x * b
                context = ["x", "*", str(b), "=", str(result), "what", "is", "x"]
            answer = x

        elif ptype == "percentage":
            whole = random.choice([10, 20, 50, 100, 200])
            pct = random.choice([10, 20, 25, 50, 75])
            answer = whole * pct // 100
            context = ["what", "is", str(pct), "percent", "of", str(whole)]

        else:  # fraction
            num = random.randint(1, 5)
            den = random.choice([2, 3, 4, 5])
            whole = den * random.randint(2, 10)
            answer = whole * num // den
            context = [str(num), "/", str(den), "of", str(whole), "is", "what"]

        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            d = answer + random.randint(-10, 10)
            if d != answer and d >= 0:
                distractors.add(d)
            attempts += 1
        problems.append((context, answer, list(distractors)[:4]))

    return problems


class AdvancedMathEnv(Environment):
    """
    Multi-step math, word problems, and simple algebra.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 50):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        self._rebuild_problems()

    def _rebuild_problems(self):
        if self.difficulty <= 1:
            self.problems = _two_step_problems()
        elif self.difficulty <= 2:
            self.problems = _two_step_problems() + _word_problems()
        else:
            self.problems = (_two_step_problems() + _word_problems()
                             + _algebra_problems())

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._rebuild_problems()
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self):
        context, answer, distractors = random.choice(self.problems)
        self.context_tokens = list(context)

        self.correct_idx = random.randint(0, 4)
        self.options = []
        pool = [str(d) for d in distractors]
        random.shuffle(pool)

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(str(answer))
            else:
                if pool:
                    self.options.append(pool.pop())
                else:
                    self.options.append(str(answer + random.randint(1, 10)))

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
