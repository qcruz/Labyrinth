"""
Advanced Math — Multi-step arithmetic, word problems, and algebra via control tokens.

Extends beyond TokenMath with incremental difficulty:
  d1: Single-step add/sub (operands 0-15, bridges from TokenMath)
  d2: Two-step arithmetic (a + b - c, a * b + c)
  d3: Two-step + word problems
  d4: Two-step + word problems + algebra/fractions/percentages
  d5: Three-step arithmetic + harder algebra
  d6-d8: NL phrasing on all problem types
  d9-d10: NL + hardest multi-step + larger operands

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


def _single_step_problems() -> list[tuple[list[str], int, list[int]]]:
    """Generate single-step add/sub problems (bridge from TokenMath).

    Distractors use numbers far from both operands to maximize WM signal
    separation. Numbers adjacent to operands share too many WM sequences.
    """
    problems = []
    for _ in range(50):
        a = random.randint(1, 15)
        b = random.randint(1, 15)
        op = random.choice(["+", "-"])
        answer = a + b if op == "+" else a - b

        context = [str(a), op, str(b)]
        # Avoid numbers close to operands — they share WM co-occurrence
        nearby = {a - 1, a, a + 1, b - 1, b, b + 1, answer}
        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            d = answer + random.choice([-8, -7, -6, -5, 5, 6, 7, 8,
                                         -4, -3, 3, 4])
            if d != answer and d not in nearby:
                distractors.add(d)
            attempts += 1
        # Fall back to any different number if not enough
        while len(distractors) < 4:
            d = answer + random.randint(-10, 10)
            if d != answer:
                distractors.add(d)
        problems.append((context, answer, list(distractors)[:4]))
    return problems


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
        nearby = {a - 1, a, a + 1, b - 1, b, b + 1, c - 1, c, c + 1, answer}
        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            d = answer + random.choice([-10, -8, -7, -6, 6, 7, 8, 10,
                                         -5, -4, 4, 5])
            if d != answer and d not in nearby:
                distractors.add(d)
            attempts += 1
        while len(distractors) < 4:
            d = answer + random.randint(-12, 12)
            if d != answer:
                distractors.add(d)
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
            elif op == "-":
                result = x - b
            else:
                result = x * b
            context = ["x", op, str(b), "=", str(result), "what", "is", "x"]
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


def _three_step_problems() -> list[tuple[list[str], int, list[int]]]:
    """Generate three-step arithmetic problems."""
    problems = []
    for _ in range(50):
        a = random.randint(1, 20)
        b = random.randint(1, 15)
        c = random.randint(1, 10)
        d = random.randint(1, 10)
        ops = [random.choice(["+", "-", "*"]) for _ in range(3)]

        result = a
        for op, val in zip(ops, [b, c, d]):
            if op == "+":
                result = result + val
            elif op == "-":
                result = result - val
            else:
                result = result * val

        context = [str(a), ops[0], str(b), ops[1], str(c), ops[2], str(d)]
        distractors = set()
        attempts = 0
        while len(distractors) < 6 and attempts < 100:
            offset = random.choice([-15, -10, -8, -5, 5, 8, 10, 15])
            d_val = result + offset
            if d_val != result:
                distractors.add(d_val)
            attempts += 1
        while len(distractors) < 4:
            d_val = result + random.randint(-20, 20)
            if d_val != result:
                distractors.add(d_val)
        problems.append((context, result, list(distractors)[:4]))
    return problems


class AdvancedMathEnv(ControlEnv):
    """
    Multi-step math, word problems, and simple algebra via control tokens.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self._nl_mode = difficulty >= 6
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _rebuild_problems(self):
        if self.difficulty <= 1:
            self.problems = _single_step_problems()
        elif self.difficulty <= 2:
            self.problems = _two_step_problems()
        elif self.difficulty <= 3:
            self.problems = _two_step_problems() + _word_problems()
        elif self.difficulty <= 4:
            self.problems = (_two_step_problems() + _word_problems()
                             + _algebra_problems())
        else:
            # D5+: three-step + word + algebra
            self.problems = (_three_step_problems() + _word_problems()
                             + _algebra_problems())

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._rebuild_problems()
        self._new_question()

    def _new_question(self):
        context, answer, distractors = random.choice(self.problems)
        if self._nl_mode:
            self.context_tokens = self._nl_wrap(context)
        else:
            self.context_tokens = list(context) + ["?"]
        self.working_buffer = list(context)

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        pool = [str(d) for d in distractors]
        random.shuffle(pool)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(str(answer))
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(str(answer + random.randint(1, 10)))

    def _nl_wrap(self, context: list[str]) -> list[str]:
        """Convert structured context to natural language for D6+."""
        op_words = {"+": "plus", "-": "minus", "*": "times",
                    "/": "divided by", "=": "equals"}
        # Check if it's a word problem (contains non-numeric non-operator words)
        has_words = any(t.isalpha() and t not in op_words for t in context)
        if has_words:
            # Word problems are already NL-ish, just add "what is the answer"
            return list(context) + ["what", "is", "the", "answer", "?"]
        # Arithmetic: "what is A plus B minus C?"
        nl = ["what", "is"]
        for t in context:
            nl.append(op_words.get(t, t))
        nl.append("?")
        return nl

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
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

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
