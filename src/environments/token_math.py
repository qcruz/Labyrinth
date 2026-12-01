"""
Token Math — Character-level arithmetic via control tokens.

The agent sees a math problem as tokens and uses the control workflow
to answer: retrieve → optionState → pick answer → next question.

Difficulty levels:
  d1: Addition only (max 5)
  d2: Addition only (max 10)
  d3: Add + subtract (max 15)
  d4: Add + subtract (max 20)
  d5: Add + sub + multiply (max 30)
  d6+: MathDB crossover — pulls from pre-generated question bank
       (multi-step, word problems, algebra, NL phrasing) with
       sliding-scale difficulty sampling. No cap.

Actions: Control tokens only. Content selection via optionState.
"""

import random
import time
import torch
from .control_env import ControlEnv, CTRL_OPTION_STATE, CTRL_RETRIEVE

_MATH_DB_LAST_SAVED: float = 0
_MATH_DB_SAVE_INTERVAL = 150  # ~every 5 epochs


def _maybe_save_math_db(db):
    global _MATH_DB_LAST_SAVED
    now = time.time()
    if now - _MATH_DB_LAST_SAVED > _MATH_DB_SAVE_INTERVAL:
        db.save()
        _MATH_DB_LAST_SAVED = now


def _tokenize_expression(op1: int, op_type: int, op2: int, result: int) -> list[str]:
    """Convert a math expression to a token sequence."""
    op_sym = ["+", "-", "*"][op_type]
    return [str(op1), op_sym, str(op2), "=", str(result)]


def generate_arithmetic_examples(
    count: int,
    max_val: int = 20,
    ops: list[int] | None = None,
) -> list[list[str]]:
    """
    Generate token sequences like ["7", "+", "3", "=", "10"] for pre-teaching.
    ops: list of operation types (0=add, 1=sub, 2=mul). Defaults to [0,1].
    """
    if ops is None:
        ops = [0, 1]

    examples = []
    for _ in range(count):
        op_type = random.choice(ops)
        a = random.randint(0, max_val)
        b = random.randint(0, max_val)

        if op_type == 0:
            result = a + b
        elif op_type == 1:
            result = a - b
        else:
            b = random.randint(0, min(max_val, 12))
            result = a * b

        examples.append(_tokenize_expression(a, op_type, b, result))

    return examples


class TokenMathEnv(ControlEnv):
    """
    Token-native math environment using control token workflow.

    Each round: problem in context → retrieve → optionState → pick answer.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        # Difficulty settings for on-the-fly generation (D1-D5)
        if difficulty <= 1:
            self.max_operand = 5
            self.allowed_ops = [0]
        elif difficulty <= 2:
            self.max_operand = 10
            self.allowed_ops = [0]
        elif difficulty <= 3:
            self.max_operand = 15
            self.allowed_ops = [0, 1]
        elif difficulty <= 4:
            self.max_operand = 20
            self.allowed_ops = [0, 1]
        else:
            self.max_operand = 30
            self.allowed_ops = [0, 1, 2]

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._qtype_stats: dict[str, list[int]] = {}  # {q_type: [attempts, correct]}

        # D6+ MathDB crossover
        self._math_db = None
        self._current_db_question: dict | None = None

    def _ensure_db(self):
        """Lazy-load MathDB."""
        if self._math_db is None:
            from ..data_generators.math_db import MathDB
            self._math_db = MathDB()
            self._math_db.load()

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._qtype_stats = {}
        self._current_db_question = None
        self._new_question()

    def _new_question(self):
        # MathDB handles tier mixing internally based on difficulty
        self._current_db_question = None

        # Always pull from MathDB
        self._ensure_db()
        q = self._math_db.sample_question(difficulty=self.difficulty)
        if q is not None:
            self._current_db_question = q
            self._setup_db_question(q)
            return

        # Fallback to on-the-fly if DB empty
        self._setup_onthefly_question(round_diff)

    def _setup_db_question(self, q: dict):
        """Set up a round from a MathDB question."""
        correct = q["correct"]
        distractors = list(q.get("distractors", []))

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        random.shuffle(distractors)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                # Fallback distractor
                try:
                    self._answer_options.append(str(int(correct) + random.choice([-7, -5, 5, 7])))
                except ValueError:
                    self._answer_options.append("unknown")

        self.context_tokens = list(q["context_tokens"])
        # Working buffer = context without trailing "?"
        self.working_buffer = [t for t in q["context_tokens"] if t != "?"]

    def _setup_onthefly_question(self, round_diff: int):
        """Generate a question on the fly for D1-D5."""
        # Scale operand range to round difficulty
        if round_diff <= 1:
            max_op, ops = 5, [0]
        elif round_diff <= 2:
            max_op, ops = 10, [0]
        elif round_diff <= 3:
            max_op, ops = 15, [0, 1]
        elif round_diff <= 4:
            max_op, ops = 20, [0, 1]
        else:
            max_op, ops = 30, [0, 1, 2]

        op_type = random.choice(ops)
        op1 = random.randint(0, max_op)

        if op_type == 2:
            op2 = random.randint(0, min(max_op, 12))
        else:
            op2 = random.randint(0, max_op)

        if op_type == 0:
            correct_answer = op1 + op2
        elif op_type == 1:
            correct_answer = op1 - op2
        else:
            correct_answer = op1 * op2

        # Build answer options
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        used = {correct_answer}
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(str(correct_answer))
            else:
                wrong = correct_answer
                attempts = 0
                while wrong in used and attempts < 50:
                    offset = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                    wrong = correct_answer + offset
                    attempts += 1
                used.add(wrong)
                self._answer_options.append(str(wrong))

        op_sym = ["+", "-", "*"][op_type]
        self.context_tokens = [str(op1), op_sym, str(op2), "=", "?"]
        self.working_buffer = [str(op1), op_sym, str(op2)]

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]

        # Track question type for sub-domain stats
        if self._current_db_question is not None:
            qt = self._current_db_question.get("q_type", "unknown")
        else:
            qt = "on_the_fly"
        info["q_type"] = qt
        self._qtype_stats[qt] = self._qtype_stats.get(qt, [0, 0])
        self._qtype_stats[qt][0] += 1
        if correct:
            self._qtype_stats[qt][1] += 1

        # Record attempt for DB questions
        if self._current_db_question is not None and self._math_db is not None:
            self._math_db.record_attempt(self._current_db_question["id"], correct)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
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
        info["streak"] = self.streak
        info["score"] = self.correct_count
        info["qtype_stats"] = dict(self._qtype_stats)
        # Periodic save of MathDB
        if self._math_db is not None:
            _maybe_save_math_db(self._math_db)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
