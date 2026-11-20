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
  d6-d8: NL phrasing ("what is X plus Y?") + all ops (max 40-60)
  d9-d10: NL phrasing + all ops + larger operands (max 80-100)

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv, CTRL_OPTION_STATE, CTRL_RETRIEVE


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

        self._nl_mode = difficulty >= 6

        # Difficulty settings (10 tiers for incremental escalation)
        if difficulty <= 1:
            self.max_operand = 5
            self.allowed_ops = [0]  # addition only, tiny numbers
        elif difficulty <= 2:
            self.max_operand = 10
            self.allowed_ops = [0]  # addition only
        elif difficulty <= 3:
            self.max_operand = 15
            self.allowed_ops = [0, 1]  # add + subtract
        elif difficulty <= 4:
            self.max_operand = 20
            self.allowed_ops = [0, 1]  # add + subtract
        elif difficulty <= 5:
            self.max_operand = 30
            self.allowed_ops = [0, 1, 2]  # add + subtract + multiply
        elif difficulty <= 6:
            self.max_operand = 40
            self.allowed_ops = [0, 1, 2]  # NL + all ops
        elif difficulty <= 8:
            self.max_operand = 60
            self.allowed_ops = [0, 1, 2]  # NL + all ops + bigger numbers
        else:
            self.max_operand = 100
            self.allowed_ops = [0, 1, 2]  # NL + all ops + largest numbers

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._new_question()

    def _new_question(self):
        op_type = random.choice(self.allowed_ops)
        op1 = random.randint(0, self.max_operand)

        if op_type == 2:  # multiply
            op2 = random.randint(0, min(self.max_operand, 12))
        else:
            op2 = random.randint(0, self.max_operand)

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

        # Context is the problem
        op_sym = ["+", "-", "*"][op_type]
        if self._nl_mode:
            op_word = ["plus", "minus", "times"][op_type]
            self.context_tokens = ["what", "is", str(op1), op_word, str(op2), "?"]
        else:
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

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
