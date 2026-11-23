"""
Equivalence Proof Environment — ControlEnv migration.

Tests whether the AN can follow equivalence chains through the WM.

Given the WM knows chains like "10 = 7 + 3 = 2 * 5 = 15 - 5",
the AN must complete partial equivalences:

  Difficulty 1: Direct — "7 + 3 = ?" -> 10
  Difficulty 2: One-hop — "7 + 3 = 2 * ?" -> 5
  Difficulty 3: Cross-operation — "7 + 3 = ? - 5" -> 15
  Difficulty 4: Multi-hop — "7 + 3 = ? ^ 2 - 6" -> 4
  Difficulty 5: Harder multi-hop — larger values, all ops
  Difficulty 6-8: NL phrasing ("if X plus Y equals Z, what times W gives the same?")
  Difficulty 9-10: NL + hardest multi-hop with larger operands

Actions: Control tokens only. Content selection via optionState -> submit.
"""

import math
import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


def _eval_expr(a: int, op: str, b: int) -> int | None:
    """Evaluate a simple binary expression. Returns None if invalid."""
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        if b != 0 and a % b == 0:
            return a // b
        return None
    elif op == "^":
        if b >= 0 and a ** b <= 10000:
            return a ** b
        return None
    return None


def _find_missing(target: int, op: str, position: str,
                   known: int) -> int | None:
    """Find the missing operand given target = a op b."""
    if position == "right":
        if op == "+":
            return target - known
        elif op == "-":
            return known - target
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
            return None
        elif op == "/":
            return known * target if target != 0 else None
        elif op == "^":
            if known >= 2:
                for exp in range(1, 10):
                    if known ** exp == target:
                        return exp
            return None
    elif position == "left":
        if op == "+":
            return target - known
        elif op == "-":
            return target + known
        elif op == "*":
            if known != 0 and target % known == 0:
                return target // known
            return None
        elif op == "/":
            return target * known
        elif op == "^":
            if known >= 2:
                root = round(target ** (1 / known))
                if root ** known == target and root >= 0:
                    return root
            return None
    return None


class EquivalenceProofEnv(ControlEnv):
    """Environment testing reasoning through equivalence chains."""

    DIFF_OPS = {
        1: ["+", "-"],
        2: ["+", "-", "*"],
        3: ["+", "-", "*", "/"],
        4: ["+", "-", "*", "/", "^"],
        5: ["+", "-", "*", "/", "^"],
        6: ["+", "-", "*", "/", "^"],
        7: ["+", "-", "*", "/", "^"],
        8: ["+", "-", "*", "/", "^"],
        9: ["+", "-", "*", "/", "^"],
        10: ["+", "-", "*", "/", "^"],
    }
    DIFF_MAX = {1: 15, 2: 20, 3: 25, 4: 30, 5: 40, 6: 40, 7: 50, 8: 50, 9: 60, 10: 80}

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4,
                 enabled_controls: list[str] | None = None):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         enabled_controls=enabled_controls,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self._nl_mode = difficulty >= 8
        self.max_val = self.DIFF_MAX.get(min(self.difficulty, 10), 20)
        self.ops = self.DIFF_OPS.get(min(self.difficulty, 10), ["+", "-"])
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self.correct_answer: int = 0
        self._intermediate_value: int | None = None
        self._intermediate_found: bool = False
        self._is_true_false: bool = False

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        if self.difficulty <= 1:
            # D1: identity matching — "5 = ?" → 5 (distractor far away)
            self._generate_identity()
        elif self.difficulty <= 2:
            # D2: simple arithmetic, distant distractors
            self._generate_simple_arith()
        elif self.difficulty <= 3:
            # D3: direct compute (old D1)
            self._generate_direct()
        elif self.difficulty <= 4:
            # D4: 50% one-hop, 30% true/false cross-op, 20% true/false direct
            r = random.random()
            if r < 0.5:
                self._generate_one_hop()
            elif r < 0.8:
                self._generate_true_false_cross_op()
            else:
                self._generate_true_false_direct()
        elif self.difficulty <= 5:
            self._generate_cross_op()
        else:
            # D6+: multi-hop
            self._generate_multi_hop()

        # D8+: apply NL wrapping to context
        if self._nl_mode:
            self._apply_nl_context()

    def _generate_identity(self) -> None:
        """D1: identity matching.  'A =' → answer A, distractor far away."""
        val = random.randint(0, self.max_val)
        self.correct_answer = val
        self.context_tokens = [str(val), "=", "?"]
        self.working_buffer = [str(val)]
        # Distant distractor: at least 5 away
        dist = random.choice([d for d in range(0, self.max_val + 10)
                              if abs(d - val) >= 5])
        self._answer_correct_idx = random.randint(0, 1)
        if self._answer_correct_idx == 0:
            self._answer_options = [str(val), str(dist)]
        else:
            self._answer_options = [str(dist), str(val)]

    def _generate_simple_arith(self) -> None:
        """D2: simple addition/subtraction, distant distractors."""
        op = random.choice(["+", "-"])
        a = random.randint(1, 10)
        b = random.randint(1, 10)
        if op == "-" and a < b:
            a, b = b, a
        result = _eval_expr(a, op, b)
        if result is None:
            return self._generate_simple_arith()
        self.correct_answer = result
        self.context_tokens = [str(a), op, str(b), "=", "?"]
        self.working_buffer = [str(a), op, str(b)]
        # Build options with distant distractors (at least 3 away)
        distractors = []
        for d in range(-15, 25):
            if abs(d - result) >= 3 and d >= 0 and d != result:
                distractors.append(d)
        random.shuffle(distractors)
        self._build_options_from_list(result, distractors[:6])

    def _generate_direct(self) -> None:
        op = random.choice(self.ops)
        a = random.randint(0, self.max_val)
        b = random.randint(1, self.max_val)
        if op == "-" and a < b:
            a, b = b, a
        result = _eval_expr(a, op, b)
        if result is None:
            return self._generate_direct()
        self.correct_answer = result
        self.context_tokens = [str(a), op, str(b), "=", "?"]
        self.working_buffer = [str(a), op, str(b)]
        self._build_options(result)

    def _generate_one_hop(self) -> None:
        op1 = random.choice(self.ops)
        a = random.randint(1, self.max_val)
        b = random.randint(1, self.max_val)
        if op1 == "-" and a < b:
            a, b = b, a
        target = _eval_expr(a, op1, b)
        if target is None or target < 1:
            return self._generate_one_hop()

        op2 = random.choice(self.ops)
        known = random.randint(1, min(self.max_val, 12))

        if random.random() < 0.5:
            answer = _find_missing(target, op2, "right", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.context_tokens = [str(a), op1, str(b), "=",
                                       str(known), op2, "?"]
                self.working_buffer = [str(a), op1, str(b),
                                       "=", str(known), op2]
            else:
                return self._generate_one_hop()
        else:
            answer = _find_missing(target, op2, "left", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.context_tokens = [str(a), op1, str(b), "=",
                                       "?", op2, str(known)]
                self.working_buffer = [str(a), op1, str(b),
                                       "=", op2, str(known)]
            else:
                return self._generate_one_hop()

        self.correct_answer = answer
        self._intermediate_value = target
        self._build_options(answer)

    def _generate_cross_op(self) -> None:
        self._generate_one_hop()

    def _generate_multi_hop(self) -> None:
        op1 = random.choice(self.ops)
        a = random.randint(1, min(self.max_val, 15))
        b = random.randint(1, min(self.max_val, 10))
        if op1 == "-" and a < b:
            a, b = b, a
        if op1 == "^":
            a = random.randint(2, 5)
            b = random.randint(2, 3)
        target = _eval_expr(a, op1, b)
        if target is None or target < 0 or target > 200:
            return self._generate_multi_hop()

        op2 = random.choice(["+", "-", "*"])
        known = random.randint(1, min(self.max_val, 12))

        if random.random() < 0.5:
            answer = _find_missing(target, op2, "right", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.context_tokens = [str(a), op1, str(b), "=",
                                       str(known), op2, "?"]
                self.working_buffer = [str(a), op1, str(b),
                                       "=", str(known), op2]
            else:
                return self._generate_multi_hop()
        else:
            answer = _find_missing(target, op2, "left", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.context_tokens = [str(a), op1, str(b), "=",
                                       "?", op2, str(known)]
                self.working_buffer = [str(a), op1, str(b),
                                       "=", op2, str(known)]
            else:
                return self._generate_multi_hop()

        self.correct_answer = answer
        self._intermediate_value = target
        self._build_options(answer)

    def _generate_true_false_direct(self) -> None:
        """Generate: a op b = c, TRUE or FALSE?"""
        op = random.choice(self.ops)
        a = random.randint(1, self.max_val)
        b = random.randint(1, self.max_val)
        if op == "-" and a < b:
            a, b = b, a
        result = _eval_expr(a, op, b)
        if result is None:
            return self._generate_true_false_direct()

        is_true = random.random() < 0.5
        if is_true:
            shown = result
        else:
            offset = random.choice([-3, -2, -1, 1, 2, 3])
            shown = result + offset
            if shown < 0:
                shown = result + abs(offset)

        self._is_true_false = True
        self.correct_answer = 0 if is_true else 1  # index into ["TRUE", "FALSE"]
        self.context_tokens = [str(a), op, str(b), "=", str(shown), "?"]
        self.working_buffer = [str(a), op, str(b), "=", str(shown)]
        self._answer_options = ["TRUE", "FALSE"]
        self._answer_correct_idx = 0 if is_true else 1

    def _generate_true_false_cross_op(self) -> None:
        """Generate: a op1 b = c op2 d, TRUE or FALSE?

        Tests cross-operation equivalence recognition.
        E.g., 3 * 4 = 2 * 6 TRUE, or 3 * 4 = 2 * 5 FALSE.
        """
        op1 = random.choice(self.ops)
        a = random.randint(1, self.max_val)
        b = random.randint(1, self.max_val)
        if op1 == "-" and a < b:
            a, b = b, a
        target = _eval_expr(a, op1, b)
        if target is None or target < 1:
            return self._generate_true_false_cross_op()

        op2 = random.choice(self.ops)
        c = random.randint(1, min(self.max_val, 12))
        d = _find_missing(target, op2, "right", c)
        if d is None or d < 0 or d > self.max_val * 3:
            return self._generate_true_false_cross_op()

        is_true = random.random() < 0.5
        if not is_true:
            offset = random.choice([-2, -1, 1, 2])
            d = d + offset
            if d < 0:
                d = abs(d)

        self._is_true_false = True
        self._intermediate_value = target
        self.correct_answer = 0 if is_true else 1
        self.context_tokens = [str(a), op1, str(b), "=",
                               str(c), op2, str(d), "?"]
        self.working_buffer = [str(a), op1, str(b), "=",
                               str(c), op2, str(d)]
        self._answer_options = ["TRUE", "FALSE"]
        self._answer_correct_idx = 0 if is_true else 1

    def _build_options_from_list(self, correct: int,
                                distractors: list[int]) -> None:
        """Build option list from pre-selected distractors."""
        self._answer_correct_idx = random.randint(0, min(4, len(distractors)))
        self._answer_options = []
        d_iter = iter(distractors)
        for i in range(max(len(distractors) + 1, 5)):
            if i == self._answer_correct_idx:
                self._answer_options.append(str(correct))
            else:
                self._answer_options.append(str(next(d_iter, correct + 99)))
            if len(self._answer_options) >= 5:
                break

    def _build_options(self, correct: int) -> None:
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        used = {correct}
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(str(correct))
            else:
                wrong = correct
                attempts = 0
                while wrong in used and attempts < 50:
                    offset = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                    wrong = correct + offset
                    attempts += 1
                used.add(wrong)
                self._answer_options.append(str(wrong))

    def _apply_nl_context(self):
        """Convert structured context to natural language for D6+."""
        tokens = self.context_tokens
        if self._is_true_false:
            # "is it true that A op B = C op D?"
            self.context_tokens = (["is", "it", "true", "that"] +
                                   tokens[:-1] + ["?"])
        elif "?" in tokens:
            # "A op B = ? op C" → "if A op B, what op C gives the same result?"
            # Find the structured parts
            eq_idx = tokens.index("=") if "=" in tokens else -1
            if eq_idx > 0:
                lhs = tokens[:eq_idx]
                rhs = tokens[eq_idx + 1:]
                op_words = {"+": "plus", "-": "minus", "*": "times",
                            "/": "divided by", "^": "to the power of"}
                # Convert LHS
                nl_lhs = []
                for t in lhs:
                    nl_lhs.append(op_words.get(t, t))
                self.context_tokens = (["if"] + nl_lhs +
                                       ["what", "value", "makes"] +
                                       rhs[:-1] + ["equal", "?"])

    def _execute_targeted_retrieve(self, query_token: str, info: dict) -> float:
        """Override: shaped intermediate reward on top of base pivot retrieval."""
        reward = super()._execute_targeted_retrieve(query_token, info)

        # Shaped reward: finding the intermediate value
        if (self._intermediate_value is not None
                and not self._intermediate_found):
            target_str = str(self._intermediate_value)
            retrieved = info.get("retrieved", [])
            if target_str in retrieved:
                self._intermediate_found = True
                reward += 1.0
                info["intermediate_found"] = True

        return reward

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]
        info["difficulty"] = self.difficulty
        info["is_true_false"] = getattr(self, '_is_true_false', False)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            if getattr(self, '_is_true_false', False):
                # Binary choice — flat penalty
                reward = -1.0
            else:
                # Distance-scaled penalty: close answers penalized less
                try:
                    distance = abs(int(option) - self.correct_answer)
                except (ValueError, TypeError):
                    distance = 100
                # distance 1 → -0.2, distance 3 → -0.6, distance 5+ → -1.0
                reward = max(-1.0, -0.2 * distance)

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
        info["difficulty"] = self.difficulty

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            # Diminishing step cost: early steps expensive, later steps nearly free.
            # Prevents penalizing deep exploration on complex problems.
            cost = -0.02 * math.exp(-self.steps_this_round / 8)
            reward += cost
        return obs, reward, done, info
