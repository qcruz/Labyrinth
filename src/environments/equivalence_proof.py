"""
Equivalence Proof Environment

Tests whether the AN can follow equivalence chains through the WM.

Given the WM knows chains like "10 = 7 + 3 = 2 * 5 = 15 - 5",
the AN must complete partial equivalences:

  Difficulty 1: Direct — "7 + 3 = ?" → 10
                (Same as TokenMath, but using equivalence-aware WM)
  Difficulty 2: One-hop — "7 + 3 = 2 * ?" → 5
                (Must traverse: 7+3 → 10 → 2*5 → answer 5)
  Difficulty 3: Cross-operation — "7 + 3 = ? - 5" → 15
                (Must find what minus 5 equals 10)
  Difficulty 4: Multi-hop — "7 + 3 = ? ^ 2 - 6" → 4
                (Must evaluate: 7+3=10, ?^2 - 6 = 10, ?^2 = 16, ? = 4)

Actions: 0-4 (select answer from options)
"""

import random
import math
import torch
from .base import Environment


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
    """Find the missing operand given target = a op b.
    position: 'left' means ? op known = target
    position: 'right' means known op ? = target
    """
    if position == "right":
        # known op ? = target → find ?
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
            # known ^ ? = target — only small cases
            if known >= 2:
                for exp in range(1, 10):
                    if known ** exp == target:
                        return exp
            return None
    elif position == "left":
        # ? op known = target → find ?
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
            # ? ^ known = target
            if known >= 2:
                root = round(target ** (1 / known))
                if root ** known == target and root >= 0:
                    return root
            return None
    return None


class EquivalenceProofEnv(Environment):
    """Environment that tests reasoning through equivalence chains."""

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    # Operations available per difficulty
    DIFF_OPS = {
        1: ["+", "-"],
        2: ["+", "-", "*"],
        3: ["+", "-", "*", "/"],
        4: ["+", "-", "*", "/", "^"],
    }

    # Max operand per difficulty
    DIFF_MAX = {1: 15, 2: 20, 3: 25, 4: 30}

    def __init__(self, difficulty: int = 1):
        self.difficulty = min(difficulty, 4)
        self.max_val = self.DIFF_MAX.get(self.difficulty, 20)
        self.ops = self.DIFF_OPS.get(self.difficulty, ["+", "-"])

        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        self.problem_tokens: list[str] = []
        self.context_tokens_cache: list[str] = []
        self.hop_contexts: list[list[str]] = []
        self.options: list[int] = []
        self.correct_idx: int = 0
        self.correct_answer: int = 0
        self.correct_token: str = ""

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        if self.difficulty <= 1:
            self._generate_direct()
        elif self.difficulty <= 2:
            self._generate_one_hop()
        elif self.difficulty <= 3:
            self._generate_cross_op()
        else:
            self._generate_multi_hop()

    def _generate_direct(self) -> None:
        """Difficulty 1: a op b = ? (direct evaluation)"""
        op = random.choice(self.ops)
        a = random.randint(0, self.max_val)
        b = random.randint(1, self.max_val)

        if op == "-" and a < b:
            a, b = b, a

        result = _eval_expr(a, op, b)
        if result is None:
            return self._generate_direct()

        self.correct_answer = result
        self.correct_token = str(result)
        self.problem_tokens = [str(a), op, str(b), "=", "?"]
        self.context_tokens_cache = [str(a), op, str(b)]
        self.hop_contexts = [[str(a), op, str(b)]]  # single hop
        self._build_options(result)

    def _generate_one_hop(self) -> None:
        """Difficulty 2: a op1 b = c op2 ? (one-hop through value)
        e.g., 7 + 3 = 2 * ? → need to find 10, then 10/2 = 5
        """
        # Generate left side
        op1 = random.choice(self.ops)
        a = random.randint(1, self.max_val)
        b = random.randint(1, self.max_val)
        if op1 == "-" and a < b:
            a, b = b, a

        target = _eval_expr(a, op1, b)
        if target is None or target < 1:
            return self._generate_one_hop()

        # Generate right side with blank
        op2 = random.choice(self.ops)
        # Pick known operand, find the blank
        known = random.randint(1, min(self.max_val, 12))
        # Randomly blank left or right
        if random.random() < 0.5:
            answer = _find_missing(target, op2, "right", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                # known op2 ? = target
                self.problem_tokens = [str(a), op1, str(b), "=",
                                       str(known), op2, "?"]
                self.context_tokens_cache = [str(a), op1, str(b),
                                             "=", str(known), op2]
                self.hop_contexts = [
                    [str(a), op1, str(b)],       # hop 0: evaluate left side
                    [str(known), op2],            # hop 1: filter with right-side knowns + pivot
                ]
            else:
                return self._generate_one_hop()
        else:
            answer = _find_missing(target, op2, "left", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                # ? op2 known = target
                self.problem_tokens = [str(a), op1, str(b), "=",
                                       "?", op2, str(known)]
                self.context_tokens_cache = [str(a), op1, str(b),
                                             "=", op2, str(known)]
                self.hop_contexts = [
                    [str(a), op1, str(b)],       # hop 0: evaluate left side
                    [op2, str(known)],            # hop 1: filter with right-side knowns + pivot
                ]
            else:
                return self._generate_one_hop()

        self.correct_answer = answer
        self.correct_token = str(answer)
        self._build_options(answer)

    def _generate_cross_op(self) -> None:
        """Difficulty 3: a op1 b = ? op2 c (cross-operation, blank on either side)
        e.g., 3 * 4 = ? - 2 → need 12, then ? - 2 = 12, ? = 14
        """
        # Same structure as one-hop but with wider op range
        self._generate_one_hop()

    def _generate_multi_hop(self) -> None:
        """Difficulty 4: More complex — chain of two operations
        e.g., 2 + 3 = ? * 1 (simple) or 4 ^ 2 - 6 = ? + 2
        """
        # Generate a target value from one expression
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

        # Build right side: known1 op2 ? or ? op2 known1
        op2 = random.choice(["+", "-", "*"])
        known = random.randint(1, min(self.max_val, 12))

        if random.random() < 0.5:
            answer = _find_missing(target, op2, "right", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.problem_tokens = [str(a), op1, str(b), "=",
                                       str(known), op2, "?"]
                self.context_tokens_cache = [str(a), op1, str(b),
                                             "=", str(known), op2]
                self.hop_contexts = [
                    [str(a), op1, str(b)],
                    [str(known), op2],
                ]
            else:
                return self._generate_multi_hop()
        else:
            answer = _find_missing(target, op2, "left", known)
            if answer is not None and 0 <= answer <= self.max_val * 3:
                self.problem_tokens = [str(a), op1, str(b), "=",
                                       "?", op2, str(known)]
                self.context_tokens_cache = [str(a), op1, str(b),
                                             "=", op2, str(known)]
                self.hop_contexts = [
                    [str(a), op1, str(b)],
                    [op2, str(known)],
                ]
            else:
                return self._generate_multi_hop()

        self.correct_answer = answer
        self.correct_token = str(answer)
        self._build_options(answer)

    def _build_options(self, correct: int) -> None:
        """Build 5 answer options with the correct answer at a random index."""
        self.correct_idx = random.randint(0, 4)
        self.options = []
        used = {correct}

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            else:
                wrong = correct
                attempts = 0
                while wrong in used and attempts < 50:
                    offset = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                    wrong = correct + offset
                    attempts += 1
                used.add(wrong)
                self.options.append(wrong)

    def get_problem_tokens(self) -> list[str]:
        return self.problem_tokens

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens_cache

    def get_multi_hop_contexts(self) -> list[list[str]] | None:
        return self.hop_contexts if len(self.hop_contexts) > 1 else None

    def get_option_tokens(self) -> list[list[str]]:
        return [[str(opt)] for opt in self.options]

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
            reward = -5.0

        done = self.round >= self.max_rounds

        if not done:
            self._generate_problem()

        info = {
            "correct": correct,
            "accuracy": self.correct_count / max(self.total_count, 1),
            "streak": self.streak,
        }

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        try:
            import pygame
        except ImportError:
            return

        screen.fill((20, 25, 40))
        font_lg = pygame.font.SysFont("monospace", 28, bold=True)
        font_md = pygame.font.SysFont("monospace", 20)

        # Problem display
        problem = " ".join(self.problem_tokens)
        surf = font_lg.render(problem, True, (200, 220, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 60))

        # Options
        for i, opt in enumerate(self.options):
            x = 30 + i * 115
            color = (80, 180, 120) if i == self.correct_idx else (100, 100, 140)
            pygame.draw.rect(screen, color, (x, 140, 100, 40), 0, 8)
            label = font_md.render(str(opt), True, (255, 255, 255))
            screen.blit(label, (x + 50 - label.get_width() // 2, 148))

        # Stats
        acc = self.correct_count / max(self.total_count, 1)
        stats = font_md.render(
            f"Round {self.round}/{self.max_rounds}  "
            f"Acc: {acc:.0%}  Streak: {self.streak}", True, (180, 180, 200))
        screen.blit(stats, (300 - stats.get_width() // 2, 220))
