"""
Token Math — Character-level arithmetic for the Token Graph world model.

Unlike MathGameEnv which encodes problems as normalized floats, this
environment works with discrete tokens: "7", "+", "3", "=", "10".

The world model observes the problem as a token sequence, then the
action net picks the correct answer from options.

This is the proving ground for the v2 experimental protocol:
1. Pre-teach WM with arithmetic examples
2. Train action net, measure accuracy
3. Expand WM with more examples
4. Re-test action net (without retraining) — if accuracy improves, it works

Actions: 0-4 (select answer option)

Observation: tensor encoding of current problem tokens + options
  The token-native path uses observe_tokens() directly on the WM.
"""

import random
import torch
from .base import Environment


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


class TokenMathEnv(Environment):
    """
    Token-native math environment for the Token Graph world model.

    Each round presents a problem as tokens and 5 answer options.
    The action net selects the correct option index.
    """

    OBS_SIZE = 32  # token embedding passed through WM, but we also need a tensor obs
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem state
        self.op1 = 0
        self.op2 = 0
        self.op_type = 0
        self.correct_answer = 0
        self.options: list[int] = [0] * 5
        self.correct_idx = 0
        self.problem_tokens: list[str] = []

        # Difficulty settings
        if difficulty <= 1:
            self.max_operand = 10
            self.allowed_ops = [0]  # addition only
        elif difficulty <= 2:
            self.max_operand = 20
            self.allowed_ops = [0, 1]  # add + subtract
        else:
            self.max_operand = 30
            self.allowed_ops = [0, 1, 2]  # add + subtract + multiply

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        self.op_type = random.choice(self.allowed_ops)
        self.op1 = random.randint(0, self.max_operand)

        if self.op_type == 2:  # multiply
            self.op2 = random.randint(0, min(self.max_operand, 12))
        else:
            self.op2 = random.randint(0, self.max_operand)

        if self.op_type == 0:
            self.correct_answer = self.op1 + self.op2
        elif self.op_type == 1:
            self.correct_answer = self.op1 - self.op2
        else:
            self.correct_answer = self.op1 * self.op2

        # Generate answer options
        self.correct_idx = random.randint(0, 4)
        self.options = []
        used = {self.correct_answer}
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(self.correct_answer)
            else:
                wrong = self.correct_answer
                attempts = 0
                while wrong in used and attempts < 50:
                    offset = random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
                    wrong = self.correct_answer + offset
                    attempts += 1
                used.add(wrong)
                self.options.append(wrong)

        # Build token sequence for the problem
        op_sym = ["+", "-", "*"][self.op_type]
        self.problem_tokens = [str(self.op1), op_sym, str(self.op2), "=", "?"]

    def get_problem_tokens(self) -> list[str]:
        """Return the current problem as tokens for token-native WM observation."""
        return self.problem_tokens

    def get_context_tokens(self) -> list[str]:
        """Return operands + operator only (strip '=' and '?')."""
        return self.problem_tokens[:3]

    def get_option_tokens(self) -> list[list[str]]:
        """Return each answer option as a token list."""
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

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        """
        Tensor observation encoding the problem.
        This is a fallback for non-token WMs. The token-native path
        uses get_problem_tokens() + observe_tokens() instead.
        """
        obs = torch.zeros(self.OBS_SIZE)

        # Encode operands and operation
        obs[0] = self.op1 / max(self.max_operand, 1)
        obs[1] = self.op2 / max(self.max_operand, 1)
        obs[2] = 1.0 if self.op_type == 0 else 0.0
        obs[3] = 1.0 if self.op_type == 1 else 0.0
        obs[4] = 1.0 if self.op_type == 2 else 0.0

        # Encode options (normalized by a fixed scale to avoid signal destruction)
        scale = 100.0
        for i, opt in enumerate(self.options):
            obs[5 + i] = opt / scale

        # State info
        obs[10] = min(self.streak / 20.0, 1.0)
        obs[11] = self.correct_count / max(self.total_count, 1)
        obs[12] = self.round / self.max_rounds
        obs[13] = self.difficulty / 3.0

        return obs

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((25, 25, 40))
        font_lg = pygame.font.SysFont("monospace", 36, bold=True)
        font_md = pygame.font.SysFont("monospace", 22)
        font_sm = pygame.font.SysFont("monospace", 16)

        # Problem display
        op_sym = ["+", "-", "*"][self.op_type]
        problem = f"{self.op1} {op_sym} {self.op2} = ?"
        surf = font_lg.render(problem, True, (220, 220, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 60))

        # Token visualization
        token_y = 120
        x_start = 80
        for i, tok in enumerate(self.problem_tokens):
            color = (100, 200, 255) if tok not in ["+", "-", "*", "=", "?"] else (200, 200, 100)
            pygame.draw.rect(screen, color, (x_start + i * 80, token_y, 65, 35), 0, 6)
            label = font_md.render(tok, True, (20, 20, 40))
            screen.blit(label, (x_start + i * 80 + 32 - label.get_width() // 2, token_y + 5))

        # Answer options
        for i, opt in enumerate(self.options):
            x = 40 + i * 110
            y = 200
            color = (80, 140, 255) if i == self.correct_idx else (70, 70, 90)
            pygame.draw.rect(screen, color, (x, y, 90, 50), 0, 8)
            label = font_md.render(str(opt), True, (255, 255, 255))
            screen.blit(label, (x + 45 - label.get_width() // 2, y + 12))
            idx_label = font_sm.render(f"[{i}]", True, (150, 150, 150))
            screen.blit(idx_label, (x + 45 - idx_label.get_width() // 2, y + 55))

        # Stats
        accuracy = self.correct_count / max(self.total_count, 1)
        stats = [
            f"Round: {self.round}/{self.max_rounds}",
            f"Score: {self.correct_count}",
            f"Streak: {self.streak}",
            f"Accuracy: {accuracy:.0%}",
            f"Difficulty: {self.difficulty}",
        ]
        for i, s in enumerate(stats):
            surf = font_sm.render(s, True, (160, 160, 180))
            screen.blit(surf, (20, 330 + i * 25))
