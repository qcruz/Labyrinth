"""
Math Game — Mental arithmetic challenge

The agent sees a math problem encoded as numbers and must select the
correct answer from options. Problems get progressively harder.

Each round:
- A problem is generated (e.g., 3 + 7 = ?)
- 5 answer options are shown (one correct)
- Agent picks one
- Correct = reward, wrong = penalty

Actions: 0-4 (select answer option)

Observations (16 dims):
  - Operand 1 (normalized)
  - Operand 2 (normalized)
  - Operation type (one-hot: add, subtract, multiply = 3 dims)
  - 5 answer options (normalized, 5 dims)
  - Current streak (normalized)
  - Accuracy so far (normalized)
  - Round number (normalized)
  - Difficulty level (normalized)
  - Time pressure (normalized, decreases as rounds pass)
"""

import math
import random
import torch
from .base import Environment


class MathGameEnv(Environment):
    """Mental arithmetic game with progressive difficulty."""

    OBS_SIZE = 16
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem
        self.op1 = 0
        self.op2 = 0
        self.op_type = 0  # 0=add, 1=sub, 2=mul
        self.correct_answer = 0
        self.options = [0] * 5
        self.correct_idx = 0

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self):
        """Generate a math problem scaled to current difficulty + streak."""
        level = self.difficulty + self.streak // 5  # harder as streak grows

        if level <= 2:
            self.op1 = random.randint(1, 10 * level)
            self.op2 = random.randint(1, 10 * level)
            self.op_type = random.choice([0, 1])  # add or subtract
        elif level <= 4:
            self.op1 = random.randint(1, 15 * level)
            self.op2 = random.randint(1, 15 * level)
            self.op_type = random.choice([0, 1, 2])  # add, sub, or multiply
        else:
            self.op1 = random.randint(2, 20 * level)
            self.op2 = random.randint(2, 12)
            self.op_type = random.choice([0, 1, 2])

        if self.op_type == 0:
            self.correct_answer = self.op1 + self.op2
        elif self.op_type == 1:
            self.correct_answer = self.op1 - self.op2
        else:
            self.correct_answer = self.op1 * self.op2

        # Generate wrong answers (plausible distractors)
        self.correct_idx = random.randint(0, 4)
        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(self.correct_answer)
            else:
                # Generate plausible wrong answer
                offset = random.choice([-3, -2, -1, 1, 2, 3, 5, 10, -5, -10])
                wrong = self.correct_answer + offset * random.randint(1, max(1, self.difficulty))
                # Ensure no duplicate correct answers
                while wrong == self.correct_answer:
                    wrong += random.choice([-1, 1])
                self.options.append(wrong)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 1.0 + 0.5 * min(self.streak, 10)  # streak bonus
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
            "speed": accuracy,  # reuse speed field for dashboard compat
            "steps": self.round,
        }

        if not done:
            self._generate_problem()

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        """16-dim observation encoding the current problem."""
        max_val = max(abs(self.correct_answer), max(abs(v) for v in self.options), 1)

        obs = [
            self.op1 / max(max_val, 1),
            self.op2 / max(max_val, 1),
            # Operation one-hot
            1.0 if self.op_type == 0 else 0.0,
            1.0 if self.op_type == 1 else 0.0,
            1.0 if self.op_type == 2 else 0.0,
            # 5 answer options
            self.options[0] / max(max_val, 1),
            self.options[1] / max(max_val, 1),
            self.options[2] / max(max_val, 1),
            self.options[3] / max(max_val, 1),
            self.options[4] / max(max_val, 1),
            # State
            min(self.streak / 20.0, 1.0),
            self.correct_count / max(self.total_count, 1),
            self.round / self.max_rounds,
            self.difficulty / 5.0,
            max(0, 1.0 - self.round / self.max_rounds),  # time pressure
            0.0,  # padding to 16
        ]
        return torch.tensor(obs, dtype=torch.float32)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((25, 25, 40))
        font_lg = pygame.font.SysFont("monospace", 36, bold=True)
        font_md = pygame.font.SysFont("monospace", 22)
        font_sm = pygame.font.SysFont("monospace", 16)

        # Operation symbol
        op_sym = ["+", "-", "x"][self.op_type]

        # Problem display
        problem = f"{self.op1} {op_sym} {self.op2} = ?"
        surf = font_lg.render(problem, True, (220, 220, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 80))

        # Answer options
        for i, opt in enumerate(self.options):
            x = 60 + i * 110
            y = 200
            color = (80, 140, 255) if i == self.correct_idx else (100, 100, 120)
            pygame.draw.rect(screen, color, (x, y, 90, 50), 0, 8)
            label = font_md.render(str(opt), True, (255, 255, 255))
            screen.blit(label, (x + 45 - label.get_width() // 2, y + 12))
            # Action number
            idx_label = font_sm.render(f"[{i}]", True, (150, 150, 150))
            screen.blit(idx_label, (x + 45 - idx_label.get_width() // 2, y + 55))

        # Stats
        accuracy = self.correct_count / max(self.total_count, 1)
        stats = [
            f"Round: {self.round}/{self.max_rounds}",
            f"Score: {self.correct_count}",
            f"Streak: {self.streak}",
            f"Accuracy: {accuracy:.0%}",
        ]
        for i, s in enumerate(stats):
            surf = font_sm.render(s, True, (160, 160, 180))
            screen.blit(surf, (20, 350 + i * 25))
