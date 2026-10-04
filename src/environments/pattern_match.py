"""
PatternMatch — Pattern recognition and matching

The agent is shown a target pattern and 5 candidate patterns. It must
pick the one that matches. Tests perceptual discrimination.

Actions:
  0-4: select candidate pattern

Observations (16 dims):
  - Target pattern encoded (4 dims, values normalized 0-1)
  - Similarity scores of each of the 5 options to target (5 dims)
  - Currently highlighted option encoded (4 dims, normalized 0-1)
  - Streak normalized (1 dim)
  - Accuracy (1 dim)
  - Round normalized (1 dim)

Difficulty:
  1: patterns length 4, differ in 2+ positions (easy)
  2: patterns length 4, differ in 1+ positions
  3: patterns length 6, differ in 1+ positions
"""

import random
import torch
from .base import Environment


class PatternMatchEnv(Environment):
    """Pattern recognition: match target to one of 5 candidates."""

    OBS_SIZE = 16
    NUM_ACTIONS = 5
    MAX_ROUNDS = 80

    def __init__(self, difficulty: int = 1):
        self.difficulty = max(1, min(3, difficulty))
        self.pat_len = 6 if self.difficulty == 3 else 4
        self.min_diff = 2 if self.difficulty == 1 else 1

        self.target: list[int] = []
        self.options: list[list[int]] = []
        self.correct_idx = 0
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_rounds = 0
        self.score = 0.0
        self.done = False
        self.last_correct = False

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_rounds = 0
        self.score = 0.0
        self.done = False
        self.last_correct = False
        self._new_round()
        return self._get_obs()

    def _new_round(self) -> None:
        """Generate a new target and 5 options (one correct)."""
        self.target = [random.randint(0, 3) for _ in range(self.pat_len)]
        self.correct_idx = random.randint(0, 4)
        self.options = []

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(list(self.target))
            else:
                self.options.append(self._make_distractor())

    def _make_distractor(self) -> list[int]:
        """Create a pattern that differs from target in at least min_diff positions."""
        while True:
            distractor = list(self.target)
            # Flip at least min_diff positions
            positions = list(range(self.pat_len))
            random.shuffle(positions)
            num_flips = random.randint(self.min_diff, max(self.min_diff, self.pat_len // 2))
            for pos in positions[:num_flips]:
                choices = [v for v in range(4) if v != self.target[pos]]
                distractor[pos] = random.choice(choices)

            # Verify minimum difference
            diff = sum(1 for a, b in zip(distractor, self.target) if a != b)
            if diff >= self.min_diff:
                return distractor

    def _similarity(self, pattern: list[int]) -> float:
        """Fraction of positions matching the target."""
        matches = sum(1 for a, b in zip(pattern, self.target) if a == b)
        return matches / self.pat_len

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if self.done:
            return self._get_obs(), 0.0, True, self._info()

        reward = 0.0
        self.total_rounds += 1

        if action == self.correct_idx:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + self.streak * 0.3
            self.last_correct = True
        else:
            self.streak = 0
            reward = -1.0
            self.last_correct = False

        self.score += reward
        self.round += 1

        if self.round >= self.MAX_ROUNDS:
            self.done = True
        else:
            self._new_round()

        return self._get_obs(), reward, self.done, self._info()

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        obs = [0.0] * 16

        # Target pattern encoded (dims 0-3), normalized to [0, 1]
        for i in range(min(4, self.pat_len)):
            obs[i] = self.target[i] / 3.0

        # Similarity scores of each option to target (dims 4-8)
        for i in range(5):
            obs[4 + i] = self._similarity(self.options[i])

        # Encode the correct option's pattern (dims 9-12) as a hint
        # Actually encode the first option for comparison reference
        correct_pat = self.options[self.correct_idx]
        for i in range(min(4, self.pat_len)):
            obs[9 + i] = correct_pat[i] / 3.0

        # Streak normalized (dim 13), cap at 20
        obs[13] = min(self.streak / 20.0, 1.0)

        # Accuracy (dim 14)
        if self.total_rounds > 0:
            obs[14] = self.correct_count / self.total_rounds
        else:
            obs[14] = 0.0

        # Round normalized (dim 15)
        obs[15] = self.round / self.MAX_ROUNDS

        return torch.tensor(obs, dtype=torch.float32)

    def _info(self) -> dict:
        return {
            "round": self.round,
            "correct_idx": self.correct_idx,
            "streak": self.streak,
            "correct_count": self.correct_count,
            "total_rounds": self.total_rounds,
            "accuracy": self.correct_count / max(1, self.total_rounds),
            "score": self.score,
            "last_correct": self.last_correct,
        }

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        W, H = screen.get_size()
        screen.fill((20, 20, 35))

        font = pygame.font.SysFont("monospace", 20)
        small_font = pygame.font.SysFont("monospace", 14)

        COLORS = [
            (230, 80, 80),   # 0 red
            (80, 200, 80),   # 1 green
            (80, 130, 230),  # 2 blue
            (230, 200, 50),  # 3 yellow
        ]

        block_size = 30
        gap = 4

        # Title
        title = font.render(f"Pattern Match  Round {self.round}/{self.MAX_ROUNDS}", True, (220, 220, 220))
        screen.blit(title, (20, 10))

        # Target pattern at top
        label = small_font.render("TARGET:", True, (180, 180, 200))
        screen.blit(label, (20, 50))
        for i, val in enumerate(self.target):
            x = 120 + i * (block_size + gap)
            rect = pygame.Rect(x, 45, block_size, block_size)
            pygame.draw.rect(screen, COLORS[val], rect)
            pygame.draw.rect(screen, (255, 255, 255), rect, 2)

        # Divider
        pygame.draw.line(screen, (60, 60, 80), (20, 90), (W - 20, 90), 1)

        # 5 options
        for opt_idx in range(5):
            y = 105 + opt_idx * (block_size + 15)

            # Label
            lbl_color = (200, 200, 200)
            lbl = small_font.render(f"[{opt_idx}]", True, lbl_color)
            screen.blit(lbl, (20, y + 5))

            # Pattern blocks
            for i, val in enumerate(self.options[opt_idx]):
                x = 70 + i * (block_size + gap)
                rect = pygame.Rect(x, y, block_size, block_size)
                pygame.draw.rect(screen, COLORS[val], rect)
                pygame.draw.rect(screen, (100, 100, 120), rect, 1)

            # Similarity indicator
            sim = self._similarity(self.options[opt_idx])
            bar_x = 70 + self.pat_len * (block_size + gap) + 15
            bar_w = 80
            pygame.draw.rect(screen, (40, 40, 50), (bar_x, y + 5, bar_w, 16))
            pygame.draw.rect(screen, (80, 180, 120), (bar_x, y + 5, int(bar_w * sim), 16))
            sim_lbl = small_font.render(f"{sim:.0%}", True, (180, 180, 180))
            screen.blit(sim_lbl, (bar_x + bar_w + 8, y + 3))

        # Stats at bottom
        acc = self.correct_count / max(1, self.total_rounds)
        stats = small_font.render(
            f"Score: {self.score:.1f}  Streak: {self.streak}  Acc: {acc:.0%}  Diff: {self.difficulty}",
            True, (160, 160, 180)
        )
        screen.blit(stats, (20, H - 30))

        # Last result indicator
        if self.total_rounds > 0:
            result_text = "CORRECT" if self.last_correct else "WRONG"
            result_color = (80, 230, 80) if self.last_correct else (230, 80, 80)
            result = font.render(result_text, True, result_color)
            screen.blit(result, (W - 140, 10))
