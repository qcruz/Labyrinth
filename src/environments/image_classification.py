"""
Image Classification — Classify tokenized image patches via WM triangulation.

The agent sees tokenized patch descriptions (stroke density per grid cell)
and must identify the digit from 5 options. Tests whether the WM can absorb
visual feature co-occurrence patterns and whether the AN can use them.

Actions: 0-4 (select digit from options)

Uses the same token-native path as other v2 environments:
observe_tokens() + get_problem_tokens() + get_option_tokens().
"""

import random

import numpy as np
import torch

from .base import Environment
from ..data_generators.image_tokenizer import (
    load_mnist, tokenize_image,
)


class ImageClassificationEnv(Environment):
    """
    Image classification via tokenized patches.

    Each round tokenizes a random MNIST image into patch tokens,
    presents 5 digit labels as options, and the agent picks the correct one.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, split: str = "test",
                 grid_rows: int = 3, grid_cols: int = 3, num_bins: int = 5):
        self.difficulty = difficulty
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.num_bins = num_bins
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        self.images, self.labels = load_mnist(split=split)

        if difficulty <= 1:
            # Only digits 0-4
            self.digit_set = list(range(5))
        elif difficulty <= 2:
            # All digits
            self.digit_set = list(range(10))
        else:
            self.digit_set = list(range(10))

        mask = np.isin(self.labels, self.digit_set)
        self.valid_indices = np.where(mask)[0]

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        idx = random.choice(self.valid_indices)
        image = self.images[idx]
        label = int(self.labels[idx])

        self.context_tokens = tokenize_image(
            image, self.grid_rows, self.grid_cols, self.num_bins
        )

        self.correct_idx = random.randint(0, 4)
        self.options = []
        distractors = [d for d in self.digit_set if d != label]
        random.shuffle(distractors)

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(f"digit:{label}")
            else:
                if distractors:
                    self.options.append(f"digit:{distractors.pop()}")
                else:
                    self.options.append(f"digit:unknown")

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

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
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((25, 30, 35))
        font_lg = pygame.font.SysFont("monospace", 24, bold=True)
        font_md = pygame.font.SysFont("monospace", 18)
        font_sm = pygame.font.SysFont("monospace", 14)

        patches = " ".join(self.context_tokens)
        surf = font_lg.render(patches, True, (200, 200, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 80))

        for i, opt in enumerate(self.options):
            x = 30 + i * 115
            y = 200
            color = (60, 80, 160) if i == self.correct_idx else (50, 55, 70)
            pygame.draw.rect(screen, color, (x, y, 100, 45), 0, 8)
            label = font_md.render(opt, True, (255, 255, 255))
            screen.blit(label, (x + 50 - label.get_width() // 2, y + 10))
            idx_label = font_sm.render(f"[{i}]", True, (150, 150, 150))
            screen.blit(idx_label, (x + 50 - idx_label.get_width() // 2, y + 50))

        accuracy = self.correct_count / max(self.total_count, 1)
        stats = [
            f"Round: {self.round}/{self.max_rounds}",
            f"Score: {self.correct_count}",
            f"Streak: {self.streak}",
            f"Accuracy: {accuracy:.0%}",
        ]
        for i, s in enumerate(stats):
            surf = font_sm.render(s, True, (140, 150, 160))
            screen.blit(surf, (20, 330 + i * 25))
