"""
SequenceMemory — Working memory test

The agent is shown a sequence of symbols one at a time, then must recall
them in order. Tests the world model's ability to maintain temporal context.

Actions:
  0-4: select symbol (meaningful only during recall phase)

Observations (16 dims):
  - Current symbol one-hot (5 dims)
  - Phase indicator: showing=1, recalling=0 (1 dim)
  - Position in sequence normalized (1 dim)
  - Sequence length normalized (1 dim)
  - Recall position normalized (1 dim)
  - Current score normalized (1 dim)
  - Accuracy so far (1 dim)
  - Padding zeros (5 dims)
"""

import random
import torch
from .base import Environment


class SequenceMemoryEnv(Environment):
    """Working memory test: observe then recall a symbol sequence."""

    OBS_SIZE = 16
    NUM_ACTIONS = 5

    # Difficulty -> (min_length, max_length)
    DIFFICULTY_MAP = {
        1: (3, 5),
        2: (5, 8),
        3: (8, 12),
    }

    def __init__(self, difficulty: int = 1):
        self.difficulty = max(1, min(3, difficulty))
        min_len, max_len = self.DIFFICULTY_MAP[self.difficulty]
        self.min_len = min_len
        self.max_len = max_len

        self.sequence: list[int] = []
        self.seq_len = 0
        self.phase = "show"  # "show" or "recall"
        self.show_pos = 0
        self.recall_pos = 0
        self.score = 0.0
        self.correct_count = 0
        self.total_recall = 0
        self.done = False

    def reset(self) -> torch.Tensor:
        self.seq_len = random.randint(self.min_len, self.max_len)
        self.sequence = [random.randint(0, 4) for _ in range(self.seq_len)]
        self.phase = "show"
        self.show_pos = 0
        self.recall_pos = 0
        self.score = 0.0
        self.correct_count = 0
        self.total_recall = 0
        self.done = False
        return self._get_obs()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        reward = 0.0

        if self.done:
            return self._get_obs(), 0.0, True, self._info()

        if self.phase == "show":
            # During the show phase, actions don't matter
            self.show_pos += 1
            if self.show_pos >= self.seq_len:
                self.phase = "recall"
                self.recall_pos = 0
        else:
            # Recall phase: agent must pick the correct symbol
            expected = self.sequence[self.recall_pos]
            self.total_recall += 1
            if action == expected:
                reward = 1.0
                self.correct_count += 1
                self.score += 2.0
            else:
                reward = -1.0
                self.score -= 1.0

            self.recall_pos += 1
            if self.recall_pos >= self.seq_len:
                self.done = True

        return self._get_obs(), reward, self.done, self._info()

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        obs = [0.0] * 16

        # Current symbol one-hot (dims 0-4)
        if self.phase == "show" and self.show_pos < self.seq_len:
            symbol = self.sequence[self.show_pos]
            obs[symbol] = 1.0
        elif self.phase == "recall" and self.recall_pos < self.seq_len:
            # During recall, show which position we're asking about
            # but do NOT show the answer — observation is blank for symbol
            pass

        # Phase indicator (dim 5)
        obs[5] = 1.0 if self.phase == "show" else 0.0

        # Position in sequence normalized (dim 6)
        pos = self.show_pos if self.phase == "show" else self.recall_pos
        obs[6] = pos / max(self.seq_len, 1)

        # Sequence length normalized (dim 7), max possible is 12
        obs[7] = self.seq_len / 12.0

        # Recall position normalized (dim 8)
        obs[8] = self.recall_pos / max(self.seq_len, 1)

        # Current score normalized (dim 9), max possible score = 2*max_len = 24
        obs[9] = max(0.0, min(1.0, (self.score + 12.0) / 36.0))

        # Accuracy so far (dim 10)
        if self.total_recall > 0:
            obs[10] = self.correct_count / self.total_recall
        else:
            obs[10] = 0.0

        # Dims 11-15: padding zeros (already 0.0)

        return torch.tensor(obs, dtype=torch.float32)

    def _info(self) -> dict:
        return {
            "phase": self.phase,
            "seq_len": self.seq_len,
            "recall_pos": self.recall_pos,
            "correct": self.correct_count,
            "total_recall": self.total_recall,
            "accuracy": self.correct_count / max(1, self.total_recall),
            "score": self.score,
        }

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        W, H = screen.get_size()
        screen.fill((20, 20, 35))

        font = pygame.font.SysFont("monospace", 22)
        small_font = pygame.font.SysFont("monospace", 16)

        SYMBOL_COLORS = [
            (230, 80, 80),   # 0 red
            (80, 200, 80),   # 1 green
            (80, 130, 230),  # 2 blue
            (230, 200, 50),  # 3 yellow
            (200, 80, 220),  # 4 purple
        ]

        # Title
        phase_text = "SHOWING" if self.phase == "show" else "RECALL"
        title = font.render(f"Sequence Memory  [{phase_text}]", True, (220, 220, 220))
        screen.blit(title, (20, 15))

        # Draw sequence boxes
        box_size = 40
        gap = 10
        total_w = self.seq_len * (box_size + gap) - gap
        start_x = (W - total_w) // 2
        y_seq = 70

        for i in range(self.seq_len):
            x = start_x + i * (box_size + gap)
            rect = pygame.Rect(x, y_seq, box_size, box_size)

            if self.phase == "show":
                if i < self.show_pos:
                    # Already shown — dim
                    pygame.draw.rect(screen, (60, 60, 60), rect)
                elif i == self.show_pos:
                    # Currently showing
                    color = SYMBOL_COLORS[self.sequence[i]]
                    pygame.draw.rect(screen, color, rect)
                    lbl = small_font.render(str(self.sequence[i]), True, (255, 255, 255))
                    screen.blit(lbl, (x + 14, y_seq + 10))
                else:
                    # Not yet shown
                    pygame.draw.rect(screen, (40, 40, 50), rect)
                    pygame.draw.rect(screen, (80, 80, 90), rect, 1)
            else:
                # Recall phase
                if i < self.recall_pos:
                    # Already recalled
                    color = SYMBOL_COLORS[self.sequence[i]]
                    pygame.draw.rect(screen, color, rect)
                    lbl = small_font.render(str(self.sequence[i]), True, (255, 255, 255))
                    screen.blit(lbl, (x + 14, y_seq + 10))
                elif i == self.recall_pos:
                    # Current recall target
                    pygame.draw.rect(screen, (255, 255, 255), rect, 2)
                    q = font.render("?", True, (255, 255, 255))
                    screen.blit(q, (x + 12, y_seq + 8))
                else:
                    pygame.draw.rect(screen, (40, 40, 50), rect)
                    pygame.draw.rect(screen, (80, 80, 90), rect, 1)

        # Action labels during recall
        if self.phase == "recall":
            y_actions = y_seq + box_size + 30
            act_label = small_font.render("Actions:", True, (180, 180, 180))
            screen.blit(act_label, (20, y_actions))
            for a in range(5):
                color = SYMBOL_COLORS[a]
                ax = 120 + a * 60
                pygame.draw.rect(screen, color, (ax, y_actions, 40, 30))
                lbl = small_font.render(f"[{a}]", True, (255, 255, 255))
                screen.blit(lbl, (ax + 6, y_actions + 5))

        # Stats
        y_stats = H - 40
        acc = self.correct_count / max(1, self.total_recall)
        stats = small_font.render(
            f"Score: {self.score:.0f}  Correct: {self.correct_count}/{self.total_recall}  Acc: {acc:.0%}",
            True, (160, 160, 180)
        )
        screen.blit(stats, (20, y_stats))
