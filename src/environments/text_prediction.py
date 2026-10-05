"""
Text Prediction — Next-token prediction from natural language patterns.

The agent sees a sequence of tokens (words) and must predict the next
token from 5 options. Tests whether the WM can absorb language patterns
and whether the AN can use them for prediction.

This is a fundamentally different domain from math — there are no
deterministic rules, only statistical patterns. Success here proves
the architecture works beyond exact-answer retrieval.

Actions: 0-4 (select next token from options)

The token-native path uses observe_tokens() + get_problem_tokens().
"""

import random
import torch
from .base import Environment


# Common patterns for pre-teaching and testing
PATTERN_TEMPLATES = [
    # Subject-verb patterns
    ("the cat", ["sat", "ran", "jumped", "slept", "ate"]),
    ("the dog", ["barked", "ran", "jumped", "slept", "ate"]),
    ("the bird", ["flew", "sang", "landed", "chirped", "ate"]),
    ("the fish", ["swam", "jumped", "splashed", "ate", "hid"]),
    ("the man", ["walked", "ran", "talked", "ate", "slept"]),
    ("the woman", ["walked", "ran", "talked", "ate", "slept"]),
    ("the child", ["played", "ran", "laughed", "cried", "ate"]),
    # Adjective-noun patterns
    ("the big", ["dog", "cat", "house", "tree", "car"]),
    ("the small", ["bird", "cat", "mouse", "bug", "fish"]),
    ("the red", ["car", "house", "ball", "apple", "flower"]),
    ("the blue", ["sky", "car", "bird", "water", "flower"]),
    ("the old", ["man", "house", "tree", "car", "book"]),
    # Preposition patterns
    ("in the", ["house", "car", "water", "sky", "park"]),
    ("on the", ["table", "floor", "road", "wall", "roof"]),
    ("under the", ["table", "tree", "bridge", "water", "bed"]),
    ("near the", ["house", "tree", "water", "road", "park"]),
    # Verb-object patterns
    ("eat the", ["apple", "food", "fish", "bread", "cake"]),
    ("open the", ["door", "book", "box", "window", "gate"]),
    ("read the", ["book", "letter", "sign", "paper", "note"]),
    ("close the", ["door", "book", "box", "window", "gate"]),
    # Common phrases
    ("good", ["morning", "night", "day", "luck", "time"]),
    ("thank", ["you", "them", "her", "him", "us"]),
    ("how", ["are", "is", "was", "do", "can"]),
    ("what", ["is", "are", "was", "do", "can"]),
]


def generate_text_sequences(count: int, patterns: list | None = None) -> list[list[str]]:
    """
    Generate token sequences from language patterns for pre-teaching.
    Each sequence is a context + correct continuation.
    """
    if patterns is None:
        patterns = PATTERN_TEMPLATES

    sequences = []
    for _ in range(count):
        context_str, continuations = random.choice(patterns)
        context_tokens = context_str.split()
        next_token = random.choice(continuations)
        sequences.append(context_tokens + [next_token])

    return sequences


class TextPredictionEnv(Environment):
    """
    Next-token prediction environment.

    Each round presents a context (1-3 tokens) and 5 candidate
    continuations. The agent picks the most likely next token.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1):
        self.difficulty = difficulty
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.correct_token: str = ""

        # Difficulty controls how many patterns and how tricky distractors are
        if difficulty <= 1:
            self.patterns = PATTERN_TEMPLATES[:10]  # simple subset
        elif difficulty <= 2:
            self.patterns = PATTERN_TEMPLATES[:18]
        else:
            self.patterns = PATTERN_TEMPLATES

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        context_str, continuations = random.choice(self.patterns)
        self.context_tokens = context_str.split()
        self.correct_token = random.choice(continuations)

        # Build options: correct + 4 distractors from other patterns
        self.correct_idx = random.randint(0, 4)
        self.options = []
        used = {self.correct_token}

        # Collect distractors from other patterns' continuations
        all_tokens = set()
        for _, conts in self.patterns:
            all_tokens.update(conts)
        distractor_pool = list(all_tokens - used)

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(self.correct_token)
            else:
                if distractor_pool:
                    d = random.choice(distractor_pool)
                    distractor_pool.remove(d)
                    used.add(d)
                    self.options.append(d)
                else:
                    self.options.append(f"word{i}")

    def get_problem_tokens(self) -> list[str]:
        """Return context tokens for WM observation."""
        return self.context_tokens + ["→"]

    def get_option_tokens(self) -> list[list[str]]:
        """Return each option as a token list."""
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
        """Fallback tensor observation for non-token WMs."""
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((25, 30, 45))
        font_lg = pygame.font.SysFont("monospace", 28, bold=True)
        font_md = pygame.font.SysFont("monospace", 20)
        font_sm = pygame.font.SysFont("monospace", 16)

        # Context display
        context = " ".join(self.context_tokens) + " ___"
        surf = font_lg.render(context, True, (220, 220, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 80))

        # Options
        for i, opt in enumerate(self.options):
            x = 30 + i * 115
            y = 200
            color = (80, 140, 255) if i == self.correct_idx else (70, 70, 90)
            pygame.draw.rect(screen, color, (x, y, 100, 45), 0, 8)
            label = font_md.render(opt, True, (255, 255, 255))
            screen.blit(label, (x + 50 - label.get_width() // 2, y + 10))
            idx_label = font_sm.render(f"[{i}]", True, (150, 150, 150))
            screen.blit(idx_label, (x + 50 - idx_label.get_width() // 2, y + 50))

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
            screen.blit(surf, (20, 330 + i * 25))
