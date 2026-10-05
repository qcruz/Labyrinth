"""
Facts Q&A — Relational knowledge retrieval from factual triples.

The agent sees a partial triple (entity + relation) and must predict
the missing entity from 5 options. Tests whether the WM can absorb
structured factual knowledge and whether the AN can retrieve it.

This is a third domain alongside math and text — relational facts use
a different vocabulary and structure than either.

Actions: 0-4 (select answer from options)

The token-native path uses observe_tokens() + get_problem_tokens().
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


# Question templates: (context_tokens, correct_answer, distractor_pool_fn)
def _build_questions() -> list[tuple[list[str], str, list[str]]]:
    """Build all possible questions from the fact database."""
    questions = []

    # Capital questions: "France has_capital ?" -> Paris
    for country, capital in CAPITALS.items():
        all_capitals = list(CAPITALS.values())
        questions.append(
            ([country, "has_capital"], capital, [c for c in all_capitals if c != capital])
        )
        # Reverse: "Paris is_capital_of ?" -> France
        all_countries = list(CAPITALS.keys())
        questions.append(
            ([capital, "is_capital_of"], country, [c for c in all_countries if c != country])
        )

    # Continent questions: "France is_in ?" -> Europe
    for continent, countries in CONTINENTS.items():
        all_continents = list(CONTINENTS.keys())
        for country in countries:
            questions.append(
                ([country, "is_in"], continent,
                 [c for c in all_continents if c != continent])
            )

    # Element symbol: "oxygen has_symbol ?" -> O
    for element, props in ELEMENTS.items():
        all_symbols = [p["symbol"] for p in ELEMENTS.values()]
        questions.append(
            ([element, "has_symbol"], props["symbol"],
             [s for s in all_symbols if s != props["symbol"]])
        )

    # Taxonomy: "cat is_a ?" -> mammal
    for category, members in CATEGORIES.items():
        all_categories = list(CATEGORIES.keys())
        for member in members:
            questions.append(
                ([member, "is_a"], category,
                 [c for c in all_categories if c != category])
            )

    # Temporal: "Monday followed_by ?" -> Tuesday
    for i, day in enumerate(DAYS):
        next_day = DAYS[(i + 1) % len(DAYS)]
        questions.append(
            ([day, "followed_by"], next_day,
             [d for d in DAYS if d != next_day])
        )

    for i, month in enumerate(MONTHS):
        next_month = MONTHS[(i + 1) % len(MONTHS)]
        questions.append(
            ([month, "followed_by"], next_month,
             [m for m in MONTHS if m != next_month])
        )

    return questions


class FactsQAEnv(Environment):
    """
    Factual knowledge retrieval environment.

    Each round presents an entity + relation and 5 candidate answers.
    The agent picks the correct completion of the triple.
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

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        all_questions = _build_questions()

        if difficulty <= 1:
            # Capitals + taxonomy only
            self.questions = [q for q in all_questions
                              if q[0][1] in ("has_capital", "is_capital_of", "is_a")]
        elif difficulty <= 2:
            # Add continents + elements
            self.questions = [q for q in all_questions
                              if q[0][1] in ("has_capital", "is_capital_of", "is_a",
                                             "is_in", "has_symbol")]
        else:
            self.questions = all_questions

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    def _generate_problem(self) -> None:
        context, correct, distractors = random.choice(self.questions)
        self.context_tokens = list(context)

        self.correct_idx = random.randint(0, 4)
        self.options = []

        pool = list(distractors)
        random.shuffle(pool)

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            else:
                if pool:
                    self.options.append(pool.pop())
                else:
                    self.options.append(f"unknown{i}")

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

        screen.fill((25, 35, 30))
        font_lg = pygame.font.SysFont("monospace", 24, bold=True)
        font_md = pygame.font.SysFont("monospace", 18)
        font_sm = pygame.font.SysFont("monospace", 14)

        context = " ".join(self.context_tokens) + " ___"
        surf = font_lg.render(context, True, (200, 255, 200))
        screen.blit(surf, (300 - surf.get_width() // 2, 80))

        for i, opt in enumerate(self.options):
            x = 30 + i * 115
            y = 200
            color = (60, 160, 80) if i == self.correct_idx else (60, 70, 65)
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
            surf = font_sm.render(s, True, (140, 160, 150))
            screen.blit(surf, (20, 330 + i * 25))
