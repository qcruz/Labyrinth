"""
Response Quality Environment — Can the AN identify well-structured responses?

Presents a prompt and 5 response options of varying quality levels.
The AN must pick the best-structured response. This trains the
evaluation capability needed for conversational absorption — the AN
must learn to identify valuable conversation segments before they
can be selectively absorbed into the WM.

Quality dimensions:
  - Completeness: full sentence vs fragment
  - Structure: natural word order vs scrambled
  - Relevance: on-topic vs off-topic
  - Richness: multi-fact vs single-token

Reward:
  +2.0 for picking the highest-quality response
  +0.5 for picking a medium-quality response
  -1.0 for picking a low-quality response

Difficulty levels:
  1: Clear quality gap (complete sentence vs word salad)
  2: Subtler distinctions (good vs okay structure)
  3: Nuanced (both reasonable, one more complete)
"""

import random
import torch
from .base import Environment

from ..data_generators.facts_generator import CAPITALS, CATEGORIES, ELEMENTS, DAYS


def _generate_quality_set() -> list[dict]:
    """Generate prompt + responses at different quality levels.

    Each entry: {
        "prompt": list[str],
        "responses": list[(list[str], int)]  # (tokens, quality_level 0-3)
    }
    """
    entries = []

    # Geography responses
    for country, capital in CAPITALS.items():
        prompt = ["what", "capital", country]

        responses = [
            # Quality 3 (excellent): full natural sentence
            (["the", "capital", "of", country, "is", capital], 3),
            # Quality 2 (good): correct but terse
            ([capital], 2),
            # Quality 1 (poor): scrambled/incomplete
            ([capital, "the", "capital", country], 1),
            # Quality 0 (bad): wrong/irrelevant
            (["the", "weather", "is", "nice", "today"], 0),
            # Quality 0 (bad): random tokens
            ([random.choice(list(CAPITALS.values())),
              "jump", "blue", country], 0),
        ]
        entries.append({"prompt": prompt, "responses": responses})

    # Taxonomy responses
    for category, members in CATEGORIES.items():
        for member in members[:2]:
            prompt = ["what", member]
            responses = [
                (["a", member, "is", "a", category], 3),
                ([category], 2),
                ([member, "a", "is", category], 1),
                (["the", "sky", "is", "blue"], 0),
                ([random.choice(["jump", "red", "fast"]),
                  member, random.choice(["blue", "run"])], 0),
            ]
            entries.append({"prompt": prompt, "responses": responses})

    # Temporal responses
    for i, day in enumerate(DAYS[:-1]):
        next_day = DAYS[i + 1]
        prompt = ["what", "after", day]
        responses = [
            ([next_day, "comes", "after", day], 3),
            ([next_day], 2),
            ([day, next_day, "after", "comes"], 1),
            (["the", "cat", "sat", "on", "the", "mat"], 0),
            ([random.choice(DAYS), "red", day], 0),
        ]
        entries.append({"prompt": prompt, "responses": responses})

    # Science responses
    for element, props in ELEMENTS.items():
        prompt = ["tell", "about", element]
        responses = [
            ([element, "is", "a", props["state"], "with",
              "symbol", props["symbol"], "and", "atomic",
              "number", props["number"]], 3),
            ([element, "has", "symbol", props["symbol"]], 2),
            ([props["symbol"], element, "is"], 1),
            (["birds", "can", "fly"], 0),
            ([element, "jump", "blue", "fast"], 0),
        ]
        entries.append({"prompt": prompt, "responses": responses})

    # Multi-fact geography (tests richness dimension)
    from ..data_generators.facts_generator import CONTINENTS
    for country, capital in list(CAPITALS.items())[:10]:
        continent = None
        for cont, countries in CONTINENTS.items():
            if country in countries:
                continent = cont
                break
        if not continent:
            continue
        prompt = ["tell", "about", country]
        responses = [
            ([country, "is", "in", continent, "and", "its",
              "capital", "is", capital], 3),
            ([country, "has", "capital", capital], 2),
            ([capital, country, continent], 1),
            (["water", "is", "wet"], 0),
            ([country, "purple", "sing"], 0),
        ]
        entries.append({"prompt": prompt, "responses": responses})

    return entries


class ResponseQualityEnv(Environment):
    """
    Response quality evaluation environment.

    Each round presents a prompt and 5 response options at different
    quality levels. The AN must learn to identify the best-structured
    response — training the evaluation capability for conversational
    absorption.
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
        self.options: list[list[str]] = []
        self.quality_levels: list[int] = []
        self.best_idx: int = 0

        self._entries = _generate_quality_set()

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        entry = random.choice(self._entries)
        self.context_tokens = list(entry["prompt"])

        responses = list(entry["responses"])
        random.shuffle(responses)

        if self.difficulty <= 1:
            # Full spread: quality 3, 2, 1, 0, 0
            pass  # use all 5 as-is
        elif self.difficulty <= 2:
            # Make it harder: replace quality 0s with quality 1s
            upgraded = []
            for tokens, quality in responses:
                if quality == 0 and random.random() < 0.5:
                    # Generate a medium-quality alternative
                    upgraded.append((tokens, 1))
                else:
                    upgraded.append((tokens, quality))
            responses = upgraded
        # difficulty 3: all responses are quality 1-3 (future)

        self.options = []
        self.quality_levels = []
        self.best_idx = 0
        best_quality = -1

        for i, (tokens, quality) in enumerate(responses[:5]):
            self.options.append(tokens)
            self.quality_levels.append(quality)
            if quality > best_quality:
                best_quality = quality
                self.best_idx = i

        # Pad if needed
        while len(self.options) < 5:
            self.options.append(["unknown"])
            self.quality_levels.append(0)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return self.options

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1

        chosen_quality = self.quality_levels[action]
        best_quality = max(self.quality_levels)

        if chosen_quality == best_quality:
            correct = True
            self.correct_count += 1
            self.streak += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        elif chosen_quality >= 2:
            correct = False
            self.streak = 0
            reward = 0.5  # medium quality — partial credit
        else:
            correct = False
            self.streak = 0
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "streak": self.streak,
            "accuracy": accuracy,
            "score": self.correct_count,
            "chosen_quality": chosen_quality,
            "best_quality": best_quality,
        }

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
