"""
Context Recall — Can the AN retrieve information observed earlier in the episode?

Each round has two phases:
  1. TEACH: A fact is presented as tokens and observed into the WM
  2. QUERY: The agent is asked about that fact and must pick the right answer

This tests whether the WM+AN can function as short-term conversational
memory — information presented in the current conversation should be
retrievable moments later.

Difficulty levels:
  1: Single fact, immediate recall (1 teach then 1 query)
  2: Two facts taught, then queried (must distinguish)
  3: Three facts with distractor facts between teach and query

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment


# Fact templates: (teach_sequence, query_context, correct_answer, distractor_pool)
# These use simple "X is Y" patterns that are easy to generate dynamically
NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Hank"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "white", "black"]
ANIMALS = ["cat", "dog", "bird", "fish", "horse", "rabbit", "turtle", "frog"]
FOODS = ["pizza", "pasta", "sushi", "tacos", "curry", "salad", "soup", "bread"]
CITIES = ["Paris", "London", "Tokyo", "Rome", "Berlin", "Cairo", "Delhi", "Moscow"]

FACT_TEMPLATES = [
    {
        "relation": "likes_color",
        "pool_a": NAMES,
        "pool_b": COLORS,
        "teach_fmt": lambda a, b: [a, "likes", "color", b],
        "query_fmt": lambda a: [a, "likes", "color"],
    },
    {
        "relation": "has_pet",
        "pool_a": NAMES,
        "pool_b": ANIMALS,
        "teach_fmt": lambda a, b: [a, "has", "pet", b],
        "query_fmt": lambda a: [a, "has", "pet"],
    },
    {
        "relation": "favorite_food",
        "pool_a": NAMES,
        "pool_b": FOODS,
        "teach_fmt": lambda a, b: [a, "favorite", "food", b],
        "query_fmt": lambda a: [a, "favorite", "food"],
    },
    {
        "relation": "lives_in",
        "pool_a": NAMES,
        "pool_b": CITIES,
        "teach_fmt": lambda a, b: [a, "lives", "in", b],
        "query_fmt": lambda a: [a, "lives", "in"],
    },
]


class ContextRecallEnv(Environment):
    """
    Context recall environment.

    Each episode: teach facts via WM observation, then query them.
    The WM should retain the taught facts for immediate retrieval.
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

        # Facts taught this episode (for generating queries)
        self._taught_facts: list[dict] = []
        self._query_queue: list[dict] = []
        self._in_query_phase: bool = False

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._taught_facts = []
        self._query_queue = []
        self._in_query_phase = False
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_fact(self) -> dict:
        """Generate a random fact."""
        template = random.choice(FACT_TEMPLATES)
        entity = random.choice(template["pool_a"])
        value = random.choice(template["pool_b"])
        return {
            "template": template,
            "entity": entity,
            "value": value,
            "teach_tokens": template["teach_fmt"](entity, value),
            "query_tokens": template["query_fmt"](entity),
            "distractors": [v for v in template["pool_b"] if v != value],
        }

    def _generate_problem(self) -> None:
        if self._query_queue:
            # Query phase: ask about a taught fact
            fact = self._query_queue.pop(0)
            self.context_tokens = fact["query_tokens"]
            self._in_query_phase = True

            self.correct_idx = random.randint(0, 4)
            pool = list(fact["distractors"])
            random.shuffle(pool)

            self.options = []
            for i in range(5):
                if i == self.correct_idx:
                    self.options.append(fact["value"])
                elif pool:
                    self.options.append(pool.pop())
                else:
                    self.options.append(f"unknown{i}")
        else:
            # Teach phase: present new facts, then queue queries
            num_facts = min(self.difficulty, 3)
            self._taught_facts = []
            for _ in range(num_facts):
                fact = self._generate_fact()
                self._taught_facts.append(fact)

            # Queue queries for all taught facts
            self._query_queue = list(self._taught_facts)
            random.shuffle(self._query_queue)

            # Present the first fact as the current "problem"
            # (the WM will observe these teach tokens)
            self.context_tokens = self._taught_facts[0]["teach_tokens"]
            self._in_query_phase = False

            # Set up a dummy query for the teach step
            # (the agent's answer doesn't matter during teach)
            fact = self._query_queue[0]
            self.correct_idx = random.randint(0, 4)
            pool = list(fact["distractors"])
            random.shuffle(pool)
            self.options = []
            for i in range(5):
                if i == self.correct_idx:
                    self.options.append(fact["value"])
                elif pool:
                    self.options.append(pool.pop())
                else:
                    self.options.append(f"unknown{i}")

    def get_problem_tokens(self) -> list[str]:
        if self._in_query_phase:
            return self.context_tokens + ["?"]
        else:
            # During teach phase, return all teach sequences
            # so the WM observes them
            tokens = []
            for fact in self._taught_facts:
                tokens.extend(fact["teach_tokens"])
            return tokens

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if not self._in_query_phase:
            # Teach phase — skip to query, no reward/penalty
            self._generate_problem()
            return torch.zeros(self.OBS_SIZE), 0.0, False, {
                "correct": False, "streak": self.streak,
                "accuracy": self.correct_count / max(self.total_count, 1),
                "score": self.correct_count, "phase": "teach",
            }

        # Query phase — evaluate the answer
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

        info = {
            "correct": correct,
            "streak": self.streak,
            "accuracy": self.correct_count / max(self.total_count, 1),
            "score": self.correct_count,
            "phase": "query",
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
