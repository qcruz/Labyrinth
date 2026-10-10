"""
Topic Continuation — Pick the on-topic response given conversational context.

The agent sees a short conversational exchange (2-3 turns on a topic)
and must pick which of 5 response tokens continues the topic coherently.
One option is on-topic, four are from different topics.

This tests whether the AN can use WM knowledge to maintain topical
coherence — a core conversational sub-skill.

Difficulty levels:
  1: Single topic, clear on/off-topic distinction
  2: Related topics (e.g., animals vs specific animals)
  3: Subtle topic shifts

Actions: 0-4 (select answer from options)
"""

import random
import torch
from .base import Environment


# Topic clusters: each topic has context patterns and continuation tokens
TOPICS = {
    "weather": {
        "contexts": [
            ["the", "weather", "is"],
            ["it", "is", "sunny"],
            ["it", "is", "raining"],
            ["the", "sky", "is"],
            ["today", "feels", "warm"],
        ],
        "continuations": ["sunny", "cloudy", "warm", "cold", "raining",
                          "windy", "hot", "cool", "stormy", "foggy"],
    },
    "food": {
        "contexts": [
            ["i", "like", "eating"],
            ["my", "favorite", "food"],
            ["lets", "cook", "some"],
            ["dinner", "will", "be"],
            ["breakfast", "is", "ready"],
        ],
        "continuations": ["pizza", "pasta", "sushi", "rice", "soup",
                          "salad", "bread", "fruit", "chicken", "fish"],
    },
    "animals": {
        "contexts": [
            ["my", "pet", "is"],
            ["i", "saw", "a"],
            ["the", "animal", "was"],
            ["at", "the", "zoo"],
            ["animals", "can", "be"],
        ],
        "continuations": ["cat", "dog", "bird", "fish", "horse",
                          "rabbit", "turtle", "elephant", "lion", "bear"],
    },
    "colors": {
        "contexts": [
            ["my", "favorite", "color"],
            ["the", "color", "is"],
            ["paint", "it", "with"],
            ["the", "shirt", "is"],
            ["a", "bright", "shade"],
        ],
        "continuations": ["red", "blue", "green", "yellow", "purple",
                          "orange", "white", "black", "pink", "brown"],
    },
    "numbers": {
        "contexts": [
            ["the", "number", "is"],
            ["count", "to", "the"],
            ["add", "these", "numbers"],
            ["the", "answer", "is"],
            ["how", "many", "are"],
        ],
        "continuations": ["one", "two", "three", "four", "five",
                          "six", "seven", "eight", "nine", "ten"],
    },
    "places": {
        "contexts": [
            ["i", "went", "to"],
            ["the", "city", "of"],
            ["traveling", "to", "the"],
            ["we", "visited", "the"],
            ["the", "country", "is"],
        ],
        "continuations": ["Paris", "London", "Tokyo", "Rome", "Berlin",
                          "Cairo", "Delhi", "Moscow", "Sydney", "Toronto"],
    },
}


def _teaching_sequences() -> list[list[str]]:
    """Generate teaching sequences that link contexts to continuations."""
    sequences = []
    for topic_data in TOPICS.values():
        for ctx in topic_data["contexts"]:
            for cont in topic_data["continuations"]:
                sequences.append(ctx + [cont])
    return sequences


def topic_continuation_starter_library(tier: str = "standard") -> list[list[str]]:
    """Teaching sequences for topic continuation."""
    base = _teaching_sequences()
    counts = {"minimal": 1, "standard": 3, "comprehensive": 8}
    n = counts.get(tier, 3)
    result = []
    for _ in range(n):
        batch = list(base)
        random.shuffle(batch)
        result.extend(batch)
    return result


class TopicContinuationEnv(Environment):
    """
    Topic continuation environment.

    Each round: given a context from one topic, pick the continuation
    token that belongs to the same topic.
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

        topic_names = list(TOPICS.keys())
        if difficulty <= 1:
            self.active_topics = topic_names[:4]
        elif difficulty <= 2:
            self.active_topics = topic_names[:5]
        else:
            self.active_topics = topic_names

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self) -> None:
        # Pick a topic and a context from it
        topic_name = random.choice(self.active_topics)
        topic = TOPICS[topic_name]
        self.context_tokens = list(random.choice(topic["contexts"]))

        # Correct answer: a continuation from the same topic
        correct = random.choice(topic["continuations"])

        # Distractors: continuations from OTHER topics
        other_topics = [t for t in self.active_topics if t != topic_name]
        distractors = []
        for ot in other_topics:
            distractors.extend(TOPICS[ot]["continuations"])
        random.shuffle(distractors)

        self.correct_idx = random.randint(0, 4)
        self.options = []
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            elif distractors:
                self.options.append(distractors.pop())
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

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
