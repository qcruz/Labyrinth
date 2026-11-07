"""
Topic Continuation — Pick the on-topic response via control tokens.

The agent sees a short conversational exchange and must pick which of 5
response tokens continues the topic coherently via optionState.
One option is on-topic, four are from different topics.

This tests whether the AN can use WM knowledge to maintain topical
coherence — a core conversational sub-skill.

Difficulty levels:
  1: Single topic, clear on/off-topic distinction
  2: Related topics
  3: Subtle topic shifts

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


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


class TopicContinuationEnv(ControlEnv):
    """
    Topic continuation via control tokens.

    Each round: context from one topic → retrieve → optionState →
    pick the continuation that belongs to the same topic.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        topic_names = list(TOPICS.keys())
        if difficulty <= 1:
            self.active_topics = topic_names[:4]
        elif difficulty <= 2:
            self.active_topics = topic_names[:5]
        else:
            self.active_topics = topic_names

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._new_question()

    def _new_question(self):
        topic_name = random.choice(self.active_topics)
        topic = TOPICS[topic_name]
        context = list(random.choice(topic["contexts"]))
        correct = random.choice(topic["continuations"])

        other_topics = [t for t in self.active_topics if t != topic_name]
        distractors = []
        for ot in other_topics:
            distractors.extend(TOPICS[ot]["continuations"])
        random.shuffle(distractors)

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(f"unknown{i}")

        self.context_tokens = context + ["?"]
        self.working_buffer = list(context)

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
