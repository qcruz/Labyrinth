"""
Gap Detection (Insight Benchmark) — Can the AN identify what it knows?

Presents 5 questions as options via optionState. The agent must pick a question
it CAN answer (one where the WM has coverage). This tests meta-knowledge of WM
contents — the agent must recognize which domains its WM covers.

Retrieve is critical here — the AN must check WM before picking.

Difficulty levels:
  1: 1 answerable + 4 unanswerable (clear signal)
  2: 2 answerable + 3 unanswerable (partial coverage)
  3: 3 answerable + 2 unanswerable (most are answerable)

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv

from ..data_generators.facts_generator import (
    CAPITALS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


# Answerable question templates (from taught domains)
def _answerable_pool() -> list[tuple[list[str], str]]:
    pool = []
    for country, capital in CAPITALS.items():
        pool.append(([country, "has_capital"], "geography"))
    for category, members in CATEGORIES.items():
        for member in members[:2]:
            pool.append(([member, "is_a"], "taxonomy"))
    for element, props in ELEMENTS.items():
        pool.append(([element, "has_symbol"], "science"))
    for i, day in enumerate(DAYS[:-1]):
        pool.append(([day, "followed_by"], "temporal"))
    return pool


# Unanswerable question templates (domains NOT in the WM)
UNTAUGHT_DOMAINS = [
    (["{planet}", "has_mass"], ["mercury", "venus", "mars", "jupiter", "saturn", "neptune"]),
    (["{body}", "orbital_period"], ["earth", "mars", "jupiter", "saturn", "neptune", "pluto"]),
    (["{person}", "born_in"], ["newton", "einstein", "darwin", "galileo", "curie", "turing"]),
    (["{person}", "discovered"], ["newton", "einstein", "darwin", "galileo", "curie", "pasteur"]),
    (["{work}", "composed_by"], ["symphony5", "moonlight", "requiem", "bohemian", "imagine"]),
    (["{city}", "population"], ["london", "mumbai", "shanghai", "lagos", "seoul", "lima"]),
    (["{material}", "melting_point"], ["glass", "plastic", "steel", "aluminum", "titanium"]),
    (["{language}", "spoken_in"], ["mandarin", "hindi", "swahili", "portuguese", "arabic"]),
    (["{disease}", "caused_by"], ["malaria", "cholera", "typhoid", "dengue", "plague"]),
    (["{mountain}", "height"], ["everest", "k2", "kangchenjunga", "lhotse", "makalu"]),
]


def _unanswerable_pool() -> list[tuple[list[str], str]]:
    pool = []
    for template, entities in UNTAUGHT_DOMAINS:
        for entity in entities:
            tokens = [entity if t.startswith("{") else t for t in template]
            pool.append((tokens, "untaught"))
    return pool


class GapDetectionEnv(ControlEnv):
    """
    Gap detection via control tokens.

    Each round: "which can you answer?" → retrieve → optionState → pick.
    Multiple correct answers possible (any answerable question scores).
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 100,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        self._answerable = _answerable_pool()
        self._unanswerable = _unanswerable_pool()

        if difficulty <= 1:
            self.num_answerable = 1
        elif difficulty <= 2:
            self.num_answerable = 2
        else:
            self.num_answerable = 3

        self._answer_options: list[str] = []
        self._answerable_indices: list[int] = []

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
        self.context_tokens = ["which", "can", "you", "answer", "?"]
        self.working_buffer = ["which", "can", "you", "answer"]

        num_ans = self.num_answerable
        num_unans = 5 - num_ans

        answerable = random.sample(self._answerable, min(num_ans, len(self._answerable)))
        unanswerable = random.sample(self._unanswerable, min(num_unans, len(self._unanswerable)))

        items = [(q, True) for q, _ in answerable] + [(q, False) for q, _ in unanswerable]
        random.shuffle(items)

        self._answer_options = []
        self._answerable_indices = []
        for i, (q_tokens, is_ans) in enumerate(items):
            # Join multi-token questions into single option strings
            self._answer_options.append(" ".join(q_tokens))
            if is_ans:
                self._answerable_indices.append(i)

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_content_options(self) -> tuple[list[str], int]:
        # First answerable index is the "correct" one for training signal
        correct_idx = self._answerable_indices[0] if self._answerable_indices else 0
        return list(self._answer_options), correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = idx in self._answerable_indices
        info["correct"] = correct
        info["num_answerable"] = len(self._answerable_indices)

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
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
