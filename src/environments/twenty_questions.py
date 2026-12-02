"""
Twenty Questions — Information-theoretic questioning strategy.

A secret target is chosen from a category. The agent asks yes/no
questions to narrow down the target. Teaches efficient information
extraction — each question should eliminate roughly half the remaining
candidates.

The agent sees the category, question history, and remaining candidate
count as WM tokens. Questions are pre-built from WM-relevant attributes.

Actions: 0-4 map to 5 candidate questions (attributes to ask about).
"""

import random
import torch
from .base import Environment


# Knowledge domains with attributes
DOMAINS = {
    "animal": {
        "targets": ["cat", "dog", "eagle", "shark", "frog", "snake",
                     "elephant", "penguin", "spider", "whale"],
        "attributes": {
            "has_legs": {"cat", "dog", "eagle", "frog", "elephant", "spider"},
            "can_fly": {"eagle"},
            "lives_water": {"shark", "frog", "whale", "penguin"},
            "is_mammal": {"cat", "dog", "elephant", "whale"},
            "is_large": {"elephant", "shark", "whale"},
            "is_small": {"frog", "spider"},
            "has_fur": {"cat", "dog"},
            "is_cold_blooded": {"shark", "frog", "snake", "spider"},
            "has_tail": {"cat", "dog", "shark", "snake", "whale"},
            "is_predator": {"cat", "eagle", "shark", "snake", "spider"},
        },
    },
    "country": {
        "targets": ["France", "Japan", "Brazil", "Egypt", "Canada",
                     "India", "Australia", "Mexico", "Norway", "Kenya"],
        "attributes": {
            "in_Europe": {"France", "Norway"},
            "in_Asia": {"Japan", "India"},
            "in_Americas": {"Brazil", "Canada", "Mexico"},
            "in_Africa": {"Egypt", "Kenya"},
            "is_island": {"Japan", "Australia"},
            "is_large": {"Brazil", "Canada", "India", "Australia"},
            "is_cold": {"Canada", "Norway"},
            "is_tropical": {"Brazil", "India", "Kenya", "Mexico"},
            "has_desert": {"Egypt", "Australia"},
            "speaks_english": {"Canada", "Australia", "India", "Kenya"},
        },
    },
    "object": {
        "targets": ["book", "phone", "chair", "car", "lamp",
                     "clock", "mirror", "piano", "knife", "ball"],
        "attributes": {
            "is_electronic": {"phone", "lamp", "clock"},
            "has_legs": {"chair"},
            "is_heavy": {"car", "piano", "chair"},
            "is_sharp": {"knife"},
            "is_round": {"ball", "clock", "mirror"},
            "makes_sound": {"phone", "clock", "piano"},
            "is_portable": {"book", "phone", "knife", "ball"},
            "has_screen": {"phone", "clock"},
            "is_furniture": {"chair", "lamp", "mirror"},
            "uses_paper": {"book"},
        },
    },
}


class TwentyQuestionsEnv(Environment):

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, max_questions: int = 8, rounds: int = 10):
        self.max_questions = max_questions
        self.max_rounds = rounds

        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self.question_count = 0

        self._domain_name = ""
        self._domain = {}
        self._target = ""
        self._remaining: set = set()
        self._asked: list[str] = []
        self._answers: list[str] = []

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self._option_attrs: list[str] = []

    def _new_round(self):
        self._domain_name = random.choice(list(DOMAINS.keys()))
        self._domain = DOMAINS[self._domain_name]
        self._target = random.choice(self._domain["targets"])
        self._remaining = set(self._domain["targets"])
        self._asked = []
        self._answers = []
        self.question_count = 0
        self._setup_question()

    def _setup_question(self):
        # Context: domain + remaining count + recent Q&A
        self.context_tokens = [
            "twenty_questions", self._domain_name,
            f"remaining_{len(self._remaining)}",
        ]
        # Add recent Q&A pairs
        for attr, ans in zip(self._asked[-3:], self._answers[-3:]):
            self.context_tokens.extend([attr, ans])

        # Pick 5 unasked attributes that best split remaining candidates
        available_attrs = [a for a in self._domain["attributes"]
                          if a not in self._asked]

        if not available_attrs:
            available_attrs = list(self._domain["attributes"].keys())

        # Score attributes by how well they split remaining candidates
        scored = []
        for attr in available_attrs:
            has_attr = self._domain["attributes"][attr] & self._remaining
            split_quality = min(len(has_attr), len(self._remaining) - len(has_attr))
            scored.append((attr, split_quality))

        scored.sort(key=lambda x: -x[1])
        top_attrs = [a for a, _ in scored[:4]]

        # Pad to exactly 4 question options
        while len(top_attrs) < 4:
            top_attrs.append(top_attrs[-1] if top_attrs else "skip")

        # 5th option: guess (name a remaining candidate)
        guess_target = random.choice(list(self._remaining)) if self._remaining else "unknown"

        self._option_attrs = top_attrs
        self.options = top_attrs + [f"guess_{guess_target}"]
        self._guess_target = guess_target

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else "skip"
        self.question_count += 1

        if chosen.startswith("guess_"):
            # Agent is guessing the target
            guess = chosen[6:]  # strip "guess_"
            if guess == self._target:
                efficiency = max(0, self.max_questions - self.question_count) / self.max_questions
                reward = 1.0 + 2.0 * efficiency
                self.correct_count += 1
            else:
                reward = -1.0
            self.total_count += 1
            self.round += 1
            if self.round < self.max_rounds:
                self._new_round()

        elif chosen in self._domain.get("attributes", {}):
            # Agent asks a question
            has_attr = self._domain["attributes"][chosen]
            if self._target in has_attr:
                answer = "yes"
                self._remaining = self._remaining & has_attr
            else:
                answer = "no"
                self._remaining = self._remaining - has_attr

            self._asked.append(chosen)
            self._answers.append(answer)

            # Small reward for good splits
            reward = 0.1

            if self.question_count >= self.max_questions:
                # Out of questions — auto-guess
                if self._remaining and self._target in self._remaining:
                    if len(self._remaining) == 1:
                        reward = 1.0  # narrowed to one
                        self.correct_count += 1
                    else:
                        reward = -1.0
                else:
                    reward = -1.0
                self.total_count += 1
                self.round += 1
                if self.round < self.max_rounds:
                    self._new_round()
            else:
                self._setup_question()
        else:
            reward = -0.1
            self._setup_question()

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": reward > 0,
            "accuracy": accuracy,
            "questions_used": self.question_count,
            "remaining": len(self._remaining),
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
