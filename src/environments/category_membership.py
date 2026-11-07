"""
Category Membership — "Which of these is a [category]?" via control tokens.

The agent sees a category name in context and uses control tokens to identify
which option belongs to that category:
  1. Category + relation presented as context
  2. `retrieve` (optional) — pull WM neighbors for signal
  3. `optionState` — switch to content selection, see 5 candidates
  4. Pick correct member — scored, advance to next question

Inverts the FactsQA structure: "mammal includes ?" -> cat (one-to-many)
vs FactsQA's "cat is_a ?" -> mammal (many-to-one).

Multiple rounds per episode.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

from ..data_generators.facts_generator import (
    CATEGORIES, CONTINENTS, ELEMENTS, CAPITALS,
)


def _build_membership_questions() -> list[tuple[list[str], str, list[str]]]:
    """Build all membership questions: category -> member."""
    questions = []

    all_members = []
    for members in CATEGORIES.values():
        all_members.extend(members)

    for category, members in CATEGORIES.items():
        for member in members:
            distractors = [m for m in all_members if m not in members]
            questions.append(
                ([category, "includes"], member, distractors)
            )

    all_countries = list(CAPITALS.keys())
    for continent, countries in CONTINENTS.items():
        for country in countries:
            distractors = [c for c in all_countries if c not in countries]
            questions.append(
                ([continent, "contains"], country, distractors)
            )

    state_groups: dict[str, list[str]] = {}
    for elem, props in ELEMENTS.items():
        state_groups.setdefault(props["state"], []).append(elem)

    all_elements = list(ELEMENTS.keys())
    for state, elems in state_groups.items():
        for elem in elems:
            distractors = [e for e in all_elements if e not in elems]
            questions.append(
                ([state, "includes"], elem, distractors)
            )

    return questions


class CategoryMembershipEnv(ControlEnv):
    """
    Category membership via control tokens with optionState.

    Each round: category in context → retrieve (optional) → optionState →
    pick member → scored → next question.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        all_questions = _build_membership_questions()
        if difficulty <= 1:
            categories = set(CATEGORIES.keys())
            self.questions = [q for q in all_questions
                              if q[0][0] in categories]
        elif difficulty <= 2:
            self.questions = [q for q in all_questions
                              if q[0][1] in ("includes", "contains")]
        else:
            self.questions = all_questions

        self.current_question: list[str] = []
        self.correct_answer: str = ""
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        context, correct, distractors = random.choice(self.questions)
        self.current_question = list(context)
        self.correct_answer = correct
        self.steps_this_round = 0

        self._answer_correct_idx = random.randint(0, 4)
        pool = list(distractors)
        random.shuffle(pool)
        self._answer_options = []
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(f"unknown{i}")

        self.context_tokens = self.current_question + ["?"]
        self.working_buffer = list(self.current_question)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= len(self.current_question) and opt == CTRL_RETRIEVE:
                return i
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self.correct_answer
        info["question"] = " ".join(self.current_question)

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
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
