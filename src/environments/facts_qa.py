"""
Facts Q&A — Relational knowledge retrieval via control tokens.

The agent sees a partial triple (entity + relation) in context and uses
control tokens to answer:
  1. Question presented as context (entity + relation + "?")
  2. `retrieve` (optional) — pull WM neighbors to strengthen signal
  3. `optionState` — switch to content selection mode, see 5 answer options
  4. Pick correct answer — scored, advance to next question

D1-D8: Multiple choice (structured or natural language questions).
D9: TextGen generate mode — natural language question, AN must generate answer.
D10: Precise TextGen match required.

Multiple rounds per episode — each answer scores and advances.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

# Natural language question templates for D6+ (keyed by relation type)
_NL_TEMPLATES = {
    "has_capital": [
        "what is the capital of {entity}",
        "the capital of {entity} is",
        "name the capital city of {entity}",
    ],
    "is_capital_of": [
        "{entity} is the capital of which country",
        "which country has {entity} as its capital",
        "{entity} is the capital of",
    ],
    "is_a": [
        "what category does {entity} belong to",
        "{entity} is a type of",
        "what kind of thing is {entity}",
    ],
    "is_in": [
        "which continent is {entity} in",
        "{entity} is located in which continent",
        "what continent contains {entity}",
    ],
    "has_symbol": [
        "what is the chemical symbol for {entity}",
        "the symbol for {entity} is",
        "{entity} has the symbol",
    ],
    "includes": [
        "name something in the category {entity}",
        "give an example of {entity}",
        "what is a member of {entity}",
    ],
    "followed_by": [
        "what comes after {entity}",
        "{entity} is followed by",
        "what follows {entity}",
    ],
}

from ..data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


def _build_questions() -> list[tuple[list[str], str, list[str]]]:
    """Build all possible questions from the fact database."""
    questions = []

    for country, capital in CAPITALS.items():
        all_capitals = list(CAPITALS.values())
        questions.append(
            ([country, "has_capital"], capital, [c for c in all_capitals if c != capital])
        )
        all_countries = list(CAPITALS.keys())
        questions.append(
            ([capital, "is_capital_of"], country, [c for c in all_countries if c != country])
        )

    for continent, countries in CONTINENTS.items():
        all_continents = list(CONTINENTS.keys())
        for country in countries:
            questions.append(
                ([country, "is_in"], continent,
                 [c for c in all_continents if c != continent])
            )

    for element, props in ELEMENTS.items():
        all_symbols = [p["symbol"] for p in ELEMENTS.values()]
        questions.append(
            ([element, "has_symbol"], props["symbol"],
             [s for s in all_symbols if s != props["symbol"]])
        )

    for category, members in CATEGORIES.items():
        all_categories = list(CATEGORIES.keys())
        for member in members:
            questions.append(
                ([member, "is_a"], category,
                 [c for c in all_categories if c != category])
            )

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


class FactsQAEnv(ControlEnv):
    """
    Factual Q&A via control tokens with optionState.

    Each round: question in context → retrieve (optional) → optionState →
    pick answer → scored → next question.

    Multiple rounds per episode.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # D9+: generate mode — TextGen produces answer
        self.generate_mode = difficulty >= 9

        all_questions = _build_questions()
        if difficulty <= 1:
            self.questions = [q for q in all_questions
                              if q[0][1] in ("has_capital", "is_capital_of", "is_a")]
        elif difficulty <= 2:
            self.questions = [q for q in all_questions
                              if q[0][1] in ("has_capital", "is_capital_of", "is_a",
                                             "is_in", "has_symbol")]
        else:
            self.questions = all_questions

        self.current_question: list[str] = []
        self.correct_answer: str = ""
        self._relation: str = ""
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
        self._relation = context[1] if len(context) > 1 else ""
        self.steps_this_round = 0

        # D6+: natural language question format
        if self.difficulty >= 6 and self._relation in _NL_TEMPLATES:
            templates = _NL_TEMPLATES[self._relation]
            nl = random.choice(templates).format(entity=context[0])
            self.context_tokens = nl.split()
        else:
            self.context_tokens = self.current_question + ["?"]

        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

        if self.generate_mode:
            # No MC options in generate mode
            self._answer_options = []
            self._answer_correct_idx = 0
        else:
            # Build answer options (5 choices, correct at random position)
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

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return answer options for content selection."""
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Score the answer selection (MC mode)."""
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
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

    def _on_submit(self, info):
        """Score TextGen output in generate mode."""
        if not self.generate_mode:
            return super()._on_submit(info)

        self.total_count += 1
        # Check if correct answer appears in generated output
        generated = [t.lower() for t in self.output_buffer]
        expected = self.correct_answer.lower()
        expected_tokens = expected.split()

        # D9: answer must appear in output (contained match)
        # D10: exact match only
        if self.difficulty >= 10:
            correct = generated == expected_tokens
        else:
            correct = expected in " ".join(generated)

        info["correct"] = correct
        info["generated"] = self.output_buffer
        info["expected"] = self.correct_answer
        info["question"] = " ".join(self.context_tokens)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 3.0
        else:
            self.streak = 0
            reward = -0.5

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
        info["generate_mode"] = self.generate_mode

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty (not during content selection)
        return obs, reward, done, info
