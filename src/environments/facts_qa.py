"""
Facts Q&A — Relational knowledge retrieval via control tokens.

The agent sees a partial triple (entity + relation) in context and uses
control tokens to answer:
  1. Question presented as context (entity + relation + "?")
  2. `retrieve` (optional) — pull WM neighbors to strengthen signal
  3. `optionState` — switch to content selection mode, see 5 answer options
  4. Pick correct answer — scored, advance to next question

Tests whether the WM can absorb structured factual knowledge and whether
the AN can retrieve and select correct answers through the control workflow.

Multiple rounds per episode — each answer scores and advances.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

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

    def __init__(self, difficulty: int = 1, max_rounds: int = 100,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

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

        # Context shows the question
        self.context_tokens = self.current_question + ["?"]
        self.working_buffer = list(self.current_question)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        # No generate/review/submit/absorb/skip for MC — just retrieve + optionState
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_correct_idx(self) -> int:
        """Guide: optionState immediately (or retrieve first)."""
        for i, opt in enumerate(self.options):
            # If we haven't retrieved yet, retrieve first
            if len(self.working_buffer) <= len(self.current_question) and opt == CTRL_RETRIEVE:
                return i
            # Otherwise, enter option state
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return answer options for content selection."""
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Score the answer selection."""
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
            self.submitted = True  # end episode

        return reward

    def _do_retrieve(self, info: dict) -> float:
        """Retrieve WM neighbors related to the question."""
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 4:
                    break
        except Exception:
            pass

        if len(new_tokens) < 3:
            for seed in seed_tokens:
                sid = self._wm.vocab.get(seed)
                if sid is None:
                    continue
                for nb_id in list(self._wm._neighbors.get(sid, set()))[:6]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude and len(nb) > 1 and not nb.startswith("<"):
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 4:
                        break
                if len(new_tokens) >= 4:
                    break

        self.working_buffer.extend(new_tokens)
        self.context_tokens = self.current_question + ["context:"] + self.working_buffer[-5:] + ["?"]
        info["retrieved"] = new_tokens
        return 0.1 * len(new_tokens)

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
        if not done and not self._in_option_state:
            reward += -0.02  # step penalty (not during content selection)
        return obs, reward, done, info
