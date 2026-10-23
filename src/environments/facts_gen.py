"""
Facts Generation — Factual Q&A via control token workflow.

Same factual knowledge as FactsQA, but instead of selecting from options,
the AN uses the control token pipeline to generate text answers:
  1. Factual question presented as context (entity + relation)
  2. `retrieve` — pull WM neighbors related to the question
  3. `generate` — TextGen produces answer from working buffer
  4. `submit` — check if correct answer appears in output

Tests the full loop: WM retrieval → AN context assembly → TextGen
generation → factual accuracy of text output.

Multiple questions per episode — each submit scores and advances.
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


class FactsGenEnv(ControlEnv):
    """
    Factual generation via control tokens — AN retrieves context and
    generates text answers to factual questions.

    Requires WM and TextGen via set_tools().
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 10,
                 max_steps_per_round: int = 8, precision: int = 1):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round
        self.precision = precision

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
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_questions = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_questions = 0
        self._new_question()

    def _new_question(self):
        q_context, correct, _ = random.choice(self.questions)
        self.current_question = list(q_context)
        self.correct_answer = correct.lower()
        self.working_buffer = list(q_context)
        self.output_buffer = []
        self.steps_this_round = 0
        self.context_tokens = ["question:"] + q_context + ["answer:"]

    def _is_control_available(self, token: str) -> bool:
        if token == CTRL_OPTION_STATE:
            return False
        if token == CTRL_SKIP:
            return False
        if token == CTRL_SUBMIT:
            return len(self.output_buffer) > 0
        if token == CTRL_REVIEW:
            return len(self.output_buffer) > 0
        if token == CTRL_GENERATE:
            return self._textgen is not None and hasattr(self._textgen, 'generate')
        return super()._is_control_available(token)

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= len(self.current_question) and opt == CTRL_RETRIEVE:
                return i
            if not self.output_buffer and opt == CTRL_GENERATE:
                return i
            if self.output_buffer and opt == CTRL_SUBMIT:
                return i
        return 0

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
        self.context_tokens = (
            ["question:"] + self.current_question
            + ["context:"] + self.working_buffer[-5:]
            + ["answer:"]
        )
        info["retrieved"] = new_tokens
        return -0.1

    def _do_generate(self, info: dict) -> float:
        """Generate answer text from working buffer."""
        if not self._textgen or not self._textgen._trained:
            return -0.1

        try:
            prompt = self.working_buffer[-8:]
            gen = self._textgen.generate(
                prompt, max_tokens=10,
                temperature=0.7, top_k=30, repetition_penalty=1.3)
            new_tokens = gen[len(prompt):]
            self.output_buffer = list(new_tokens)
            info["generated"] = new_tokens
            return 0.1
        except Exception:
            return -0.1

    def _on_submit(self, info: dict) -> float:
        """Check if correct answer appears in generated output."""
        new_tokens = self.output_buffer
        all_text = " ".join(self.working_buffer + new_tokens).lower()
        new_text = " ".join(new_tokens).lower()

        if self.precision == 1:
            answer_found = self.correct_answer in all_text
        elif self.precision == 2:
            answer_found = self.correct_answer in all_text
        else:
            first_few = " ".join(new_tokens[:3]).lower()
            answer_found = self.correct_answer in first_few

        if answer_found:
            base_reward = 3.0
            if self.precision == 2 and new_tokens:
                precision_bonus = 1.0 / max(len(new_tokens), 1)
                base_reward = 2.0 + 2.0 * precision_bonus
            reward = base_reward
            self.correct_count += 1
        else:
            context_hits = sum(1 for t in self.current_question
                              if t.lower() in new_text)
            reward = -0.5 + 0.2 * context_hits

        self.total_questions += 1
        self.round_num += 1

        info["output"] = " ".join(new_tokens)
        info["expected"] = self.correct_answer
        info["answer_found"] = answer_found
        info["question"] = " ".join(self.current_question)

        if self.round_num < self.max_rounds:
            self._new_question()
            self.submitted = False

        return reward

    def _on_done(self, info):
        info["accuracy"] = self.correct_count / max(self.total_questions, 1)
        info["correct_count"] = self.correct_count
        info["total_questions"] = self.total_questions

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
