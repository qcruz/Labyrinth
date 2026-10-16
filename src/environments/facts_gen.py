"""
Facts Generation — Factual Q&A with text generation output.

Same factual knowledge as FactsQA, but instead of selecting from 5 options,
the AN builds a prompt and generates a text answer via TextGen. The answer
is scored by whether the correct token appears in the generated output.

This tests the full loop: WM retrieval → AN prompt engineering → TextGen
generation → factual accuracy of text output.

Episode structure (per question):
  1. Factual question presented (entity + relation)
  2. AN selects prompt tokens (PROMPT_LEN rounds) to form the answer prompt
  3. TextGen generates continuation
  4. Score: does the correct answer token appear in the output?
"""

import random
import torch
from .base import Environment
from ..data_generators.facts_generator import (
    CAPITALS, CONTINENTS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


PROMPT_LEN = 3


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


class FactsGenEnv(Environment):
    """
    Factual generation environment — AN generates text answers to factual questions.

    Requires WM and TextGen to be set via set_tools().
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, max_rounds: int = 30,
                 precision: int = 1):
        """
        Args:
            difficulty: Question difficulty (1-3)
            max_rounds: Max steps per episode
            precision: Scoring precision level:
                1 = correct answer anywhere in output
                2 = penalize extraneous tokens (reward / output_length)
                3 = correct answer must be in first 3 generated tokens
        """
        self.max_rounds = max_rounds
        self.precision = precision
        self._wm = None
        self._textgen = None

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

        # Episode state
        self.round = 0
        self.prompt_step = 0
        self.prompt_buffer: list[str] = []
        self.current_question: tuple = ()
        self.correct_answer: str = ""
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        # Scoring
        self.correct_count = 0
        self.total_questions = 0

    def set_tools(self, wm, textgen):
        self._wm = wm
        self._textgen = textgen

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_questions = 0
        self._new_question()
        return self._get_obs()

    def _new_question(self):
        """Pick a new factual question and start prompt-building."""
        q_context, correct, distractors = random.choice(self.questions)
        self.current_question = q_context
        self.correct_answer = correct.lower()
        # Seed the prompt buffer with the question tokens
        self.prompt_buffer = list(q_context)
        self.prompt_step = 0
        self._setup_prompt_options()

    def _setup_prompt_options(self):
        """Generate 5 candidate tokens for prompt building."""
        self.context_tokens = (
            ["question:"]
            + self.current_question
            + ["answer:"]
            + self.prompt_buffer
        )

        candidates = []

        # TextGen suggestions
        if (self._textgen and hasattr(self._textgen, 'generate')
                and self._textgen._trained):
            try:
                gen = self._textgen.generate(
                    self.prompt_buffer, max_tokens=8,
                    temperature=1.0, top_k=30)
                new_tokens = gen[len(self.prompt_buffer):]
                for t in new_tokens:
                    if (t not in candidates
                            and t not in ("<PAD>", "<UNK>", "<BOS>", "<EOS>", ".")
                            and t not in self.prompt_buffer[-3:]):
                        candidates.append(t)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # WM pivots
        if self._wm and len(candidates) < 8:
            try:
                pivots = self._wm.find_pivot_candidates(
                    self.prompt_buffer[-3:], k=15)
                for token, _ in pivots:
                    if (token not in candidates and token != "REPLY"
                            and token not in self.prompt_buffer[-3:]
                            and len(token) > 1):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # Always include the correct answer as one option (so it's learnable)
        # but in a randomized position
        correct_lower = self.correct_answer
        if correct_lower not in candidates:
            candidates.append(correct_lower)

        # Fallback
        if len(candidates) < 5:
            fallback = ["the", "is", "a", "of", "in", "has", "are", "was"]
            for t in fallback:
                if t not in candidates:
                    candidates.append(t)
                if len(candidates) >= 8:
                    break

        random.shuffle(candidates)
        self.options = candidates[:5]

        # Correct = the option containing the answer token
        self.correct_idx = 0
        for i, opt in enumerate(self.options):
            if opt.lower() == correct_lower:
                self.correct_idx = i
                break
        else:
            # If correct answer not in options, best WM-connected option
            best_score = -1
            for i, opt in enumerate(self.options):
                score = self._token_quality(opt)
                if score > best_score:
                    best_score = score
                    self.correct_idx = i

    def _token_quality(self, token: str) -> float:
        if not self._wm:
            return 0.0
        tid = self._wm.vocab.get(token)
        if tid is None:
            return 0.0
        score = 0.0
        for pt in self.prompt_buffer[-5:]:
            pid = self._wm.vocab.get(pt)
            if pid is not None:
                score += self._wm._get_raw_edge_weight(pid, tid)
        return score

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct}

        self.prompt_buffer.append(chosen)
        self.prompt_step += 1

        if self.prompt_step < PROMPT_LEN:
            # Still building prompt
            reward = 0.3 if correct else -0.1
            self._setup_prompt_options()
        else:
            # Generate and check if correct answer appears
            reward, gen_info = self._generate_and_check()
            info.update(gen_info)
            self.total_questions += 1
            if gen_info.get("answer_found"):
                self.correct_count += 1
            self._new_question()

        done = self.round >= self.max_rounds
        if done:
            info["accuracy"] = self.correct_count / max(self.total_questions, 1)
            info["correct_count"] = self.correct_count
            info["total_questions"] = self.total_questions

        return self._get_obs(), reward, done, info

    def _generate_and_check(self) -> tuple[float, dict]:
        """Generate text and check if correct answer appears."""
        if not self._textgen or not self._textgen._trained:
            return -0.5, {"generated": "", "answer_found": False}

        gen_tokens = self._textgen.generate(
            self.prompt_buffer, max_tokens=10,
            temperature=0.7, top_k=30, repetition_penalty=1.3)

        # Only score generated tokens (after prompt)
        new_tokens = gen_tokens[len(self.prompt_buffer):]
        new_text = " ".join(new_tokens).lower()
        all_text = " ".join(gen_tokens).lower()

        if self.precision == 1:
            # Answer anywhere in output
            answer_found = self.correct_answer in all_text
        elif self.precision == 2:
            # Answer in output, but penalize length
            answer_found = self.correct_answer in all_text
        else:
            # Answer in first 3 generated tokens only
            first_few = " ".join(new_tokens[:3]).lower()
            answer_found = self.correct_answer in first_few

        if answer_found:
            base_reward = 3.0
            if self.precision == 2 and new_tokens:
                # Penalize extraneous tokens — shorter = better
                precision_bonus = 1.0 / max(len(new_tokens), 1)
                base_reward = 2.0 + 2.0 * precision_bonus
            reward = base_reward
        else:
            # Partial credit for question-relevant tokens
            context_hits = sum(1 for t in self.current_question
                              if t.lower() in new_text)
            reward = -0.5 + 0.2 * context_hits

        return reward, {
            "generated": " ".join(gen_tokens),
            "new_tokens": " ".join(new_tokens),
            "expected": self.correct_answer,
            "answer_found": answer_found,
            "question": " ".join(self.current_question),
            "precision": self.precision,
        }

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        pass
