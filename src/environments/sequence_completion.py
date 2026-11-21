"""
Sequence Completion — Predict the next item via control tokens.

The agent sees a partial ordered sequence in context and uses control
tokens to predict what comes next:
  1. Sequence presented as context (3+ items)
  2. `retrieve` (optional) — pull WM neighbors for sequential signal
  3. `optionState` — switch to content selection, see 5 options
  4. Pick correct next item — scored, advance to next sequence

Tests ordinal pattern recognition: days, months, number sequences.
The WM must chain multiple "followed_by" relations.

Multiple rounds per episode.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

from ..data_generators.facts_generator import DAYS, MONTHS


def _number_sequences(max_val: int = 20, steps: list[int] | None = None,
                      ) -> list[tuple[list[str], str, list[str]]]:
    """Generate arithmetic sequence completion problems."""
    if steps is None:
        steps = [1, 2, 3, 5]
    questions = []
    for start in range(0, max_val - 3):
        for step in steps:
            seq = [start + i * step for i in range(4)]
            if seq[-1] > max_val * 2:
                continue
            context = [str(x) for x in seq[:-1]]
            correct = str(seq[-1])
            distractors = []
            for offset in [-2, -1, 1, 2, 3, -3]:
                d = seq[-1] + offset
                if d >= 0 and str(d) != correct:
                    distractors.append(str(d))
            if len(distractors) >= 4:
                questions.append((context, correct, distractors))
    return questions


def _alphabet_sequences() -> list[tuple[list[str], str, list[str]]]:
    """Generate alphabet sequence completion problems (a,b,c -> d)."""
    alphabet = [chr(c) for c in range(ord('a'), ord('z') + 1)]
    questions = []
    for start in range(len(alphabet) - 3):
        context = alphabet[start:start + 3]
        correct = alphabet[start + 3]
        # Distractors: nearby letters not in context or answer
        distractors = [l for l in alphabet
                       if l != correct and l not in context]
        if len(distractors) >= 4:
            questions.append((context, correct, distractors))
    return questions


def _cyclical_sequences(items: list[str]) -> list[tuple[list[str], str, list[str]]]:
    """Generate cyclical sequence problems (days, months)."""
    questions = []
    for i in range(len(items)):
        context = [items[(i + j) % len(items)] for j in range(3)]
        correct = items[(i + 3) % len(items)]
        distractors = [d for d in items if d != correct]
        questions.append((context, correct, distractors))
    return questions


# Cross-domain distractor pools — tokens from each sequence type
_CROSS_DOMAIN_POOLS = {
    "number": [str(i) for i in range(0, 26)],
    "alpha": [chr(c) for c in range(ord('a'), ord('z') + 1)],
    "day": DAYS,
    "month": MONTHS,
}


def _detect_domain(context: list[str]) -> str:
    """Detect which sequence domain a context belongs to."""
    first = context[0]
    if first in DAYS:
        return "day"
    if first in MONTHS:
        return "month"
    if len(first) == 1 and first.isalpha():
        return "alpha"
    return "number"


def _add_cross_domain_distractors(
    questions: list[tuple[list[str], str, list[str]]],
    n_cross: int = 2,
) -> list[tuple[list[str], str, list[str]]]:
    """Replace some same-domain distractors with cross-domain ones."""
    result = []
    all_domains = list(_CROSS_DOMAIN_POOLS.keys())
    for context, correct, distractors in questions:
        domain = _detect_domain(context)
        # Pick tokens from OTHER domains
        cross = []
        other_domains = [d for d in all_domains if d != domain]
        for od in other_domains:
            pool = _CROSS_DOMAIN_POOLS[od]
            candidates = [t for t in pool if t != correct and t not in context]
            if candidates:
                cross.append(random.choice(candidates))
        random.shuffle(cross)
        cross = cross[:n_cross]
        # Keep enough same-domain distractors to fill 4 total
        n_same = max(4 - len(cross), 0)
        combined = list(distractors[:n_same]) + cross
        random.shuffle(combined)
        result.append((context, correct, combined[:max(len(combined), 4)]))
    return result


class SequenceCompletionEnv(ControlEnv):
    """
    Sequence completion via control tokens with optionState.

    Each round: sequence in context → retrieve (optional) → optionState →
    pick next item → scored → next sequence.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self.questions: list[tuple[list[str], str, list[str]]] = []
        self._build_questions(difficulty)

        self.current_question: list[str] = []
        self.correct_answer: str = ""
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def _build_questions(self, difficulty: int) -> None:
        # D1: fundamental sequences — counting by 1, alphabet, days, months
        # Same-domain distractors only
        self.questions.extend(_number_sequences(max_val=20, steps=[1]))
        self.questions.extend(_alphabet_sequences())
        self.questions.extend(_cyclical_sequences(DAYS))
        self.questions.extend(_cyclical_sequences(MONTHS))

        # D2: + arithmetic steps 2, 3, 5 (max 20)
        if difficulty >= 2:
            self.questions.extend(_number_sequences(max_val=20, steps=[2, 3, 5]))

        # D3: cross-domain distractors on all existing questions + larger arithmetic
        if difficulty >= 3:
            self.questions.extend(_number_sequences(max_val=40))
            self.questions = _add_cross_domain_distractors(self.questions, n_cross=2)

        # D4: + geometric and skip-count sequences (with cross-domain distractors)
        if difficulty >= 4:
            geo_qs = []
            for start in [2, 3, 5]:
                for ratio in [2, 3]:
                    seq = [start * (ratio ** i) for i in range(5)]
                    context = [str(x) for x in seq[:-1]]
                    correct = str(seq[-1])
                    distractors = [str(seq[-1] + d) for d in [-3, -1, 1, 2, 5, -5]
                                   if seq[-1] + d != seq[-1]]
                    geo_qs.append((context, correct, distractors))
            self.questions.extend(_add_cross_domain_distractors(geo_qs, n_cross=2))

        # D5: + fibonacci-like and decreasing sequences (with cross-domain distractors)
        if difficulty >= 5:
            adv_qs = []
            for a, b in [(1, 1), (2, 1), (1, 3)]:
                seq = [a, b]
                for _ in range(4):
                    seq.append(seq[-1] + seq[-2])
                context = [str(x) for x in seq[:5]]
                correct = str(seq[5])
                distractors = [str(seq[5] + d) for d in [-2, -1, 1, 2, 3, -3]
                               if seq[5] + d != seq[5]]
                adv_qs.append((context, correct, distractors))
            for start in range(50, 10, -5):
                seq = list(range(start, start - 20, -5))[:5]
                context = [str(x) for x in seq[:-1]]
                correct = str(seq[-1])
                distractors = [str(seq[-1] + d) for d in [-3, -1, 1, 2, 5, -5]
                               if seq[-1] + d != seq[-1]]
                adv_qs.append((context, correct, distractors))
            self.questions.extend(_add_cross_domain_distractors(adv_qs, n_cross=2))

        # D6-D8: natural language phrasing
        if difficulty >= 6:
            self._nl_mode = True
        # D9-D10: hardest NL MC (all types, most distractors)
        if difficulty >= 9:
            self.questions.extend(_number_sequences(max_val=80))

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

        if getattr(self, '_nl_mode', False):
            seq_str = ", ".join(self.current_question)
            self.context_tokens = ["what", "comes", "next", "in", "the",
                                   "sequence", seq_str, "?"]
        else:
            self.context_tokens = ["sequence:"] + self.current_question + ["next:"]
        self.working_buffer = list(self.current_question)
        self.output_buffer = []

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

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
