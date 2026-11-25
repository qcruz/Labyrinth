"""
WikiCompletion — Fill-in-the-blank passage completion via control tokens.

Pre-generated cloze questions from corpus text, stored in a persistent
question database (wikicomp_db.json). Questions are auto-ranked by
empirical difficulty based on actual training performance.

Difficulty tiers are assigned by percentile reranking — the model's
actual success rate determines which questions are easy vs hard.
Structural variety (context length, distractor count) provides the
initial spread; empirical performance refines it.

Actions: Control tokens only. Content selection via optionState.
"""

import random
import time
import torch
from .control_env import ControlEnv

from ..data_generators.wikicomp_db import WikiCompDB


# Class-level DB singleton — shared across all instances
_DB: WikiCompDB | None = None
_DB_SAVE_INTERVAL = 150  # Save stats roughly every 5 epochs
_DB_LAST_SAVED: float = 0


def _get_db() -> WikiCompDB:
    global _DB
    if _DB is None:
        _DB = WikiCompDB()
        _DB.load()
    return _DB


def _maybe_save_db():
    global _DB_LAST_SAVED
    if _DB is None:
        return
    now = time.time()
    if now - _DB_LAST_SAVED > _DB_SAVE_INTERVAL:
        _DB.save()
        _DB_LAST_SAVED = now


class WikiCompletionEnv(ControlEnv):
    """
    Fill-in-the-blank passage completion from pre-generated question bank.

    Each round: draw question → optionState → pick answer → score.
    Per-question stats tracked for auto-difficulty adjustment.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(10, difficulty))
        self.max_rounds = max_rounds

        self._db: WikiCompDB | None = None
        self._current_q: dict | None = None
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _ensure_db(self):
        if self._db is None:
            self._db = _get_db()

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._ensure_db()
        self._new_question()

    def _new_question(self):
        self._ensure_db()
        q = self._db.sample_question(difficulty=self.difficulty)

        if q is None:
            # DB empty — fallback
            self.context_tokens = ["no", "questions", "available", "?"]
            self._answer_options = ["error", "none"]
            self._answer_correct_idx = 0
            self._current_q = None
            return

        self._current_q = q
        self.context_tokens = list(q["context_tokens"])
        self.working_buffer = list(self.context_tokens)

        # Build MC options from question data
        correct = q["correct"]
        distractors = list(q["distractors"])
        n_opts = q.get("n_options", 1 + len(distractors))

        # Ensure we have enough distractors
        while len(distractors) < n_opts - 1:
            distractors.append(f"unknown_{len(distractors)}")

        distractors = distractors[:n_opts - 1]

        self._answer_correct_idx = random.randint(0, n_opts - 1)
        self._answer_options = []
        d_idx = 0
        for i in range(n_opts):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]

        # Record in DB
        if self._current_q is not None:
            self._db.record_attempt(self._current_q["id"], correct)

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True
            _maybe_save_db()

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        return obs, reward, done, info
