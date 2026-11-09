"""
GeneralTrain — Cloze-style training on diverse real-world text.

Automated training environment that draws pre-generated cloze questions
from a persistent question database (gentrain_db.json). Questions are
pre-built from Wikipedia, corpus, and book passages with per-question
stats tracking (attempts, correctness, difficulty adjustment, retirement).

Difficulty tiers:
  D1: Long context (20+ tokens), 1 word masked, 5 MC options
  D2: Medium context (15 tokens), 1 word masked, 5 MC options
  D3: Medium context, 2-word phrase masked, 5 MC options
  D4: Short context (10 tokens), 2-3 word phrase masked, 5 MC options
  D5: Short context, phrase masked, niche/technical topics
  D6: Generate mode — AN uses TextGen to produce masked word(s)
  D7: Less context + generate, longer masked spans
  D8: Minimal context + generate, hardest passages

D1-D5 use optionState (MC selection via scoring MLP).
D6-D8 use retrieve → generate → submit (TextGen fills the blank).

DB: data/gentrain_db.json (built by fetch_general_train.py, rotated periodically)
"""

import random
import time
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_SKIP,
)

from ..data_generators.gentrain_db import GenTrainDB

# Class-level DB singleton — shared across all instances, loaded once
_DB: GenTrainDB | None = None
_DB_LOADED_AT: float = 0
_DB_SAVE_INTERVAL = 600  # Save stats every 10 min
_DB_LAST_SAVED: float = 0


def _get_db() -> GenTrainDB:
    """Get or load the shared question DB."""
    global _DB, _DB_LOADED_AT
    if _DB is None:
        _DB = GenTrainDB()
        _DB.load()
        _DB_LOADED_AT = time.time()
        s = _DB.summary()
        if s["active"] == 0:
            # No questions — try to build from old cache or WM
            pass
    return _DB


def _maybe_save_db():
    """Periodically save DB stats to disk."""
    global _DB_LAST_SAVED
    if _DB is None:
        return
    now = time.time()
    if now - _DB_LAST_SAVED > _DB_SAVE_INTERVAL:
        _DB.save()
        _DB_LAST_SAVED = now


class GeneralTrainEnv(ControlEnv):
    """
    Cloze-style training from persistent question database.

    Each round: draw a pre-generated question → pick/generate the answer.
    Per-question stats tracked for difficulty adjustment and rotation.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(8, difficulty))
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # Mode: MC for D1-D5, generate for D6-D8
        self.generate_mode = self.difficulty >= 6

        self._db: GenTrainDB | None = None

        # Current question state
        self._current_q: dict | None = None
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._masked_tokens: list[str] = []

        # Fallback passages (if DB is empty, generate from WM)
        self._fallback_passages: list[dict] = []
        self._distractor_pool: list[str] = []

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.steps_this_round = 0

    def _ensure_db(self):
        """Load the shared DB if not already loaded."""
        if self._db is None:
            self._db = _get_db()
            # If DB has no questions, generate fallback from WM
            if not self._db.active_questions():
                self._build_wm_fallback()

    def _build_wm_fallback(self):
        """Generate questions from WM content when DB is empty."""
        if not self._wm or not self._wm.vocab:
            return

        tokens = [t for t in self._wm.vocab if len(t) >= 2
                  and not t.startswith("<")]
        random.shuffle(tokens)

        passages = []
        for seed in tokens[:50]:
            seed_id = self._wm.vocab.get(seed)
            if seed_id is None:
                continue
            nbs = self._wm._neighbors.get(seed_id, set())
            passage_tokens = [seed]
            for nb_id in list(nbs)[:20]:
                nb_tok = self._wm.reverse_vocab.get(nb_id)
                if nb_tok and len(nb_tok) >= 2:
                    passage_tokens.append(nb_tok)
                if len(passage_tokens) >= 25:
                    break
            if len(passage_tokens) >= 10:
                passages.append({
                    "source": "wm_fallback",
                    "topic": seed,
                    "tokens": passage_tokens,
                    "text": " ".join(passage_tokens),
                    "fetched_at": int(time.time()),
                })

        if passages:
            added = self._db.add_passages(passages)
            if added > 0:
                self._db.save()

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.steps_this_round = 0
        self._ensure_db()
        self._new_question()

    def _new_question(self, _depth: int = 0):
        """Draw a pre-generated question from the DB."""
        self.steps_this_round = 0
        self._ensure_db()

        # Sample from DB with difficulty matching
        q = self._db.sample_question(difficulty=self.difficulty)

        if q is not None:
            self._current_q = q
            self._masked_tokens = list(q["masked_tokens"])
            self.context_tokens = list(q["context_tokens"])
            self.working_buffer = list(self.context_tokens)

            if not self.generate_mode:
                self._build_mc_options()
            else:
                self._answer_options = []
                self._answer_correct_idx = 0
        elif _depth < 3:
            # DB might be empty — try again after WM fallback
            self._build_wm_fallback()
            return self._new_question(_depth + 1)
        else:
            # Last resort
            self._current_q = None
            self._masked_tokens = ["unknown"]
            self.context_tokens = ["[BLANK]"]
            self.working_buffer = ["[BLANK]"]
            self._build_mc_options()

    def _build_mc_options(self):
        """Build MC options with correct answer + distractors from DB pool."""
        answer = " ".join(self._masked_tokens)
        num_options = 5

        distractors = self._db.get_distractors(
            self._current_q, num_options - 1) if self._current_q else []
        while len(distractors) < num_options - 1:
            distractors.append(f"word_{len(distractors)}")

        self._answer_correct_idx = random.randint(0, num_options - 1)
        self._answer_options = []
        d_idx = 0
        for i in range(num_options):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

    def _is_control_available(self, token: str) -> bool:
        if not self.generate_mode:
            if token == CTRL_GENERATE:
                return False
        if token == CTRL_SKIP:
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx] if self._answer_options else ""
        info["masked"] = " ".join(self._masked_tokens)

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

    def _on_submit(self, info):
        """For generate mode: check TextGen output against masked tokens."""
        if not self.generate_mode:
            return super()._on_submit(info)

        self.total_count += 1
        generated = self.output_buffer[:len(self._masked_tokens)]
        expected = self._masked_tokens

        correct = (generated == expected)
        matches = sum(1 for g, e in zip(generated, expected) if g == e)

        info["correct"] = correct
        info["generated"] = generated
        info["expected"] = expected
        info["partial_matches"] = matches

        # Record in DB
        if self._current_q is not None:
            self._db.record_attempt(self._current_q["id"], correct)

        if correct:
            self.correct_count += 1
            reward = 3.0
        elif matches > 0:
            reward = 0.5 * matches
        else:
            reward = -0.5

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
        info["generate_mode"] = self.generate_mode

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1

        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
