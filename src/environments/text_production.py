"""
Text Production — Pure next-token prediction via text buffer output.

The agent sees a token sequence with the final token missing and must
produce the correct completion using text buffer controls (writeText,
readActivation, generate, etc.). No multiple choice — output either
matches or it doesn't.

WM activation threading: before and after each control action, the
current buffer state is activated in the WM alongside the control
token used, giving the WM a trace of the agent's reasoning process.

Sources: math expressions (from MathDB), cloze passages (from GenTrain),
all unified into next-token format in TextProdDB.

Actions: Control tokens only. Submit checks buffer against expected token.
"""

import random
import time
import torch
from .control_env import (
    ControlEnv, CTRL_SUBMIT, CTRL_OPTION_STATE, ALL_CONTROL_TOKENS,
)

_TEXTPROD_DB_LAST_SAVED: float = 0
_TEXTPROD_DB_SAVE_INTERVAL = 150


def _maybe_save_db(db):
    global _TEXTPROD_DB_LAST_SAVED
    now = time.time()
    if now - _TEXTPROD_DB_LAST_SAVED > _TEXTPROD_DB_SAVE_INTERVAL:
        db.save()
        _TEXTPROD_DB_LAST_SAVED = now


class TextProductionEnv(ControlEnv):
    """
    Pure next-token prediction — text buffer output, no multiple choice.

    Each round: token sequence prefix in context → agent uses controls
    to build answer in string_buffer → submit checks for exact match.

    +3.0 correct, -1.0 wrong. Requires WM via set_tools().
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 12):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, difficulty)
        self.max_rounds = max_rounds

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._qtype_stats: dict[str, list[int]] = {}

        self._expected_answer: str = ""
        self._current_question: dict | None = None

        # DB lazy-loaded
        self._db = None

    def _ensure_db(self):
        """Lazy-load the TextProd question DB."""
        if self._db is None:
            from ..data_generators.textprod_db import TextProdDB
            self._db = TextProdDB()
            self._db.load()

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._qtype_stats = {}
        self._current_question = None
        self._expected_answer = ""
        self._new_question()

    def _new_question(self):
        """Set up a new next-token prediction round."""
        self.string_buffer = []
        self.token_buffer = ""
        self._steps_this_round = 0

        self._ensure_db()
        q = self._db.sample_question(difficulty=self.difficulty)

        if q is not None:
            self._current_question = q
            self._expected_answer = q["answer"]
            self.context_tokens = list(q["context_tokens"])
        else:
            # Fallback: simple arithmetic
            a = random.randint(0, 10)
            b = random.randint(0, 10)
            self._expected_answer = str(a + b)
            self.context_tokens = [str(a), "+", str(b), "="]
            self._current_question = None

    def _get_correct_idx(self) -> int:
        """No MC options — submit is always the target."""
        for i, opt in enumerate(self.options):
            if opt == CTRL_SUBMIT:
                return i
        return 0

    def _is_control_available(self, token: str) -> bool:
        """Disable optionState — this env has no MC options."""
        if token == CTRL_OPTION_STATE:
            return False
        return True

    def _activate_buffer_state(self, control_token: str = None):
        """Activate current string_buffer + control token in WM.

        Called before and after each control dispatch to give the WM
        a trace of the agent's reasoning process.
        """
        if not self._wm:
            return

        wm = self._wm
        # Activate buffer tokens (skip control tokens in buffer)
        tokens_to_activate = [t for t in self.string_buffer
                              if t and t not in ALL_CONTROL_TOKENS]
        for t in tokens_to_activate:
            nid = wm.vocab.get(t)
            if nid is not None:
                old = wm._ctx_activation.get(nid, 0.0)
                wm._ctx_activation[nid] = min(old + 0.3, 1.0)

        # Activate control token if provided
        if control_token:
            ctrl_nid = wm.vocab.get(control_token)
            if ctrl_nid is not None:
                wm._ctx_activation[ctrl_nid] = 1.0

        if tokens_to_activate or control_token:
            wm._ctx_emb_dirty = True
            wm._cached_activation_summary = None

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Override step to thread WM activation around control dispatch."""
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]

        # Pre-dispatch: activate current buffer state + chosen control
        self._activate_buffer_state(control_token=chosen)

        # Append chosen control to string_buffer (AN sees history)
        self.string_buffer.append(chosen)

        info = {"control": chosen, "step": self.step_count,
                "confidence": self._get_confidence()}

        # Track consecutive same-control usage
        _FREE = {CTRL_SUBMIT}
        if chosen == self._last_control and chosen not in _FREE:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 1
        self._last_control = chosen

        # Dispatch the control
        reward = self._dispatch_and_get_reward(chosen, info)

        # Post-dispatch: activate updated buffer state
        self._activate_buffer_state()

        # Per-step cost (non-submit)
        if chosen != CTRL_SUBMIT:
            reward -= 0.01

        # Escalating step cost within round
        self._steps_this_round += 1
        reward -= 0.08 * self._steps_this_round

        # Round step limit — force submit
        if self._steps_this_round >= self.max_steps_per_round and not self.submitted:
            force_info = {}
            force_reward = self._score_and_advance(force_info)
            info.update(force_info)
            info["forced_submit"] = True
            reward += force_reward

        done = self.submitted or self.step_count >= self.max_steps
        if done:
            self._on_done(info)

        self._refresh_options()
        return torch.zeros(self.OBS_SIZE), reward, done, info

    def _dispatch_and_get_reward(self, chosen: str, info: dict) -> float:
        """Route control token to handler."""
        from .control_env import (
            CTRL_RETRIEVE, CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP,
            CTRL_QUERY_DIRECT, CTRL_QUERY_COMPARE, CTRL_QUERY_SEQUENCE,
            CTRL_DECOMPOSE, CTRL_REPHRASE, CTRL_SUPPRESS, CTRL_BOOST,
            CTRL_DAMPEN, CTRL_PRUNE, CTRL_GATE, CTRL_ISOLATE,
            CTRL_WRITE_TEXT, CTRL_APPEND_TEXT, CTRL_CLEAR_TEXT,
            CTRL_READ_ACTIVATION, CTRL_QUERY_EDGE,
            CTRL_AMPLIFY, CTRL_CONTRAST, CTRL_SWEEP, CTRL_REFINE, CTRL_PROBE,
            CTRL_CONVERGE, CTRL_WRITE_TOP, CTRL_READ_FILTERED,
        )

        if chosen == CTRL_RETRIEVE:
            self._has_retrieved = True
            return self._do_retrieve(info)
        elif chosen == CTRL_GENERATE:
            return self._do_generate(info)
        elif chosen == CTRL_SUBMIT:
            return self._score_and_advance(info)
        elif chosen == CTRL_ABSORB:
            return self._do_absorb(info)
        elif chosen == CTRL_SKIP:
            return self._do_skip(info)
        elif chosen == CTRL_QUERY_DIRECT:
            return self._do_query_direct(info)
        elif chosen == CTRL_QUERY_COMPARE:
            return self._do_query_compare(info)
        elif chosen == CTRL_QUERY_SEQUENCE:
            return self._do_query_sequence(info)
        elif chosen == CTRL_DECOMPOSE:
            return self._do_decompose(info)
        elif chosen == CTRL_REPHRASE:
            return self._do_rephrase(info)
        elif chosen == CTRL_SUPPRESS:
            return self._do_suppress(info)
        elif chosen == CTRL_BOOST:
            return self._do_boost(info)
        elif chosen == CTRL_DAMPEN:
            return self._do_dampen(info)
        elif chosen == CTRL_PRUNE:
            return self._do_prune(info)
        elif chosen == CTRL_GATE:
            return self._do_gate(info)
        elif chosen == CTRL_ISOLATE:
            return self._do_isolate(info)
        elif chosen == CTRL_WRITE_TEXT:
            return self._do_write_text(info)
        elif chosen == CTRL_APPEND_TEXT:
            return self._do_append_text(info)
        elif chosen == CTRL_CLEAR_TEXT:
            return self._do_clear_text(info)
        elif chosen == CTRL_READ_ACTIVATION:
            return self._do_read_activation(info)
        elif chosen == CTRL_QUERY_EDGE:
            return self._do_query_edge(info)
        elif chosen == CTRL_AMPLIFY:
            return self._do_amplify(info)
        elif chosen == CTRL_CONTRAST:
            return self._do_contrast(info)
        elif chosen == CTRL_SWEEP:
            return self._do_sweep(info)
        elif chosen == CTRL_REFINE:
            return self._do_refine(info)
        elif chosen == CTRL_PROBE:
            return self._do_probe(info)
        elif chosen == CTRL_CONVERGE:
            return self._do_converge(info)
        elif chosen == CTRL_WRITE_TOP:
            return self._do_write_top(info)
        elif chosen == CTRL_READ_FILTERED:
            return self._do_read_filtered(info)
        else:
            return self._on_control(chosen, info)

    def _score_and_advance(self, info: dict) -> float:
        """Check string_buffer against expected answer. Exact match required."""
        self.total_count += 1

        # Build output from string_buffer (non-control tokens only)
        output_tokens = [t for t in self.string_buffer if t not in ALL_CONTROL_TOKENS]
        output = " ".join(output_tokens).strip()
        expected = self._expected_answer.strip()

        # Exact match (case-insensitive)
        correct = output.lower() == expected.lower()

        # Also accept if the expected token appears anywhere in output
        if not correct and expected.lower() in [t.lower() for t in output_tokens]:
            correct = True

        info["correct"] = correct
        info["content_selected"] = output or "submit"
        info["selected"] = output
        info["expected"] = expected
        info["output_tokens"] = output_tokens

        # Track question type
        qt = "fallback"
        if self._current_question is not None:
            qt = self._current_question.get("q_type", "unknown")
        info["q_type"] = qt
        self._qtype_stats[qt] = self._qtype_stats.get(qt, [0, 0])
        self._qtype_stats[qt][0] += 1
        if correct:
            self._qtype_stats[qt][1] += 1

        # Record attempt in DB
        if self._current_question is not None and self._db is not None:
            self._db.record_attempt(self._current_question["id"], correct)

        if correct:
            self.correct_count += 1
            reward = 3.0
        else:
            reward = -1.0

        # Advance round
        self.round_num += 1
        self._steps_this_round = 0
        if self.round_num < self.max_rounds:
            self._new_question()
            info["new_question"] = True
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count
        info["qtype_stats"] = dict(self._qtype_stats)
        if self._db is not None:
            _maybe_save_db(self._db)
