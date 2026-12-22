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
    CTRL_RECALL_SUFFIX, CTRL_SUPPRESS_CONTEXT,
    ControlEnv, CTRL_SUBMIT, CTRL_SUPPRESS, CTRL_SWEEP, ALL_CONTROL_TOKENS,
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
    to build answer in string_buffer → submit checks for the target anywhere in the output.

    +3.5 exact, up to +3.0 for partial hits, -1.0 otherwise. Requires WM via set_tools().
    """

    activates_prompt = True
    independent_rounds = True
    EMPTY_PENALTY = 0.5
    STEP_COST = 0.02
    MAX_PRECISION_BONUS = 0.5
    EXTRA_CHAR_COST = 0.01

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

        self._prompt = []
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

    @staticmethod
    def _question_prompt(question):
        return list(question["context_tokens"])

    def _new_question(self):
        """Set up a new next-token prediction round."""
        self.string_buffer = []
        self.token_buffer = ""
        self._steps_this_round = 0

        self._ensure_db()
        q = self._db.sample_question()

        if q is not None:
            self._current_question = q
            self._expected_answer = q.get("answer") or (q.get("masked_tokens", [""])[0] if q.get("masked_tokens") else "")
            # Activate context in WM only — string_buffer stays empty.
            # The model must use controls (writeText, readActivation, etc.)
            # to populate the buffer before submitting.
            self._prompt = self._question_prompt(q)
        else:
            # Fallback: simple arithmetic
            a = random.randint(0, 10)
            b = random.randint(0, 10)
            self._expected_answer = str(a + b)
            self._prompt = [str(a), "+", str(b), "="]
            self._current_question = None
        self._buffer_history = []
        self._activate_prompt()

    def _activate_prompt(self, raw=None):
        if self._wm:
            from src.world_model.byte_test import sample_input
            self._wm.clear_context_activation()
            if raw is None:
                sample_input(self._wm, self._prompt)
                raw = " ".join(self._prompt).encode("utf8")
            self._wm.register_prompt_tokens(self._prompt)
            self._wm.activate_context(self._prompt)
            if getattr(self._wm, "round_tests", False):
                self._wm.activate_bytes(raw)

    def _get_correct_idx(self) -> int:
        """No MC options — submit is always the target."""
        for i, opt in enumerate(self.options):
            if opt == CTRL_SUBMIT:
                return i
        return 0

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
            wm._cached_familiarity = None

    def _activate_tool_output(self, tokens):
        if getattr(self, "record_tool", False):
            self.recorded_tokens = list(tokens)
        return super()._activate_tool_output(tokens)

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Override step to thread WM activation around control dispatch."""
        self.step_count += 1
        chosen = self.options[action] if action < len(self.options) else self.options[0]

        # Pre-dispatch: activate current buffer state + chosen control
        self._activate_buffer_state(control_token=chosen)

        # Append chosen control to string_buffer (AN sees history)
        self._record_control(chosen)

        info = {"control": chosen, "step": self.step_count,
                "confidence": self._get_confidence()}

        # Track consecutive same-control usage
        _FREE = {CTRL_SUBMIT}
        if chosen == self._last_control and chosen not in _FREE:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 1
        self._last_control = chosen

        self._steps_this_round += 1
        step_in_round = self._steps_this_round
        self.record_tool = bool(getattr(self, "replay_state", None) is not None and
                                chosen in ("«runPython»","«generate»","«generateConstrained»"))
        if self.record_tool:
            self.recorded_tokens = []
            request = self._tool_input()
        reward = self._dispatch_control(chosen, info)
        if self.record_tool:
            if sum(map(len,request+self.recorded_tokens)) <= 4096:
                info["_tool_trace"] = (request,self.recorded_tokens)
            self.record_tool = False

        # Preserve the normal draft trace except when it would immediately
        # restore the slot words this action just suppressed.
        if chosen not in (CTRL_RECALL_SUFFIX, CTRL_SUPPRESS_CONTEXT) and (
                chosen not in (CTRL_SUPPRESS, CTRL_SWEEP) or not self.option_slots):
            self._activate_buffer_state()

        # Charge work once, including the final action on a forced submit.
        info["step_cost"] = 0.0 if chosen == CTRL_SUBMIT else self.STEP_COST
        reward -= info["step_cost"]

        # Round step limit — force submit
        if (chosen != CTRL_SUBMIT and self.max_steps_per_round > 0
                and step_in_round >= self.max_steps_per_round and not self.submitted):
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

    def get_initial_context(self):
        # Base reset snapshots the empty output buffer. The prompt lives separately.
        return list(self._prompt)

    # Both forced and regular submissions clear media in _score_and_advance.
    scores_media_on_submit = True

    def _scoring_question(self):
        return self._current_question or {}

    def _score_artifact(self, question, info):
        from src.tools import image_gen, audio_gen
        kind = question["generate"]
        tool, output = {"image": (image_gen, self.image_output),
                        "audio": (audio_gen, self.audio_output)}[kind]
        # Only this round's in-memory rendering counts. The diagnostic file
        # may be absent or left over from a different question.
        correct = output is not None and tool.encode(output) == bytes(question["media_target"])
        selected = question["answer"] if output is not None else ""
        info.update(generated_media=kind if output is not None else None,
                    correct=correct, exact_match=correct, contains_target=correct,
                    selected=selected, content_selected=selected or "submit",
                    output_tokens=[selected] if selected else [], expected=question["answer"],
                    output_chars=0, extra_chars=0, length_cost=0.0,
                    precision_bonus=self.MAX_PRECISION_BONUS if correct else 0.0)
        self.token_buffer = ""
        return correct

    def _score_text(self, info):
        literal = getattr(self, "literal_target", False)
        if self._pending_answers:
            _, output = self._select_option(info)
            output_tokens = output.split()
        else:
            output_tokens = [t for t in self.string_buffer if t not in ALL_CONTROL_TOKENS]
            output = " ".join(output_tokens)
            if not literal:
                output = output.strip()
        self.token_buffer = ""
        expected = self._expected_answer if literal else self._expected_answer.strip()
        # Submit can clear the image buffer before scoring. Inspect the source
        # question, shared by normal, forced and frozen evaluation paths.
        classification = self._environment_image() is not None or self._environment_audio() is not None
        def units(text):
            if literal:
                return [text] if text else []
            return text.casefold().split()
        target = units(expected)
        n = len(target)

        def matches(words):
            if classification or getattr(self, "exact_only", False):
                return bool(expected) and words == target
            return bool(target) and any(
                words[i:i + n] == target for i in range(len(words) - n + 1)
            )

        words = units(output)
        correct = matches(words)
        # Only after selection, train the existing scorer on the most precise
        # valid draft. No fabricated label when none of the options matched.
        if "submit_data" in info:
            drafts = [units(t) for t in info["content_options"]]
            valid = [i for i, draft in enumerate(drafts) if matches(draft)]
            if valid:
                info["submit_data"]["correct_idx"] = min(
                    valid, key=lambda i: (len(drafts[i]), sum(map(len, drafts[i]))))
            else:
                del info["submit_data"]
        info["exact_match"] = correct and len(words) == n
        # Count non-whitespace Unicode characters, independent of word boundaries.
        # Reserve the character length of one complete target, including on misses.
        info["output_chars"] = sum(map(len, words))
        info["extra_chars"] = max(0, info["output_chars"] - sum(map(len, target)))
        info["length_cost"] = self.EXTRA_CHAR_COST * info["extra_chars"]
        info["precision_bonus"] = self.MAX_PRECISION_BONUS if info["exact_match"] else 0.0
        info["precision"] = sum(map(len, target)) / max(1, info["output_chars"]) if correct else 0.
        info["contains_target"] = correct
        info["correct"] = correct
        info["content_selected"] = output or "submit"
        info["selected"] = output
        info["expected"] = expected
        info["output_tokens"] = output_tokens

        return correct

    def _do_submit(self, info):
        return self._score_and_advance(info)

    def _score_and_advance(self, info: dict) -> float:
        """Match the target as a complete token or contiguous sequence in the output."""
        self.total_count += 1

        question = self._scoring_question()
        if question.get("generate"):
            correct = self._score_artifact(question, info)
        else:
            correct = self._score_text(info)

        info["precision_alpha"] = getattr(self, "precision_alpha", .5)
        info["outcome"] = "exact" if info["exact_match"] else ("partial" if correct else "miss")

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
        first_correct = False
        if self._current_question is not None and self._db is not None:
            first_correct = self._db.record_attempt(self._current_question["id"], correct)
        info["first_correct"] = first_correct

        if correct:
            self.correct_count += 1
            reward = 3.0 * info.get("precision", 1.) ** info["precision_alpha"] + info["precision_bonus"]
        else:
            reward = -1.0 if info["selected"] else -1.0 - self.EMPTY_PENALTY

        reward -= info["length_cost"]

        # Preserve the outcome of this action before loading the next prompt.
        if self._wm:
            info["transition_end"] = (self._wm.compute_familiarity(),
                                      self._wm.compute_activation_fingerprint())
        self._clear_media()
        # Advance round
        self.round_num += 1
        self._steps_this_round = 0
        if self.round_num < self.max_rounds:
            self._new_question()
            self._load_media()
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
