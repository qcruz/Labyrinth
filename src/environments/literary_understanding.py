"""
Literary Understanding — Inference questions from book chapters.

Deeper comprehension than ReadingComprehension. Tests whether the AN can
use WM associations to answer questions requiring inference:
  1. Sequence prediction: What word follows this passage context?
  2. Passage attribution: Which book does this passage come from?
  3. Temporal ordering: Which passage excerpt came earlier in the chapter?

Uses ControlEnv with optionState. All questions generated programmatically
from the actual book text.

Books loaded from data/book_library/ (Gutenberg fiction, chapter-segmented JSON).
"""

import json
import os
import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)
from .reading_comprehension import load_book_library, STOP_WORDS, PUNCT


class LiteraryUnderstandingEnv(ControlEnv):
    """
    Inference-level MC questions from book chapters.

    Requires the AN to use WM associations for deeper comprehension —
    not just recall of individual tokens, but understanding of context,
    sequence, and attribution.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self._books: list[dict] = []

        # Current state
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._question_type: str = ""

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)
        self._books = load_book_library()

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._new_question()

    def _new_question(self):
        """Generate a new inference question."""
        if not self._books or len(self._books) < 2:
            self.context_tokens = ["no", "books", "available"]
            self._answer_options = ["unknown"] * 5
            self._answer_correct_idx = 0
            return

        if self.difficulty <= 1:
            self._question_type = random.choice(["attribution", "sequence_pred"])
        elif self.difficulty <= 2:
            self._question_type = random.choice(
                ["attribution", "sequence_pred", "temporal_order"])
        else:
            self._question_type = random.choice(
                ["attribution", "sequence_pred", "temporal_order"])

        if self._question_type == "attribution":
            self._build_attribution()
        elif self._question_type == "sequence_pred":
            self._build_sequence_pred()
        elif self._question_type == "temporal_order":
            self._build_temporal_order()

        self.steps_this_round = 0

    def _build_attribution(self):
        """Which book does this passage come from?"""
        correct_book = random.choice(self._books)
        chapters = correct_book.get("chapters", [])
        if not chapters:
            return self._build_sequence_pred()

        chapter = random.choice(chapters)
        tokens = chapter["tokens"]
        if len(tokens) < 15:
            return self._build_sequence_pred()

        # Pick a distinctive passage (skip first 10 tokens which may be generic)
        start = random.randint(min(10, len(tokens) - 15), max(10, len(tokens) - 15))
        passage = tokens[start:start + 12]

        # Correct answer: book title (first significant word)
        title_words = correct_book["title"].lower().split()
        correct = title_words[0] if title_words else "unknown"
        # Use a more distinctive word if first word is common
        for w in title_words:
            if w not in STOP_WORDS and len(w) > 3:
                correct = w
                break

        # Distractors: title words from other books
        other_books = [b for b in self._books if b["id"] != correct_book["id"]]
        distractors = []
        random.shuffle(other_books)
        for b in other_books:
            t_words = b["title"].lower().split()
            for w in t_words:
                if w not in STOP_WORDS and len(w) > 3 and w != correct and w not in distractors:
                    distractors.append(w)
                    break
            if len(distractors) >= 4:
                break

        while len(distractors) < 4:
            distractors.append(f"book{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        self.context_tokens = ["which", "book", ":"] + passage + ["?"]
        self.working_buffer = list(passage)

    def _build_sequence_pred(self):
        """What content word comes after this context?"""
        book = random.choice(self._books)
        chapters = book.get("chapters", [])
        if not chapters:
            return self._build_attribution()

        chapter = random.choice(chapters)
        tokens = chapter["tokens"]
        if len(tokens) < 20:
            return self._build_attribution()

        # Find a position where the next word is a content word
        attempts = 0
        while attempts < 20:
            pos = random.randint(8, len(tokens) - 2)
            target = tokens[pos]
            if target not in STOP_WORDS and target not in PUNCT and len(target) > 2:
                break
            attempts += 1

        if attempts >= 20:
            return self._build_attribution()

        context_window = tokens[pos - 6:pos]
        correct = target

        # Distractors: content words from the same book but different chapters
        all_content = set()
        for ch in chapters:
            for t in ch["tokens"][:200]:
                if t not in STOP_WORDS and t not in PUNCT and len(t) > 2:
                    all_content.add(t)

        distractors = [w for w in all_content if w != correct]
        random.shuffle(distractors)
        distractors = distractors[:4]
        while len(distractors) < 4:
            distractors.append(f"word{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        title_word = book["title"].lower().split()[0]
        self.context_tokens = [title_word, "next:"] + context_window + ["?"]
        self.working_buffer = list(context_window)

    def _build_temporal_order(self):
        """Which excerpt came earlier in the chapter?"""
        book = random.choice(self._books)
        chapters = book.get("chapters", [])
        if not chapters:
            return self._build_attribution()

        chapter = random.choice(chapters)
        tokens = chapter["tokens"]
        if len(tokens) < 60:
            return self._build_sequence_pred()

        # Pick two non-overlapping passages from different parts
        quarter = len(tokens) // 4
        early_start = random.randint(0, quarter)
        late_start = random.randint(quarter * 3, len(tokens) - 8)

        early_passage = tokens[early_start:early_start + 5]
        late_passage = tokens[late_start:late_start + 5]

        # Correct answer is the early passage's distinctive word
        early_content = [t for t in early_passage
                         if t not in STOP_WORDS and t not in PUNCT and len(t) > 2]
        late_content = [t for t in late_passage
                        if t not in STOP_WORDS and t not in PUNCT and len(t) > 2]

        if not early_content or not late_content:
            return self._build_sequence_pred()

        correct = random.choice(early_content)

        # Distractors include late passage word + words from other passages
        distractors = [random.choice(late_content)]
        all_content = set()
        for ch in chapters:
            for t in ch["tokens"][:200]:
                if t not in STOP_WORDS and t not in PUNCT and len(t) > 2:
                    all_content.add(t)
        extras = [w for w in all_content if w != correct and w not in distractors]
        random.shuffle(extras)
        distractors.extend(extras[:3])
        while len(distractors) < 4:
            distractors.append(f"word{len(distractors)}")

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                self._answer_options.append(distractors[d_idx])
                d_idx += 1

        title_word = book["title"].lower().split()[0]
        self.context_tokens = ([title_word, "earlier", ":"]
                               + early_passage + ["/"] + late_passage + ["?"])
        self.working_buffer = list(early_passage + late_passage)

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= 3 and opt == CTRL_RETRIEVE:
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
        info["expected"] = self._answer_options[self._answer_correct_idx]
        info["question_type"] = self._question_type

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

    def _do_retrieve(self, info: dict) -> float:
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-5:]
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

        if len(new_tokens) < 3 and seed_tokens:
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
        self.context_tokens = self.context_tokens[:-1] + ["context:"] + self.working_buffer[-5:] + ["?"]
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
            reward += -0.02
        return obs, reward, done, info
