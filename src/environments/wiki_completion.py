"""
WikiCompletion — Fill-in-the-blank passage completion via control tokens.

Presents a passage from the corpus with a gap (1-3 tokens removed).
The AN must use retrieve/generate/optionState/submit to fill the gap.

Difficulty levels:
  D1: Short context (~8-15 tokens), 1-word gap, 2 options (correct + 1 unrelated)
  D2: Medium context (~15-25 tokens), 1-word gap, 3 options, unrelated distractors
  D3: Medium context, 1-word gap, 4 options, some same-domain distractors
  D4: Full passage, 5 options, passage-token distractors
  D5: Full passage, 5 options, harder same-sequence distractors

The passage comes from the text corpus (already absorbed into WM),
so the WM should have signal for the missing tokens via co-occurrence
and sliding window channels.

Actions: Control tokens only. Content selection via optionState.
"""

import json
import os
import random
import torch
from .control_env import ControlEnv


# Tokens to skip as gap targets — too common or structural
SKIP_TOKENS = {
    ".", ",", "the", "a", "an", "is", "are", "was", "were", "of", "in",
    "to", "and", "for", "on", "with", "that", "this", "it", "as", "by",
    "at", "or", "be", "has", "had", "have", "from", "not", "but", "its",
    "can", "will", "do", "did", "may", "would", "could", "should", "than",
    "been", "being", "which", "their", "there", "they", "he", "she", "we",
    "his", "her", "you", "your", "my", "no", "so", "if", "about", "up",
    "into", "when", "what", "all", "more", "some", "very", "just", "also",
    "then", "who", "how", "each", "other", "these", "such", "only", "over",
    "new", "most", "after", "between", "much", "any", "two", "many",
    "?", "!", ";", ":", "(", ")", "[", "]", "-", "--", "''", '""',
}

# Minimum token length to be a gap target
MIN_TOKEN_LEN = 3


def _load_corpus_sequences() -> list[list[str]]:
    """Load corpus sequences for passage sourcing."""
    corpus_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "data", "text_corpus", "corpus.json")
    if not os.path.exists(corpus_path):
        return []
    with open(corpus_path) as f:
        data = json.load(f)
    return data.get("sequences", [])


# Cache corpus at module level (loaded once)
_CORPUS_CACHE: list[list[str]] | None = None


def _get_corpus() -> list[list[str]]:
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None:
        _CORPUS_CACHE = _load_corpus_sequences()
    return _CORPUS_CACHE


def _is_good_gap_token(token: str) -> bool:
    """Check if a token is a good candidate for a gap."""
    if token.lower() in SKIP_TOKENS:
        return False
    if len(token) < MIN_TOKEN_LEN:
        return False
    if token.isdigit():
        return True  # numbers are good gap targets
    if not any(c.isalpha() for c in token):
        return False
    return True


def _find_short_passage(
    corpus: list[list[str]], target_len: int = 12
) -> tuple[list[str], int, str] | None:
    """Find a short passage window and pick a good gap position.

    Extracts a window of ~target_len tokens centered on a gap candidate,
    keeping the context short and focused.
    """
    for _ in range(80):
        seq = random.choice(corpus)
        if len(seq) < 8:
            continue

        # Find eligible gap positions (not at edges)
        candidates = []
        for i in range(2, len(seq) - 2):
            if _is_good_gap_token(seq[i]):
                candidates.append(i)

        if not candidates:
            continue

        gap_idx = random.choice(candidates)

        # Extract a window around the gap
        half = target_len // 2
        start = max(0, gap_idx - half)
        end = min(len(seq), start + target_len)
        start = max(0, end - target_len)  # adjust if near end

        window = list(seq[start:end])
        new_gap = gap_idx - start
        correct = window[new_gap]

        return window, new_gap, correct

    return None


def _find_full_passage(
    corpus: list[list[str]]
) -> tuple[list[str], int, str] | None:
    """Find a full corpus sequence and pick a good gap position."""
    for _ in range(50):
        seq = random.choice(corpus)
        if len(seq) < 8:
            continue

        candidates = []
        for i in range(2, len(seq) - 2):
            if _is_good_gap_token(seq[i]):
                candidates.append(i)

        if not candidates:
            continue

        gap_idx = random.choice(candidates)
        return list(seq), gap_idx, seq[gap_idx]

    return None


class WikiCompletionEnv(ControlEnv):
    """
    Fill-in-the-blank passage completion via control tokens.

    Each round: passage with gap → retrieve → optionState → pick answer.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(10, difficulty))
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _num_options(self) -> int:
        """Number of answer options based on difficulty."""
        if self.difficulty <= 1:
            return 2
        elif self.difficulty <= 2:
            return 3
        elif self.difficulty <= 3:
            return 4
        return 5

    def _get_distractors(self, correct: str, passage: list[str],
                         num_needed: int) -> list[str]:
        """Generate distractors — unrelated tokens that don't share WM sequences."""
        corpus = _get_corpus()
        distractors = set()

        # Find sequences containing the correct token (to avoid overlap)
        correct_seqs = set()
        if self._wm:
            cid = self._wm.vocab.get(correct)
            if cid is not None:
                correct_seqs = self._wm._token_sequences.get(cid, set())

        # D1-D3: unrelated distractors only
        # D4+: also add passage and same-domain distractors
        target = num_needed * 2  # gather extra for shuffling

        for seq in random.sample(corpus, min(300, len(corpus))):
            if correct in seq:
                continue
            for t in seq:
                if not _is_good_gap_token(t) or t == correct:
                    continue
                # At D1-D3: skip tokens sharing WM sequences with correct
                if self.difficulty <= 3 and self._wm and correct_seqs:
                    tid = self._wm.vocab.get(t)
                    if tid is not None:
                        t_seqs = self._wm._token_sequences.get(tid, set())
                        if t_seqs & correct_seqs:
                            continue
                distractors.add(t)
                if len(distractors) >= target:
                    break
            if len(distractors) >= target:
                break

        # D4+: add passage tokens as harder distractors
        if self.difficulty >= 4:
            for t in passage:
                if _is_good_gap_token(t) and t != correct:
                    distractors.add(t)

        distractors.discard(correct)
        result = list(distractors)
        random.shuffle(result)
        return result[:num_needed]

    def _new_question(self):
        corpus = _get_corpus()
        if not corpus:
            self.context_tokens = ["no", "corpus", "available", "?"]
            self._answer_options = ["error", "none"]
            self._answer_correct_idx = 0
            return

        # Context length scales with difficulty
        if self.difficulty <= 1:
            found = _find_short_passage(corpus, target_len=12)
        elif self.difficulty <= 2:
            found = _find_short_passage(corpus, target_len=18)
        elif self.difficulty <= 3:
            found = _find_short_passage(corpus, target_len=25)
        else:
            found = _find_full_passage(corpus)

        if not found:
            self.context_tokens = ["passage", "not", "found", "?"]
            n = self._num_options()
            self._answer_options = ["error"] * n
            self._answer_correct_idx = 0
            return

        passage, gap_idx, correct = found

        # Build context: passage with gap replaced by "___"
        context = list(passage)
        context[gap_idx] = "___"
        self.context_tokens = context
        self.working_buffer = list(context)

        # Build options — number scales with difficulty
        num_opts = self._num_options()
        num_distractors = num_opts - 1
        distractors = self._get_distractors(correct, passage, num_distractors)

        self._answer_correct_idx = random.randint(0, num_opts - 1)
        self._answer_options = []
        pool = list(distractors)

        for i in range(num_opts):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]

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

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
