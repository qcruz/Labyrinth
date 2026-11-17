"""
WikiCompletion — Fill-in-the-blank passage completion via control tokens.

Presents a passage from the corpus with a gap (1-3 tokens removed).
The AN must use retrieve/generate/optionState/submit to fill the gap.

Difficulty levels:
  D1: Single token gap, 5 options from corpus neighborhood
  D2: Single token gap, options include cross-domain distractors
  D3: Multi-token gap (2-3 tokens), harder distractors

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


def _find_passage_with_gap(
    corpus: list[list[str]], min_context: int = 8
) -> tuple[list[str], int, str] | None:
    """Find a corpus sequence and pick a good gap position.

    Returns (sequence, gap_index, removed_token) or None.
    """
    for _ in range(50):  # try up to 50 sequences
        seq = random.choice(corpus)
        if len(seq) < min_context:
            continue

        # Find eligible gap positions (not at edges)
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
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, min(3, difficulty))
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

    def _get_distractors(self, correct: str, passage: list[str],
                         gap_idx: int) -> list[str]:
        """Generate distractors based on difficulty."""
        corpus = _get_corpus()
        distractors = set()

        if self.difficulty <= 1:
            # D1: distractors from UNRELATED sequences (easy — no WM overlap)
            # Pick tokens that do NOT appear in sequences containing the correct token
            correct_seqs = set()
            if self._wm:
                cid = self._wm.vocab.get(correct)
                if cid is not None:
                    correct_seqs = self._wm._token_sequences.get(cid, set())
            for seq in random.sample(corpus, min(200, len(corpus))):
                if correct not in seq:
                    for t in seq:
                        if _is_good_gap_token(t) and t != correct:
                            # Skip tokens that share sequences with correct
                            if self._wm and correct_seqs:
                                tid = self._wm.vocab.get(t)
                                if tid is not None:
                                    t_seqs = self._wm._token_sequences.get(tid, set())
                                    if t_seqs & correct_seqs:
                                        continue  # shares sequences — too similar
                            distractors.add(t)
                        if len(distractors) >= 8:
                            break
                if len(distractors) >= 8:
                    break

        if self.difficulty >= 2 or len(distractors) < 4:
            # D2+: add cross-domain distractors from random sequences
            for seq in random.sample(corpus, min(100, len(corpus))):
                for t in seq:
                    if _is_good_gap_token(t) and t != correct:
                        distractors.add(t)
                    if len(distractors) >= 12:
                        break
                if len(distractors) >= 12:
                    break

        # Also add passage tokens as hard distractors (D2+)
        if self.difficulty >= 2:
            for t in passage:
                if _is_good_gap_token(t) and t != correct:
                    distractors.add(t)

        distractors.discard(correct)
        result = list(distractors)
        random.shuffle(result)
        return result[:8]

    def _new_question(self):
        corpus = _get_corpus()
        if not corpus:
            # Fallback: trivial question if no corpus
            self.context_tokens = ["no", "corpus", "available", "?"]
            self._answer_options = ["error"] * 5
            self._answer_correct_idx = 0
            return

        if self.difficulty >= 3:
            # D3: multi-token gap (2-3 tokens)
            result = self._make_multi_gap_question(corpus)
            if result:
                return

        # D1/D2: single token gap
        found = _find_passage_with_gap(corpus)
        if not found:
            self.context_tokens = ["passage", "not", "found", "?"]
            self._answer_options = ["error"] * 5
            self._answer_correct_idx = 0
            return

        passage, gap_idx, correct = found

        # Build context: passage with gap replaced by "___"
        context = list(passage)
        context[gap_idx] = "___"
        self.context_tokens = context
        self.working_buffer = list(context)

        # Build options
        distractors = self._get_distractors(correct, passage, gap_idx)
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        pool = list(distractors)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

    def _make_multi_gap_question(self, corpus) -> bool:
        """D3: remove 2-3 consecutive tokens, answer is the full phrase."""
        gap_len = random.choice([2, 2, 3])  # bias toward 2

        for _ in range(50):
            seq = random.choice(corpus)
            if len(seq) < 10:
                continue

            # Find a stretch of good tokens
            for start in range(2, len(seq) - gap_len - 2):
                chunk = seq[start:start + gap_len]
                if all(_is_good_gap_token(t) for t in chunk):
                    correct = " ".join(chunk)

                    # Build context with gap
                    context = list(seq[:start]) + ["___"] + list(seq[start + gap_len:])
                    self.context_tokens = context
                    self.working_buffer = list(context)

                    # Build distractors: other multi-token chunks
                    distractors = set()
                    for s2 in random.sample(corpus, min(100, len(corpus))):
                        if len(s2) >= gap_len + 4:
                            idx = random.randint(2, len(s2) - gap_len - 2)
                            d = " ".join(s2[idx:idx + gap_len])
                            if d != correct:
                                distractors.add(d)
                            if len(distractors) >= 8:
                                break

                    self._answer_correct_idx = random.randint(0, 4)
                    self._answer_options = []
                    pool = list(distractors)
                    random.shuffle(pool)

                    for i in range(5):
                        if i == self._answer_correct_idx:
                            self._answer_options.append(correct)
                        elif pool:
                            self._answer_options.append(pool.pop())
                        else:
                            self._answer_options.append(f"unknown_{i}")

                    return True

        return False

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
