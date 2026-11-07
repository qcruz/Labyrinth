"""
GeneralTrain — Cloze-style training on diverse real-world text.

Automated training environment that masks tokens from cached web passages
and tests the model's ability to predict the missing content. Passages
come from Wikipedia articles across all domains (science, history, art,
math, literature, etc.).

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

Cache: data/general_train_cache.json (rolling, built by fetch_general_train.py)
"""

import json
import os
import random
import torch
from .control_env import (
    ControlEnv, CTRL_OPTION_STATE, CTRL_RETRIEVE,
    CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP,
)

CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "data", "general_train_cache.json")

# Words too common to be useful as masked targets
# Class-level passage cache — shared across all instances, loaded once
_PASSAGE_CACHE: list[dict] | None = None
_DISTRACTOR_POOL: list[str] | None = None


STOP_WORDS = {
    "the", "a", "an", "is", "was", "were", "are", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "but", "or",
    "nor", "not", "so", "yet", "both", "either", "neither", "each",
    "every", "all", "any", "few", "more", "most", "other", "some", "such",
    "no", "only", "own", "same", "than", "too", "very", "just", "because",
    "if", "when", "while", "where", "how", "what", "which", "who", "whom",
    "this", "that", "these", "those", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "then", "there", "here", "up", "out", "about", "over",
    "also", "much", "even", "still", "said", "one", "two", "upon", "now",
    "well", "like", "know", "see", "come", "make", "go", "get", "take",
}


def _load_cache() -> list[dict]:
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return []


class GeneralTrainEnv(ControlEnv):
    """
    Cloze-style training on diverse cached text passages.

    Each round: passage with masked token(s) → pick/generate the missing content.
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

        # Context window size by difficulty
        self._context_sizes = {
            1: 25, 2: 18, 3: 15, 4: 12, 5: 10,
            6: 15, 7: 12, 8: 8,
        }
        # Mask length by difficulty
        self._mask_lengths = {
            1: 1, 2: 1, 3: 2, 4: 2, 5: 3,
            6: 1, 7: 2, 8: 3,
        }

        self._passages: list[dict] = []
        self._distractor_pool: list[str] = []

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._masked_tokens: list[str] = []

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.steps_this_round = 0

    def _load_passages(self):
        """Load and prepare passages from cache (class-level singleton)."""
        global _PASSAGE_CACHE, _DISTRACTOR_POOL

        if _PASSAGE_CACHE is not None:
            self._passages = _PASSAGE_CACHE
            self._distractor_pool = _DISTRACTOR_POOL or []
            return

        raw = _load_cache()
        if not raw:
            raw = self._generate_wm_passages()

        # Pre-filter: only keep passages with enough maskable tokens
        min_len = 8
        self._passages = [p for p in raw if len(p.get("tokens", [])) >= min_len]
        if not self._passages:
            self._passages = raw

        # Build distractor pool from all passage tokens
        all_tokens = set()
        for p in self._passages:
            for t in p.get("tokens", []):
                if t not in STOP_WORDS and len(t) >= 3:
                    all_tokens.add(t)
        self._distractor_pool = list(all_tokens)

        # Cache at class level (only if we got real data)
        if len(self._passages) > 5:
            _PASSAGE_CACHE = self._passages
            _DISTRACTOR_POOL = self._distractor_pool

    def _generate_wm_passages(self) -> list[dict]:
        """Generate pseudo-passages from WM content as fallback."""
        if not self._wm or not self._wm.vocab:
            return [{"tokens": ["the", "world", "is", "full", "of", "interesting",
                                "things", "to", "learn", "about", "every", "day",
                                "we", "discover", "something", "new"], "topic": "fallback"}]
        passages = []
        tokens = [t for t in self._wm.vocab if len(t) >= 3
                  and not t.startswith("<") and t not in STOP_WORDS]
        random.shuffle(tokens)
        # Build pseudo-passages from WM neighbors
        for seed in tokens[:50]:
            seed_id = self._wm.vocab.get(seed)
            if seed_id is None:
                continue
            nbs = self._wm._neighbors.get(seed_id, set())
            passage_tokens = [seed]
            for nb_id in list(nbs)[:20]:
                nb_tok = self._wm.reverse_vocab.get(nb_id)
                if nb_tok and len(nb_tok) >= 3 and nb_tok not in STOP_WORDS:
                    passage_tokens.append(nb_tok)
                if len(passage_tokens) >= 25:
                    break
            if len(passage_tokens) >= 10:
                passages.append({"tokens": passage_tokens, "topic": seed})
        return passages if passages else [
            {"tokens": ["knowledge", "grows", "through", "observation",
                        "practice", "reflection", "curiosity", "drives",
                        "learning", "forward", "every", "day"], "topic": "fallback"}
        ]

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.steps_this_round = 0
        if not self._passages:
            self._load_passages()
        self._new_question()

    def _new_question(self, _depth: int = 0):
        """Build a cloze question from a random passage."""
        self.steps_this_round = 0

        if not self._passages:
            self._load_passages()

        passage = random.choice(self._passages)
        tokens = list(passage.get("tokens", []))

        ctx_size = self._context_sizes.get(self.difficulty, 15)
        mask_len = self._mask_lengths.get(self.difficulty, 1)

        # Ensure passage is long enough
        if len(tokens) < ctx_size + mask_len:
            ctx_size = max(4, len(tokens) - mask_len)

        # Find maskable positions (skip stop words and short tokens)
        maskable = []
        for i in range(max(0, len(tokens) - mask_len + 1)):
            span = tokens[i:i + mask_len]
            if all(t not in STOP_WORDS and len(t) >= 3 for t in span):
                maskable.append(i)

        if not maskable:
            # Fallback: mask any position with len >= 2
            maskable = [i for i in range(max(0, len(tokens) - mask_len + 1))
                        if all(len(tokens[i + j]) >= 2 for j in range(mask_len)
                               if i + j < len(tokens))]

        if not maskable:
            # Last resort: mask position 0
            if len(tokens) >= mask_len:
                maskable = [0]
            elif _depth < 3:
                return self._new_question(_depth + 1)
            else:
                # Give up — use a trivial question
                self._masked_tokens = ["unknown"]
                self.context_tokens = ["[BLANK]"]
                self.working_buffer = ["[BLANK]"]
                self._build_mc_options()
                return

        mask_start = random.choice(maskable)
        self._masked_tokens = tokens[mask_start:mask_start + mask_len]

        # Build context: tokens around the mask, up to ctx_size
        # Place [BLANK] where the mask is
        ctx_start = max(0, mask_start - ctx_size // 2)
        ctx_end = min(len(tokens), ctx_start + ctx_size + mask_len)
        ctx_start = max(0, ctx_end - ctx_size - mask_len)

        context = (tokens[ctx_start:mask_start]
                   + ["[BLANK]"]
                   + tokens[mask_start + mask_len:ctx_end])

        self.context_tokens = context[:ctx_size + 1]  # +1 for [BLANK]
        self.working_buffer = list(self.context_tokens)

        if not self.generate_mode:
            self._build_mc_options()
        else:
            # Generate mode: correct answer is the masked text
            self._answer_options = []
            self._answer_correct_idx = 0

    def _build_mc_options(self):
        """Build MC options with correct answer + distractors."""
        answer = " ".join(self._masked_tokens)
        num_options = 5

        # Get distractors from the pool
        distractors = []
        mask_len = len(self._masked_tokens)

        if mask_len == 1:
            # Single word: pick random words from pool
            candidates = [w for w in self._distractor_pool if w != self._masked_tokens[0]]
            random.shuffle(candidates)
            distractors = candidates[:num_options - 1]
        else:
            # Multi-word: build phrases from pool
            candidates = [w for w in self._distractor_pool
                          if w not in self._masked_tokens]
            random.shuffle(candidates)
            for i in range(0, len(candidates) - mask_len, mask_len):
                phrase = " ".join(candidates[i:i + mask_len])
                if phrase != answer:
                    distractors.append(phrase)
                if len(distractors) >= num_options - 1:
                    break

        # Pad if needed
        while len(distractors) < num_options - 1:
            distractors.append(f"word_{len(distractors)}")

        # Build options with random correct position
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
            # MC mode: no generate needed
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
        info["expected"] = self._answer_options[self._answer_correct_idx]
        info["masked"] = " ".join(self._masked_tokens)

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

    def _on_submit(self, info):
        """For generate mode: check TextGen output against masked tokens."""
        if not self.generate_mode:
            return super()._on_submit(info)

        self.total_count += 1
        # Check if output buffer matches masked tokens
        generated = self.output_buffer[:len(self._masked_tokens)]
        expected = self._masked_tokens

        # Exact match check
        correct = (generated == expected)
        # Partial credit: count matching tokens
        matches = sum(1 for g, e in zip(generated, expected) if g == e)

        info["correct"] = correct
        info["generated"] = generated
        info["expected"] = expected
        info["partial_matches"] = matches

        if correct:
            self.correct_count += 1
            reward = 3.0  # Higher reward for generation
        elif matches > 0:
            reward = 0.5 * matches  # Partial credit
        else:
            reward = -0.5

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
        info["generate_mode"] = self.generate_mode

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1

        # Force submit if stuck in a round too long
        if (self.steps_this_round >= self.max_steps_per_round
                and not self.generate_mode):
            # Auto-advance for MC mode
            pass

        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
