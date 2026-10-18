"""
Text Prediction — Next-token prediction via control tokens.

The agent sees a sequence of tokens (words) in context and uses control
tokens to predict the next token:
  1. Context presented (1-3 tokens + "->")
  2. `retrieve` (optional) — pull WM neighbors for co-occurrence signal
  3. `optionState` — switch to content selection, see 5 options
  4. Pick correct next token — scored, advance to next problem

Two modes:
  1. Pattern mode (default): Fixed patterns with hand-picked answers.
  2. Corpus mode: Dynamic problems from real text.

Tests whether the WM can absorb language patterns and whether the AN
can retrieve and select correct predictions through the control workflow.

Multiple rounds per episode.
"""

import random
from collections import Counter
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)


# Pattern templates for testing.
# Each entry: (context, correct_answer, correct_category, distractor_categories)
DISTRACTOR_POOLS = {
    "verbs": ["sat", "barked", "flew", "swam", "walked", "played", "sang", "climbed",
              "jumped", "slept", "ate", "ran", "built", "wrote", "fell"],
    "animals": ["cat", "dog", "bird", "fish", "horse", "mouse", "snake", "rabbit"],
    "places": ["house", "park", "river", "mountain", "forest", "city", "garden"],
    "objects": ["table", "chair", "door", "window", "book", "ball", "box", "car"],
    "food": ["apple", "bread", "cake", "milk", "rice", "egg", "fish"],
    "nature": ["tree", "flower", "water", "sky", "sun", "moon", "star", "cloud"],
    "people": ["man", "woman", "child", "boy", "girl", "teacher", "doctor"],
    "adjectives": ["big", "small", "old", "red", "blue", "green", "dark", "bright"],
}

PATTERN_TEMPLATES = [
    ("the cat", "sat", "verbs", ["objects", "food", "nature"]),
    ("the dog", "ran", "verbs", ["objects", "food", "nature"]),
    ("the bird", "flew", "verbs", ["objects", "food", "places"]),
    ("the fish", "swam", "verbs", ["objects", "places", "people"]),
    ("the horse", "jumped", "verbs", ["objects", "food", "nature"]),
    ("the snake", "crawled", "verbs", ["objects", "food", "places"]),
    ("the man", "walked", "verbs", ["animals", "food", "nature"]),
    ("the child", "played", "verbs", ["animals", "food", "nature"]),
    ("eat the", "apple", "food", ["verbs", "people", "adjectives"]),
    ("open the", "door", "objects", ["verbs", "animals", "food"]),
    ("read the", "book", "objects", ["verbs", "animals", "food"]),
    ("drink the", "water", "nature", ["verbs", "animals", "adjectives"]),
    ("throw the", "ball", "objects", ["verbs", "food", "people"]),
    ("climb the", "mountain", "places", ["verbs", "food", "animals"]),
    ("the big", "house", "places", ["verbs", "food", "adjectives"]),
    ("the small", "box", "objects", ["verbs", "places", "animals"]),
    ("the red", "apple", "food", ["verbs", "people", "places"]),
    ("the blue", "sky", "nature", ["verbs", "food", "animals"]),
    ("the old", "tree", "nature", ["verbs", "food", "animals"]),
    ("the bright", "sun", "nature", ["verbs", "animals", "objects"]),
    ("in the", "house", "places", ["verbs", "animals", "adjectives"]),
    ("on the", "table", "objects", ["verbs", "animals", "adjectives"]),
    ("under the", "tree", "nature", ["verbs", "animals", "food"]),
    ("near the", "river", "places", ["verbs", "animals", "food"]),
]

# Common words to never blank — they don't carry unique signal
STOPWORDS = {"the", "a", "an", "is", "in", "on", "of", "to", "and", "or",
             "it", "he", "she", "we", "by", "at", "as", "be", "do", "if",
             "so", "no", "up", "my", ".", "was", "are", "has", "had", "for",
             "with", "that", "this", "from", "not", "but", "its", "can",
             "all", "been", "have", "were", "than", "also", "into", "such",
             "which", "when", "more", "most", "some", "other", "may", "used",
             "one", "two", "first"}


def build_corpus_index(corpus: list[list[str]], min_seq_len: int = 4
                       ) -> tuple[Counter, list[list[str]], list[str]]:
    """Analyze a corpus for use in corpus-mode text prediction."""
    word_freq: Counter = Counter()
    for seq in corpus:
        for token in seq:
            word_freq[token] += 1

    valid_seqs = []
    for seq in corpus:
        if len(seq) < min_seq_len:
            continue
        has_blankable = any(
            t not in STOPWORDS and word_freq[t] < word_freq.most_common(1)[0][1] * 0.5
            for t in seq
        )
        if has_blankable:
            valid_seqs.append(seq)

    vocab_list = [t for t in word_freq if t not in STOPWORDS and len(t) > 1]
    return word_freq, valid_seqs, vocab_list


def generate_text_sequences(count: int, patterns: list | None = None) -> list[list[str]]:
    """Generate token sequences from language patterns for pre-teaching."""
    if patterns is None:
        patterns = PATTERN_TEMPLATES
    sequences = []
    for _ in range(count):
        context_str, correct, _corr_cat, _dist_cats = random.choice(patterns)
        context_tokens = context_str.split()
        sequences.append(context_tokens + [correct])
    return sequences


# Correctness weights for reward scaling
WEIGHT_PRIMARY = 1.0
WEIGHT_PARTIAL = 0.3
WEIGHT_WRONG = 0.0


class TextPredictionEnv(ControlEnv):
    """
    Next-token prediction via control tokens with optionState.

    Each round: context in buffer → retrieve (optional) → optionState →
    pick next token → scored → next problem.

    Two modes:
      - Pattern mode (corpus=None): Uses fixed PATTERN_TEMPLATES.
      - Corpus mode (corpus=list of sequences): fill-in-the-blank from text.

    Multiple rounds per episode.
    """

    def __init__(self, difficulty: int = 1, corpus: list[list[str]] | None = None,
                 max_rounds: int = 100, max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # Corpus mode
        self.corpus_mode = corpus is not None
        if self.corpus_mode:
            self._word_freq, self._valid_seqs, self._vocab_list = \
                build_corpus_index(corpus)
            self.patterns = None
        else:
            self._word_freq = None
            self._valid_seqs = None
            self._vocab_list = None
            if difficulty <= 1:
                self.patterns = PATTERN_TEMPLATES[:12]
            elif difficulty <= 2:
                self.patterns = PATTERN_TEMPLATES[:20]
            else:
                self.patterns = PATTERN_TEMPLATES

        self.current_context: list[str] = []
        self.correct_token: str = ""
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._option_weights: list[float] = []

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_problem()

    def _new_problem(self):
        self.steps_this_round = 0
        if self.corpus_mode:
            self._generate_corpus_problem()
        else:
            self._generate_pattern_problem()

    def _generate_pattern_problem(self):
        context_str, correct, correct_cat, distractor_cats = random.choice(self.patterns)
        self.current_context = context_str.split()
        self.correct_token = correct

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = [""] * 5
        self._option_weights = [WEIGHT_WRONG] * 5
        used = {correct}

        self._answer_options[self._answer_correct_idx] = correct
        self._option_weights[self._answer_correct_idx] = WEIGHT_PRIMARY

        # Same-category partial credit
        partial_pool = [t for t in DISTRACTOR_POOLS.get(correct_cat, [])
                        if t not in used]
        random.shuffle(partial_pool)

        # Cross-category distractors
        wrong_pool = []
        for cat in distractor_cats:
            wrong_pool.extend(DISTRACTOR_POOLS.get(cat, []))
        wrong_pool = [d for d in wrong_pool if d not in used]
        random.shuffle(wrong_pool)

        empty_slots = [i for i in range(5) if i != self._answer_correct_idx]
        random.shuffle(empty_slots)

        if partial_pool and empty_slots:
            slot = empty_slots.pop(0)
            alt = partial_pool.pop()
            self._answer_options[slot] = alt
            self._option_weights[slot] = WEIGHT_PARTIAL
            used.add(alt)

        for slot in empty_slots:
            if wrong_pool:
                d = wrong_pool.pop()
                used.add(d)
                self._answer_options[slot] = d
            else:
                self._answer_options[slot] = f"word{slot}"

        self.context_tokens = self.current_context + ["->"]
        self.working_buffer = list(self.current_context)
        self.output_buffer = []

    def _generate_corpus_problem(self):
        seq = random.choice(self._valid_seqs)

        candidates = []
        for i, token in enumerate(seq):
            if i == 0:
                continue
            if token in STOPWORDS or len(token) <= 1:
                continue
            freq = self._word_freq[token]
            candidates.append((i, token, freq))

        if not candidates:
            candidates = [(i, t, self._word_freq[t])
                          for i, t in enumerate(seq) if i > 0 and t not in STOPWORDS]
        if not candidates:
            candidates = [(len(seq) - 1, seq[-1], self._word_freq[seq[-1]])]

        weights = [1.0 / max(c[2], 1) for c in candidates]
        total_w = sum(weights)
        weights = [w / total_w for w in weights]
        chosen_idx = random.choices(range(len(candidates)), weights=weights, k=1)[0]
        blank_pos, answer, _ = candidates[chosen_idx]

        self.current_context = list(seq[:blank_pos])
        self.correct_token = answer

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = [""] * 5
        self._option_weights = [WEIGHT_WRONG] * 5
        used = {answer}
        seq_set = set(seq)

        self._answer_options[self._answer_correct_idx] = answer
        self._option_weights[self._answer_correct_idx] = WEIGHT_PRIMARY

        distractor_pool = [t for t in self._vocab_list
                           if t not in used and t not in seq_set]
        random.shuffle(distractor_pool)

        for i in range(5):
            if i == self._answer_correct_idx:
                continue
            if distractor_pool:
                d = distractor_pool.pop()
                used.add(d)
                self._answer_options[i] = d
            else:
                self._answer_options[i] = f"word{i}"

        self.context_tokens = self.current_context + ["->"]
        self.working_buffer = list(self.current_context)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= len(self.current_context) and opt == CTRL_RETRIEVE:
                return i
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        weight = self._option_weights[idx]
        correct = (idx == self._answer_correct_idx)
        partial = (weight > 0 and not correct)

        info["correct"] = correct
        info["partial"] = partial
        info["selected"] = option
        info["expected"] = self.correct_token
        info["context"] = " ".join(self.current_context)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        elif partial:
            self.correct_count += weight
            reward = weight * 2.0
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_problem()
        else:
            self.submitted = True

        return reward

    def _do_retrieve(self, info: dict) -> float:
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:]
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

        if len(new_tokens) < 3:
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
        self.context_tokens = (
            self.current_context
            + ["context:"] + self.working_buffer[-5:]
            + ["->"]
        )
        info["retrieved"] = new_tokens
        return 0.1 * len(new_tokens)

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
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
