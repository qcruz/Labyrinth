"""
Text Prediction — Next-token prediction from natural language patterns.

The agent sees a sequence of tokens (words) and must predict the next
token from 5 options. Tests whether the WM can absorb language patterns
and whether the AN can use them for prediction.

Two modes:
  1. Pattern mode (default): Fixed patterns with hand-picked answers.
  2. Corpus mode: Dynamic problems from real text (e.g. Wikipedia).
     Blanks an uncommon word from a sequence; the WM's co-occurrence
     graph should triangulate to the answer from surrounding context.

Actions: 0-4 (select next token from options)

The token-native path uses observe_tokens() + get_problem_tokens().
"""

import random
from collections import Counter
import torch
from .base import Environment


# Pattern templates for testing.
# Each entry: (context, correct_answer, distractor_category)
# The correct answer should be strongly associated with the context in
# the teaching data. Distractors come from incompatible categories so
# the WM can discriminate — e.g., "eat the ___" → "apple" (food),
# not "table" (furniture) or "ran" (verb).
#
# Categories for cross-pattern distractors:
#   verbs: sat, barked, flew, swam, walked, played, sang, climbed
#   animals: cat, dog, bird, fish, horse, mouse, snake
#   places: house, park, river, mountain, forest, city, garden
#   objects: table, chair, door, window, book, ball, box, car
#   food: apple, bread, cake, milk, rice, egg
#   nature: tree, flower, water, sky, sun, moon, star
#   people: man, woman, child, boy, girl, teacher, doctor
#   adj: big, small, old, red, blue, green, dark, bright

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

# (context, correct_answer, correct_category, distractor_categories)
# correct_category: the pool the correct answer belongs to. Same-category
# alternatives get partial credit (they're plausible continuations too).
# Distractors from other categories get zero credit.
PATTERN_TEMPLATES = [
    # Subject → specific verb (other verbs = partial credit)
    ("the cat", "sat", "verbs", ["objects", "food", "nature"]),
    ("the dog", "ran", "verbs", ["objects", "food", "nature"]),
    ("the bird", "flew", "verbs", ["objects", "food", "places"]),
    ("the fish", "swam", "verbs", ["objects", "places", "people"]),
    ("the horse", "jumped", "verbs", ["objects", "food", "nature"]),
    ("the snake", "crawled", "verbs", ["objects", "food", "places"]),
    ("the man", "walked", "verbs", ["animals", "food", "nature"]),
    ("the child", "played", "verbs", ["animals", "food", "nature"]),
    # Verb → specific object (other nouns from same subcategory = partial)
    ("eat the", "apple", "food", ["verbs", "people", "adjectives"]),
    ("open the", "door", "objects", ["verbs", "animals", "food"]),
    ("read the", "book", "objects", ["verbs", "animals", "food"]),
    ("drink the", "water", "nature", ["verbs", "animals", "adjectives"]),
    ("throw the", "ball", "objects", ["verbs", "food", "people"]),
    ("climb the", "mountain", "places", ["verbs", "food", "animals"]),
    # Adjective → specific noun (other nouns from same subcategory = partial)
    ("the big", "house", "places", ["verbs", "food", "adjectives"]),
    ("the small", "box", "objects", ["verbs", "places", "animals"]),
    ("the red", "apple", "food", ["verbs", "people", "places"]),
    ("the blue", "sky", "nature", ["verbs", "food", "animals"]),
    ("the old", "tree", "nature", ["verbs", "food", "animals"]),
    ("the bright", "sun", "nature", ["verbs", "animals", "objects"]),
    # Preposition → specific noun (other nouns from same subcategory = partial)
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
    """
    Analyze a corpus for use in corpus-mode text prediction.

    Returns:
        word_freq: Counter of word frequencies across corpus
        valid_seqs: Sequences long enough and containing blankable words
        vocab_list: All unique non-stopword tokens for distractor sampling
    """
    word_freq: Counter = Counter()
    for seq in corpus:
        for token in seq:
            word_freq[token] += 1

    # Filter to sequences with at least one uncommon, non-stopword token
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
    """
    Generate token sequences from language patterns for pre-teaching.
    Each sequence is a context + correct continuation.
    """
    if patterns is None:
        patterns = PATTERN_TEMPLATES

    sequences = []
    for _ in range(count):
        context_str, correct, _corr_cat, _dist_cats = random.choice(patterns)
        context_tokens = context_str.split()
        sequences.append(context_tokens + [correct])

    return sequences


class TextPredictionEnv(Environment):
    """
    Next-token prediction environment.

    Each round presents a context (1-3 tokens) and 5 candidate
    continuations. The agent picks the most likely next token.

    Two modes:
      - Pattern mode (corpus=None): Uses fixed PATTERN_TEMPLATES.
      - Corpus mode (corpus=list of sequences): Dynamically generates
        fill-in-the-blank problems from real text. Blanks uncommon words
        so the WM's co-occurrence graph has unique triangulation signal.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, corpus: list[list[str]] | None = None):
        self.difficulty = difficulty
        self.round = 0
        self.max_rounds = 100
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

        # Current problem
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.option_weights: list[float] = [0.0] * 5
        self.correct_idx: int = 0
        self.correct_token: str = ""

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
            # Difficulty controls how many patterns
            if difficulty <= 1:
                self.patterns = PATTERN_TEMPLATES[:12]
            elif difficulty <= 2:
                self.patterns = PATTERN_TEMPLATES[:20]
            else:
                self.patterns = PATTERN_TEMPLATES

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return self._get_obs()

    # Correctness weights for reward scaling
    WEIGHT_PRIMARY = 1.0    # the designated correct answer
    WEIGHT_PARTIAL = 0.3    # same-category alternative (plausible continuation)
    WEIGHT_WRONG = 0.0      # cross-category distractor

    def _generate_problem(self) -> None:
        if self.corpus_mode:
            self._generate_corpus_problem()
        else:
            self._generate_pattern_problem()

    def _generate_pattern_problem(self) -> None:
        context_str, correct, correct_cat, distractor_cats = random.choice(self.patterns)
        self.context_tokens = context_str.split()
        self.correct_token = correct

        # Build option slots with correctness weights
        self.correct_idx = random.randint(0, 4)
        self.options = [""] * 5
        self.option_weights = [self.WEIGHT_WRONG] * 5
        used = {self.correct_token}

        # Place primary correct answer
        self.options[self.correct_idx] = self.correct_token
        self.option_weights[self.correct_idx] = self.WEIGHT_PRIMARY

        # Build same-category pool for partial-credit alternatives
        partial_pool = [t for t in DISTRACTOR_POOLS.get(correct_cat, [])
                        if t not in used]
        random.shuffle(partial_pool)

        # Build cross-category pool
        wrong_pool = []
        for cat in distractor_cats:
            wrong_pool.extend(DISTRACTOR_POOLS.get(cat, []))
        wrong_pool = [d for d in wrong_pool if d not in used]
        random.shuffle(wrong_pool)

        # Fill remaining slots: 1 partial-credit, 3 wrong-category
        empty_slots = [i for i in range(5) if i != self.correct_idx]
        random.shuffle(empty_slots)

        # First empty slot gets a same-category alternative (partial credit)
        if partial_pool and empty_slots:
            slot = empty_slots.pop(0)
            alt = partial_pool.pop()
            self.options[slot] = alt
            self.option_weights[slot] = self.WEIGHT_PARTIAL
            used.add(alt)

        # Remaining slots get cross-category distractors
        for slot in empty_slots:
            if wrong_pool:
                d = wrong_pool.pop()
                used.add(d)
                self.options[slot] = d
            else:
                self.options[slot] = f"word{slot}"

    def _generate_corpus_problem(self) -> None:
        """Generate a fill-in-the-blank problem from a real text sequence.

        Preserves token positions: the context is all tokens BEFORE the
        blank position, matching how the positional inverted index stores
        sequences. The answer should appear at position len(context) in
        matching stored sequences.
        """
        seq = random.choice(self._valid_seqs)

        # Score each position by uniqueness (prefer uncommon, non-stopword tokens)
        # Only consider positions 1+ so there's at least 1 context token before
        candidates = []
        for i, token in enumerate(seq):
            if i == 0:
                continue  # need at least 1 context token
            if token in STOPWORDS or len(token) <= 1:
                continue
            freq = self._word_freq[token]
            candidates.append((i, token, freq))

        if not candidates:
            candidates = [(i, t, self._word_freq[t])
                          for i, t in enumerate(seq) if i > 0 and t not in STOPWORDS]

        if not candidates:
            # Last resort: blank the last token regardless
            candidates = [(len(seq) - 1, seq[-1], self._word_freq[seq[-1]])]

        # Weight toward uncommon words: score = 1/freq
        weights = [1.0 / max(c[2], 1) for c in candidates]
        total_w = sum(weights)
        weights = [w / total_w for w in weights]
        chosen_idx = random.choices(range(len(candidates)), weights=weights, k=1)[0]
        blank_pos, answer, answer_freq = candidates[chosen_idx]

        # Context = all tokens BEFORE the blank position (preserves positions)
        self.context_tokens = list(seq[:blank_pos])
        self.correct_token = answer

        # Build options
        self.correct_idx = random.randint(0, 4)
        self.options = [""] * 5
        self.option_weights = [self.WEIGHT_WRONG] * 5
        used = {answer}
        seq_set = set(seq)

        self.options[self.correct_idx] = answer
        self.option_weights[self.correct_idx] = self.WEIGHT_PRIMARY

        # Pick 4 distractors from vocab, avoiding tokens in the same sequence
        distractor_pool = [t for t in self._vocab_list
                           if t not in used and t not in seq_set]
        random.shuffle(distractor_pool)

        for i in range(5):
            if i == self.correct_idx:
                continue
            if distractor_pool:
                d = distractor_pool.pop()
                used.add(d)
                self.options[i] = d
            else:
                self.options[i] = f"word{i}"

    def get_problem_tokens(self) -> list[str]:
        """Return context tokens for WM observation."""
        return self.context_tokens + ["→"]

    def get_option_tokens(self) -> list[list[str]]:
        """Return each option as a token list."""
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        weight = self.option_weights[action]
        correct = (action == self.correct_idx)
        partial = (weight > 0 and not correct)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        elif partial:
            # Same-category alternative — partial reward, no streak break
            self.correct_count += weight
            reward = weight * 2.0
        else:
            self.streak = 0
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "partial": partial,
            "weight": weight,
            "streak": self.streak,
            "accuracy": accuracy,
            "score": self.correct_count,
        }

        if not done:
            self._generate_problem()

        return self._get_obs(), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def _get_obs(self) -> torch.Tensor:
        """Fallback tensor observation for non-token WMs."""
        return torch.zeros(self.OBS_SIZE)

    def render(self, screen=None) -> None:
        if screen is None:
            return
        import pygame

        screen.fill((25, 30, 45))
        font_lg = pygame.font.SysFont("monospace", 28, bold=True)
        font_md = pygame.font.SysFont("monospace", 20)
        font_sm = pygame.font.SysFont("monospace", 16)

        # Context display
        context = " ".join(self.context_tokens) + " ___"
        surf = font_lg.render(context, True, (220, 220, 255))
        screen.blit(surf, (300 - surf.get_width() // 2, 80))

        # Options
        for i, opt in enumerate(self.options):
            x = 30 + i * 115
            y = 200
            color = (80, 140, 255) if i == self.correct_idx else (70, 70, 90)
            pygame.draw.rect(screen, color, (x, y, 100, 45), 0, 8)
            label = font_md.render(opt, True, (255, 255, 255))
            screen.blit(label, (x + 50 - label.get_width() // 2, y + 10))
            idx_label = font_sm.render(f"[{i}]", True, (150, 150, 150))
            screen.blit(idx_label, (x + 50 - idx_label.get_width() // 2, y + 50))

        # Stats
        accuracy = self.correct_count / max(self.total_count, 1)
        stats = [
            f"Round: {self.round}/{self.max_rounds}",
            f"Score: {self.correct_count}",
            f"Streak: {self.streak}",
            f"Accuracy: {accuracy:.0%}",
        ]
        for i, s in enumerate(stats):
            surf = font_sm.render(s, True, (160, 160, 180))
            screen.blit(surf, (20, 330 + i * 25))
