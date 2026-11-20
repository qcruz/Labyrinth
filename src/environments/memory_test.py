"""
MemoryTest — Working memory and temporal reasoning via control tokens.

Three difficulty tiers testing progressively deeper temporal understanding:

  D1: General knowledge ordering. Tests what the WM already knows about
      ordered domains: days of the week, months, numbers, seasons, alphabet.
      "what day comes after Wednesday?", "what month is third?"
      WM should already have these sequences from corpus/teaching data.

  D2: Sequence recall via absorb. Agent sees a random word sequence in
      context and must ABSORB it into WM before answering ordinal/temporal
      queries. Without absorb, the sliding window has no chain to match.
      Tests the absorb → optionState → submit workflow.

  D3: Historical temporal ordering. (STUB) Wikipedia articles absorbed into
      WM before training. Questions about real-world event ordering.
      Requires data prep — not yet implemented.

Temporal vocabulary built up across levels: first, second, last, before,
after, middle, next, previous, comes, follows, precedes.
"""

import random
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP,
)

# ── D2: Random word sequences (absorb required) ──

WORD_POOL = [
    "cat", "dog", "sun", "hat", "red", "blue", "tree", "fish",
    "moon", "star", "book", "lamp", "rain", "snow", "wind", "hill",
    "rock", "lake", "bird", "leaf", "ring", "bell", "gold", "iron",
    "ship", "road", "wall", "door", "hand", "fire", "king", "wolf",
    "rose", "salt", "milk", "sand", "bone", "seed", "rope", "drum",
]

ORDINALS = ["first", "second", "third", "fourth"]

# ── D1: General knowledge ordered domains ──

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
SEASONS = ["spring", "summer", "autumn", "winter"]
NUMBER_WORDS = [
    "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten",
]
ALPHABET = list("abcdefghijklmnopqrstuvwxyz")

# Ordered domains with WM sliding window data (days/months from facts_generator).
# Seasons, numbers, alphabet lack dedicated WM teaching sequences — add them
# here once the WM naturally encounters that data.
ORDERED_DOMAINS_WM = [
    (DAYS, "day", DAYS),
    (MONTHS, "month", MONTHS),
]

# All ordered domains (including those without WM coverage — for future use)
ORDERED_DOMAINS_ALL = [
    (DAYS, "day", DAYS),
    (MONTHS, "month", MONTHS),
    (SEASONS, "season", SEASONS),
    (NUMBER_WORDS, "number", NUMBER_WORDS),
    (ALPHABET, "letter", ALPHABET),
]


def _make_d1_query(sequence: list[str]) -> tuple[list[str], str, list[str]]:
    """D1: ordinal/temporal queries on a shown sequence.

    Returns (query_tokens, correct_answer, distractor_pool).
    """
    n = len(sequence)
    query_type = random.choice(["ordinal", "last", "before", "after"])

    if query_type == "last":
        return ["what", "is", "last", "?"], sequence[-1], WORD_POOL

    if query_type == "before" and n >= 2:
        idx = random.randint(1, n - 1)
        return (["what", "comes", "before", sequence[idx], "?"],
                sequence[idx - 1], WORD_POOL)

    if query_type == "after" and n >= 2:
        idx = random.randint(0, n - 2)
        return (["what", "comes", "after", sequence[idx], "?"],
                sequence[idx + 1], WORD_POOL)

    # ordinal
    max_ord = min(n, len(ORDINALS))
    idx = random.randint(0, max_ord - 1)
    return ["what", "is", ORDINALS[idx], "?"], sequence[idx], WORD_POOL


def _make_ordered_question(wm_only: bool = True) -> tuple[list[str], str, list[str]]:
    """General knowledge ordering — no priming sequence.

    Args:
        wm_only: If True, only use domains with WM teaching data (days/months).
                 If False, use all ordered domains.

    Returns (context_tokens, correct_answer, distractor_pool).
    """
    domains = ORDERED_DOMAINS_WM if wm_only else ORDERED_DOMAINS_ALL
    domain_seq, domain_label, pool = random.choice(domains)
    n = len(domain_seq)

    # Weighted toward after/before/next/previous — these use sliding window
    # signal which the WM can actually discriminate. Ordinal/last require
    # absolute position encoding the WM doesn't have (yet).
    query_type = random.choices(
        ["ordinal", "last", "after", "before", "next", "previous"],
        weights=[1, 1, 3, 3, 3, 3],
        k=1,
    )[0]

    if query_type == "ordinal":
        max_ord = min(n, len(ORDINALS))
        idx = random.randint(0, max_ord - 1)
        ctx = ["what", domain_label, "is", ORDINALS[idx], "?"]
        return ctx, domain_seq[idx], pool

    if query_type == "last":
        ctx = ["what", "is", "the", "last", domain_label, "?"]
        return ctx, domain_seq[-1], pool

    if query_type in ("after", "next"):
        idx = random.randint(0, n - 2)
        ref = domain_seq[idx]
        word = "after" if query_type == "after" else "next"
        ctx = ["what", domain_label, "comes", word, ref, "?"]
        return ctx, domain_seq[idx + 1], pool

    # before / previous
    idx = random.randint(1, n - 1)
    ref = domain_seq[idx]
    word = "before" if query_type == "before" else "previous"
    ctx = ["what", domain_label, "comes", word, ref, "?"]
    return ctx, domain_seq[idx - 1], pool


def _make_d3_question() -> tuple[list[str], str, list[str]]:
    """D3: historical temporal ordering. STUB — not yet implemented.

    Requires Wikipedia article data absorbed into WM before training.
    Falls back to ordered questions until historical data is loaded.
    """
    # TODO: Load historical timeline data, ask ordering questions like:
    #   "what happened first: Renaissance or Industrial_Revolution?"
    #   "what came before World_War_II?"
    #   "what century was the printing_press invented?"
    # Data source: curated Wikipedia articles on major historical events.
    return _make_ordered_question(wm_only=True)


class MemoryTestEnv(ControlEnv):
    """
    Working memory and temporal reasoning via control tokens.

    D1: general knowledge ordering (WM already knows days/months/etc)
    D2: random sequence recall (must absorb into WM first)
    D3: historical ordering (stub, falls back to D1-style)
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, difficulty)
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # D2 random sequence params
        self.min_len = 3
        self.max_len = 4

        self.sequence: list[str] = []
        self.correct_answer: str = ""
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._distractor_pool: list[str] = WORD_POOL

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_round()

    def _new_round(self):
        """Generate the next question based on difficulty."""
        self.steps_this_round = 0

        if self.difficulty == 1:
            # D1: general knowledge ordering — WM already knows these
            self.context_tokens, self.correct_answer, self._distractor_pool = \
                _make_ordered_question(wm_only=True)
            self.sequence = []

        elif self.difficulty == 2:
            # D2: random sequence recall — AN must absorb first
            seq_len = random.randint(self.min_len, self.max_len)
            pool = list(WORD_POOL)
            random.shuffle(pool)
            self.sequence = pool[:seq_len]
            query_tokens, self.correct_answer, self._distractor_pool = \
                _make_d1_query(self.sequence)
            self.context_tokens = list(self.sequence) + query_tokens

        elif self.difficulty == 3:
            # D3: all ordered domains (including seasons, numbers, alphabet)
            self.context_tokens, self.correct_answer, self._distractor_pool = \
                _make_ordered_question(wm_only=False)
            self.sequence = []

        elif self.difficulty <= 5:
            # D4-D5: longer random sequences (5-6 items) + harder queries
            seq_len = random.randint(5, 6)
            pool = list(WORD_POOL)
            random.shuffle(pool)
            self.sequence = pool[:seq_len]
            query_tokens, self.correct_answer, self._distractor_pool = \
                _make_d1_query(self.sequence)
            self.context_tokens = list(self.sequence) + query_tokens

        elif self.difficulty <= 8:
            # D6-D8: NL phrasing on all question types
            if random.random() < 0.5:
                # Ordered domain with NL
                domains = ORDERED_DOMAINS_ALL
                domain_seq, domain_label, pool = random.choice(domains)
                idx = random.randint(0, len(domain_seq) - 2)
                ref = domain_seq[idx]
                self.correct_answer = domain_seq[idx + 1]
                self._distractor_pool = pool
                self.context_tokens = ["what", domain_label, "comes",
                                       "right", "after", ref, "?"]
            else:
                # Sequence recall with NL
                seq_len = random.randint(4, 6)
                pool = list(WORD_POOL)
                random.shuffle(pool)
                self.sequence = pool[:seq_len]
                idx = random.randint(0, len(self.sequence) - 2)
                self.correct_answer = self.sequence[idx + 1]
                self._distractor_pool = WORD_POOL
                self.context_tokens = (["given", "the", "sequence"] +
                                       list(self.sequence) +
                                       ["what", "follows", self.sequence[idx], "?"])
            self.sequence = []

        else:
            # D9-D10: hardest NL MC — all domains, long sequences
            seq_len = random.randint(5, 7)
            pool = list(WORD_POOL)
            random.shuffle(pool)
            self.sequence = pool[:seq_len]
            query_tokens, self.correct_answer, self._distractor_pool = \
                _make_d1_query(self.sequence)
            self.context_tokens = (["remember", "the", "following", "items"] +
                                   list(self.sequence) +
                                   ["now", "answer"] + query_tokens)
            self.sequence = []

        # Build answer options (5 choices)
        self._answer_correct_idx = random.randint(0, 4)
        distractors = [w for w in self._distractor_pool
                       if w != self.correct_answer]
        random.shuffle(distractors)
        self._answer_options = []
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(self.correct_answer)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self.correct_answer
        info["question"] = " ".join(self.context_tokens)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1
        if self.round_num >= self.max_rounds:
            self.submitted = True
        else:
            self._new_round()

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
