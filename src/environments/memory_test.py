"""
MemoryTest — Working memory and temporal reasoning via control tokens.

Three difficulty tiers testing progressively deeper temporal understanding:

  D1: Sequence recall. Agent sees a random word sequence in context, then
      answers ordinal/temporal queries: "what is first?", "what is last?",
      "what comes after X?"

  D2: General knowledge ordering. No priming sequence — tests what the WM
      already knows about ordered domains: days of the week, months, numbers,
      seasons, alphabet. "what day comes after Wednesday?", "what month is
      third?", "what is the last season?"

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

# ── D1: Random word sequences ──

WORD_POOL = [
    "cat", "dog", "sun", "hat", "red", "blue", "tree", "fish",
    "moon", "star", "book", "lamp", "rain", "snow", "wind", "hill",
    "rock", "lake", "bird", "leaf", "ring", "bell", "gold", "iron",
    "ship", "road", "wall", "door", "hand", "fire", "king", "wolf",
    "rose", "salt", "milk", "sand", "bone", "seed", "rope", "drum",
]

ORDINALS = ["first", "second", "third", "fourth"]

# ── D2: General knowledge ordered domains ──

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

# All ordered domains for D2: (sequence, domain_label, distractor_pool)
ORDERED_DOMAINS = [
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


def _make_d2_question() -> tuple[list[str], str, list[str]]:
    """D2: general knowledge ordering — no priming sequence.

    Returns (context_tokens, correct_answer, distractor_pool).
    """
    domain_seq, domain_label, pool = random.choice(ORDERED_DOMAINS)
    n = len(domain_seq)

    query_type = random.choice([
        "ordinal", "last", "after", "before", "next", "previous",
    ])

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
    Falls back to D2 questions until historical data is loaded.
    """
    # TODO: Load historical timeline data, ask ordering questions like:
    #   "what happened first: Renaissance or Industrial_Revolution?"
    #   "what came before World_War_II?"
    #   "what century was the printing_press invented?"
    # Data source: curated Wikipedia articles on major historical events.
    return _make_d2_question()


class MemoryTestEnv(ControlEnv):
    """
    Working memory and temporal reasoning via control tokens.

    D1: sequence + ordinal recall (primed)
    D2: general knowledge ordering (no priming, WM must know)
    D3: historical ordering (stub, falls back to D2)
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 100,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, min(3, difficulty))
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # D1 sequence params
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
            # D1: generate random sequence, then query it
            seq_len = random.randint(self.min_len, self.max_len)
            pool = list(WORD_POOL)
            random.shuffle(pool)
            self.sequence = pool[:seq_len]
            query_tokens, self.correct_answer, self._distractor_pool = \
                _make_d1_query(self.sequence)
            self.context_tokens = list(self.sequence) + query_tokens

        elif self.difficulty == 2:
            # D2: no priming sequence, general knowledge
            self.context_tokens, self.correct_answer, self._distractor_pool = \
                _make_d2_question()
            self.sequence = []

        else:
            # D3: stub — falls back to D2
            self.context_tokens, self.correct_answer, self._distractor_pool = \
                _make_d3_question()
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

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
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
