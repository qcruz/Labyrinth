"""
Signal Recognition — Pure AN pattern detection without WM.

The AN sees raw token sequences with embedded patterns and must identify
the signal. This tests the AN's ability to process compact state features
and find structure — no WM associations needed.

Pattern types (incremental tiers):
  d=1: 2 options, repetition only (50% baseline)
  d=2: 2 options, repetition + outlier + parity
  d=3: 3 options, repetition + outlier + parity (33% baseline)
  d=4: 5 options, repetition + outlier + parity (20% baseline)
  d=5: 5 options + arithmetic/alternating/mirror
  d=6: 5 options + all patterns (geometric/embedded/anomaly)

WM absorbs the context sequence. Channel signals from absorbed
patterns should let the scoring MLP discriminate answers. Binary
tiers at D1-D2 make the initial learning achievable.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_OPTION_STATE,
    CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP,
)


class SignalRecognitionEnv(ControlEnv):
    """
    Pattern detection from raw token sequences.

    Each round: sequence with embedded pattern → optionState → pick answer.
    No WM retrieval needed — the signal is in the tokens themselves.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 3):
        # Only optionState needed — no retrieve, generate, etc.
        super().__init__(
            max_steps=max_rounds * max_steps_per_round,
            enabled_controls=[CTRL_OPTION_STATE],
            max_steps_per_round=max_steps_per_round,
        )
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # Number of answer options varies by difficulty tier
        if difficulty <= 2:
            self.num_options = 2
        elif difficulty <= 3:
            self.num_options = 3
        else:
            self.num_options = 5

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._pattern_type: str = ""

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._type_stats: dict[str, dict] = {}

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._type_stats = {}
        self._new_question()

    def _new_question(self):
        if self.difficulty <= 1:
            self._pattern_type = "repetition"
        elif self.difficulty <= 4:
            self._pattern_type = random.choice(
                ["repetition", "outlier", "parity"])
        elif self.difficulty <= 5:
            self._pattern_type = random.choice(
                ["repetition", "outlier", "parity",
                 "arithmetic", "alternating", "mirror"])
        else:
            self._pattern_type = random.choice(
                ["repetition", "outlier", "parity",
                 "arithmetic", "alternating", "mirror",
                 "geometric", "embedded", "anomaly"])

        builder = getattr(self, f"_build_{self._pattern_type}", None)
        if builder:
            builder()
        else:
            self._build_repetition()

        self.steps_this_round = 0

    # ── Pattern builders ──

    def _build_repetition(self):
        """Which token repeats in this sequence?"""
        # Generate 5-7 unique tokens, repeat one
        pool = random.sample(range(10, 99), 7)
        repeat_val = pool[0]
        seq = list(pool[:6])
        # Insert the repeat at a different position
        insert_pos = random.randint(1, len(seq))
        seq.insert(insert_pos, repeat_val)
        random.shuffle(seq)

        correct = str(repeat_val)
        # Distractors: other values in the sequence that don't repeat
        non_repeating = [str(v) for v in pool[1:6]]
        random.shuffle(non_repeating)
        distractors = non_repeating[:4]

        self._set_mc(
            context_prefix=["find", "repeat", ":"],
            sequence=[str(v) for v in seq],
            correct=correct,
            distractors=distractors,
        )

    def _build_outlier(self):
        """Which number doesn't fit the range?"""
        # Generate a cluster of numbers in a tight range, plus one far outlier
        center = random.randint(20, 80)
        spread = random.randint(2, 5)
        cluster = [center + random.randint(-spread, spread) for _ in range(5)]
        # Outlier is far from center
        outlier = center + random.choice([-1, 1]) * random.randint(20, 40)
        seq = cluster + [outlier]
        random.shuffle(seq)

        correct = str(outlier)
        distractors = [str(v) for v in cluster[:4]]

        self._set_mc(
            context_prefix=["find", "outlier", ":"],
            sequence=[str(v) for v in seq],
            correct=correct,
            distractors=distractors,
        )

    def _build_parity(self):
        """Which number breaks the odd/even pattern?"""
        is_even = random.choice([True, False])
        if is_even:
            seq = [random.randint(1, 49) * 2 for _ in range(5)]
            breaker = random.randint(1, 49) * 2 + 1  # odd
            label = "even"
        else:
            seq = [random.randint(0, 49) * 2 + 1 for _ in range(5)]
            breaker = random.randint(1, 49) * 2  # even
            label = "odd"
        seq.append(breaker)
        random.shuffle(seq)

        correct = str(breaker)
        distractors = [str(v) for v in seq if v != breaker][:4]

        self._set_mc(
            context_prefix=["all", label, "except", ":"],
            sequence=[str(v) for v in seq],
            correct=correct,
            distractors=distractors,
        )

    def _build_arithmetic(self):
        """What comes next in an arithmetic sequence?"""
        start = random.randint(1, 30)
        step = random.choice([2, 3, 4, 5, -2, -3])
        seq = [start + step * i for i in range(5)]
        answer = start + step * 5

        distractors = set()
        while len(distractors) < 4:
            d = answer + random.choice([-3, -2, -1, 1, 2, 3])
            if d != answer:
                distractors.add(d)

        self._set_mc(
            context_prefix=["next", "in", "sequence", ":"],
            sequence=[str(v) for v in seq] + ["?"],
            correct=str(answer),
            distractors=[str(d) for d in distractors],
        )

    def _build_alternating(self):
        """Which token breaks an A-B-A-B-A pattern?"""
        a = random.randint(10, 50)
        b = random.randint(51, 90)
        # A-B-A-B-A-B pattern with one break
        pattern = [a, b] * 3  # 6 elements
        break_pos = random.randint(0, 5)
        breaker = random.randint(10, 90)
        while breaker == a or breaker == b:
            breaker = random.randint(10, 90)
        pattern[break_pos] = breaker

        correct = str(breaker)
        distractors = list({str(a), str(b)})
        while len(distractors) < 4:
            d = random.randint(10, 90)
            s = str(d)
            if s != correct and s not in distractors:
                distractors.append(s)

        self._set_mc(
            context_prefix=["find", "break", "in", "pattern", ":"],
            sequence=[str(v) for v in pattern],
            correct=correct,
            distractors=distractors[:4],
        )

    def _build_mirror(self):
        """Which token breaks a palindrome sequence?"""
        half_len = random.randint(3, 4)
        half = [random.randint(10, 99) for _ in range(half_len)]
        palindrome = half + half[::-1]
        # Break one position
        break_pos = random.randint(0, len(palindrome) - 1)
        mirror_pos = len(palindrome) - 1 - break_pos
        original = palindrome[break_pos]
        breaker = random.randint(10, 99)
        while breaker == original:
            breaker = random.randint(10, 99)
        palindrome[break_pos] = breaker

        correct = str(breaker)
        others = [str(v) for v in palindrome if v != breaker]
        random.shuffle(others)
        distractors = list(dict.fromkeys(others))[:4]  # unique, preserving order
        while len(distractors) < 4:
            distractors.append(str(random.randint(10, 99)))

        self._set_mc(
            context_prefix=["find", "break", "in", "mirror", ":"],
            sequence=[str(v) for v in palindrome],
            correct=correct,
            distractors=distractors,
        )

    def _build_geometric(self):
        """What comes next in a geometric sequence?"""
        start = random.choice([1, 2, 3, 5])
        ratio = random.choice([2, 3])
        seq = [start * (ratio ** i) for i in range(4)]
        answer = start * (ratio ** 4)

        distractors = set()
        while len(distractors) < 4:
            d = answer + random.choice([-5, -3, -1, 1, 3, 5,
                                         answer // 2, -answer // 3])
            if d != answer and d > 0:
                distractors.add(d)

        self._set_mc(
            context_prefix=["next", "in", "sequence", ":"],
            sequence=[str(v) for v in seq] + ["?"],
            correct=str(answer),
            distractors=[str(d) for d in list(distractors)[:4]],
        )

    def _build_embedded(self):
        """Find the repeated subsequence in noise."""
        # Create a short motif (3 tokens), embed it twice in noise
        motif = [random.randint(10, 99) for _ in range(3)]
        noise = [random.randint(10, 99) for _ in range(4)]
        # Ensure noise doesn't accidentally contain motif
        for i in range(len(noise)):
            while noise[i] in motif:
                noise[i] = random.randint(10, 99)

        seq = noise[:2] + motif + noise[2:] + motif
        # Ask which value is part of the repeated part
        correct = str(motif[0])

        pool = list({str(v) for v in noise if str(v) != correct})
        random.shuffle(pool)
        distractors = pool[:4]
        while len(distractors) < 4:
            distractors.append(str(random.randint(10, 99)))

        self._set_mc(
            context_prefix=["find", "repeated", "element", ":"],
            sequence=[str(v) for v in seq],
            correct=correct,
            distractors=distractors,
        )

    def _build_anomaly(self):
        """Which value is statistically anomalous?"""
        # All values near a mean except one that's >2 std away
        mean = random.randint(30, 70)
        std = random.randint(3, 6)
        normal = [mean + random.randint(-std, std) for _ in range(5)]
        anomaly = mean + random.choice([-1, 1]) * random.randint(std * 3, std * 5)
        seq = normal + [anomaly]
        random.shuffle(seq)

        correct = str(anomaly)
        distractors = [str(v) for v in normal[:4]]

        self._set_mc(
            context_prefix=["find", "anomaly", ":"],
            sequence=[str(v) for v in seq],
            correct=correct,
            distractors=distractors,
        )

    # ── Helpers ──

    def _set_mc(self, context_prefix: list[str], sequence: list[str],
                correct: str, distractors: list[str]):
        """Set up MC question from pattern components."""
        n = self.num_options
        self._answer_correct_idx = random.randint(0, n - 1)
        self._answer_options = []
        d_idx = 0
        for i in range(n):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                if d_idx < len(distractors):
                    self._answer_options.append(distractors[d_idx])
                    d_idx += 1
                else:
                    self._answer_options.append(str(random.randint(10, 99)))

        self.context_tokens = context_prefix + sequence
        self.working_buffer = list(sequence)

    # ── ControlEnv interface ──

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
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
        info["pattern_type"] = self._pattern_type

        # Track per-type stats
        if self._pattern_type not in self._type_stats:
            self._type_stats[self._pattern_type] = {"correct": 0, "total": 0}
        self._type_stats[self._pattern_type]["total"] += 1

        if correct:
            self.streak += 1
            self.correct_count += 1
            self._type_stats[self._pattern_type]["correct"] += 1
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

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count
        info["type_stats"] = {
            t: {"accuracy": s["correct"] / max(s["total"], 1),
                "total": s["total"]}
            for t, s in self._type_stats.items()
        }

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
