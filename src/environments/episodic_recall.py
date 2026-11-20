"""
Episodic Recall — Can the AN use WM recency signals to reconstruct
sequences and discriminate temporal ordering?

Unlike ContextRecall (immediate fact lookup), this tests true episodic
memory: the AN must distinguish WHEN things were observed and reconstruct
specific sequences from memory using control tokens.

Two question types per episode:

  REPLAY: Given a cue (first 1-2 tokens of a previously observed sequence),
  select the correct continuation from 5 options. The WM's edge recency and
  sequence index should discriminate the correct continuation from distractors.

  ORDERING: Given two tokens from different sequences, determine which was
  observed more recently. Tests whether the AN can read WM recency signals
  to make temporal judgments.

Encoding phase: 2-5 novel sequences observed into WM (not pre-taught).
Recall phase: AN uses retrieve/query_sequence/optionState/submit to answer.

Difficulty levels:
  D1: 2 sequences, no filler, immediate recall, replay only
  D2: 3-4 sequences, filler between encode and recall, mixed replay + ordering
  D3: 5 sequences, significant filler/interference, all question types
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
    CTRL_QUERY_SEQUENCE,
)


# Token pools for generating novel sequences.
# These are uncommon enough to avoid heavy pre-taught WM connections
# but real enough to have some WM signal.
POOL_A = [
    "amber", "bronze", "cedar", "dusk", "ember", "flint", "grove", "haze",
    "ivory", "jade", "kelp", "linen", "moss", "nova", "onyx", "pearl",
    "quartz", "reed", "slate", "thorn", "umber", "vale", "wren", "zinc",
]

POOL_B = [
    "drift", "gleam", "hover", "kneel", "latch", "merge", "orbit", "pulse",
    "roam", "sway", "trace", "vault", "weave", "yield", "bloom", "carve",
    "delve", "forge", "glide", "hoist", "lapse", "mend", "quest", "spark",
]

POOL_C = [
    "arch", "bolt", "coil", "dome", "edge", "fold", "grid", "hull",
    "lens", "mesh", "node", "pier", "ring", "slab", "tier", "vane",
    "wedge", "axis", "band", "core", "disk", "frame", "hinge", "loop",
]

ALL_POOLS = [POOL_A, POOL_B, POOL_C]


def _generate_novel_sequence(length: int = 4, used: set | None = None) -> list[str]:
    """Generate a sequence of tokens unlikely to co-occur in pre-taught WM data.

    Picks one token from each pool (round-robin) to minimize pre-existing
    WM connections between them.
    """
    used = used or set()
    seq = []
    attempts = 0
    while len(seq) < length and attempts < 100:
        pool = ALL_POOLS[len(seq) % len(ALL_POOLS)]
        candidates = [t for t in pool if t not in used]
        if not candidates:
            candidates = pool  # fallback
        tok = random.choice(candidates)
        if tok not in seq:  # no repeats within sequence
            seq.append(tok)
            used.add(tok)
        attempts += 1
    return seq


def _generate_filler(length: int = 3) -> list[str]:
    """Generate filler observation tokens (interference)."""
    filler_pool = ["step", "mark", "link", "path", "zone", "shift", "span", "turn"]
    return random.sample(filler_pool, min(length, len(filler_pool)))


class EpisodicRecallEnv(ControlEnv):
    """
    Episodic memory test via control tokens.

    Encoding: observe novel sequences into WM.
    Recall: answer replay and ordering questions using WM recency.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 6):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # Encoding config by difficulty
        self._nl_mode = difficulty >= 6
        if difficulty <= 1:
            self.num_sequences = 2
            self.seq_length = 3
            self.num_fillers = 0
            self.question_types = ["replay"]
        elif difficulty <= 2:
            self.num_sequences = 3
            self.seq_length = 4
            self.num_fillers = 2
            self.question_types = ["replay", "ordering"]
        elif difficulty <= 3:
            self.num_sequences = 5
            self.seq_length = 4
            self.num_fillers = 4
            self.question_types = ["replay", "ordering"]
        elif difficulty <= 5:
            # D4-D5: more sequences, longer, heavier interference
            self.num_sequences = 6
            self.seq_length = 5
            self.num_fillers = 6
            self.question_types = ["replay", "ordering"]
        elif difficulty <= 8:
            # D6-D8: NL phrasing + heavy interference
            self.num_sequences = 7
            self.seq_length = 5
            self.num_fillers = 8
            self.question_types = ["replay", "ordering"]
        else:
            # D9-D10: maximum difficulty
            self.num_sequences = 8
            self.seq_length = 6
            self.num_fillers = 10
            self.question_types = ["replay", "ordering"]

        # Episode state
        self._encoded_sequences: list[list[str]] = []
        self._encode_order: list[int] = []  # indices into _encoded_sequences, order of observation
        self._current_question_type: str = "replay"
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._replay_cue: list[str] = []

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

        # Generate and encode sequences
        self._encode_sequences()

        # Start first question
        self._new_question()

    def _encode_sequences(self):
        """Generate novel sequences and observe them into WM."""
        self._encoded_sequences = []
        used_tokens: set[str] = set()

        for _ in range(self.num_sequences):
            seq = _generate_novel_sequence(self.seq_length, used_tokens)
            self._encoded_sequences.append(seq)

        # Observation order (sequential, but tracked for ordering questions)
        self._encode_order = list(range(self.num_sequences))
        random.shuffle(self._encode_order)

        # Observe into WM in shuffled order, with filler between
        if self._wm is not None:
            for i, seq_idx in enumerate(self._encode_order):
                seq = self._encoded_sequences[seq_idx]
                self._wm.observe_sequence(seq)

                # Insert filler observations for interference
                if self.num_fillers > 0 and i < len(self._encode_order) - 1:
                    filler = _generate_filler(self.num_fillers)
                    self._wm.observe_sequence(filler)

    def _new_question(self):
        """Generate a new replay or ordering question."""
        self.steps_this_round = 0

        if len(self.question_types) == 1:
            self._current_question_type = self.question_types[0]
        else:
            # Alternate between types, bias toward replay
            self._current_question_type = random.choices(
                self.question_types, weights=[0.6, 0.4])[0]

        if self._current_question_type == "replay":
            self._setup_replay_question()
        else:
            self._setup_ordering_question()

    def _setup_replay_question(self):
        """Set up a sequence continuation question.

        Cue: first 1-2 tokens of a sequence.
        Options: 5 possible continuations (1 correct, 4 distractors).
        """
        # Pick a random encoded sequence
        seq_idx = random.randrange(len(self._encoded_sequences))
        seq = self._encoded_sequences[seq_idx]

        # Cue: first 1-2 tokens
        cue_len = 1 if len(seq) <= 3 else random.choice([1, 2])
        self._replay_cue = seq[:cue_len]

        # Correct answer: the next token(s) after the cue
        correct = seq[cue_len] if cue_len < len(seq) else seq[-1]

        # Distractors: tokens from other sequences at the same position,
        # plus random tokens from the pools
        distractors = []

        # Tokens from other sequences at the continuation position
        for i, other_seq in enumerate(self._encoded_sequences):
            if i != seq_idx and cue_len < len(other_seq):
                d = other_seq[cue_len]
                if d != correct and d not in distractors:
                    distractors.append(d)

        # Fill remaining with random pool tokens
        all_used = {correct} | set(distractors)
        filler_pool = POOL_A + POOL_B + POOL_C
        random.shuffle(filler_pool)
        for t in filler_pool:
            if t not in all_used and len(distractors) < 4:
                distractors.append(t)
                all_used.add(t)

        distractors = distractors[:4]

        # Build options
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        d_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                if d_idx < len(distractors):
                    self._answer_options.append(distractors[d_idx])
                    d_idx += 1
                else:
                    self._answer_options.append(f"unknown_{i}")

        # Context: cue tokens + question marker
        if self._nl_mode:
            self.context_tokens = (["what", "token", "came", "after"] +
                                   self._replay_cue + ["in", "the", "sequence", "?"])
        else:
            self.context_tokens = ["recall:"] + self._replay_cue + ["->", "?"]
        self.working_buffer = list(self._replay_cue)
        self.output_buffer = []

    def _setup_ordering_question(self):
        """Set up a temporal ordering question.

        Present tokens from two sequences. Which was observed more recently?
        """
        if len(self._encoded_sequences) < 2:
            # Fallback to replay if not enough sequences
            self._setup_replay_question()
            return

        # Pick two sequences with different observation times
        idx_a, idx_b = random.sample(range(len(self._encoded_sequences)), 2)

        # Determine which was observed more recently (later in _encode_order)
        order_a = self._encode_order.index(idx_a)
        order_b = self._encode_order.index(idx_b)

        seq_a = self._encoded_sequences[idx_a]
        seq_b = self._encoded_sequences[idx_b]

        # Pick a representative token from each
        tok_a = seq_a[0]
        tok_b = seq_b[0]

        # The more recent one is whichever has higher order index
        if order_a > order_b:
            # A is more recent
            correct = tok_a
            other = tok_b
        else:
            # B is more recent
            correct = tok_b
            other = tok_a

        # Options: the two tokens + 3 distractors
        distractors = []
        all_used = {correct, other}
        filler_pool = POOL_A + POOL_B + POOL_C
        random.shuffle(filler_pool)
        for t in filler_pool:
            if t not in all_used and len(distractors) < 3:
                distractors.append(t)
                all_used.add(t)

        # Build 5 options with correct answer at random position
        self._answer_correct_idx = random.randint(0, 4)
        all_choices = [other] + distractors
        random.shuffle(all_choices)

        self._answer_options = []
        c_idx = 0
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct)
            else:
                if c_idx < len(all_choices):
                    self._answer_options.append(all_choices[c_idx])
                    c_idx += 1
                else:
                    self._answer_options.append(f"unknown_{i}")

        # Context: which was more recent?
        if self._nl_mode:
            self.context_tokens = ["which", "of", "these", "was", "observed",
                                   "more", "recently", tok_a, "or", tok_b, "?"]
        else:
            self.context_tokens = ["order:", tok_a, "vs", tok_b, "recent?"]
        self.working_buffer = [tok_a, tok_b]
        self.output_buffer = []

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["question_type"] = self._current_question_type

        if self._current_question_type == "replay":
            info["cue"] = " ".join(self._replay_cue)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1

        if self.round_num < self.max_rounds:
            # Re-encode sequences periodically to refresh recency
            if self.round_num % 5 == 0:
                self._encode_sequences()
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

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty
        return obs, reward, done, info

    def get_problem_tokens(self) -> list[str] | None:
        """Return current question tokens for WM observation."""
        if self.context_tokens:
            return list(self.context_tokens)
        return None
