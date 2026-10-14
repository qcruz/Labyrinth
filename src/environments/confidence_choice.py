"""
Confidence Choice — Pick the option the WM knows best.

Unlike FactsQA (pick the correct answer) or GapDetection (pick an
answerable question), this environment rewards the agent for selecting
whichever option the WM has the STRONGEST signal for — regardless of
what domain it's from.

This forces the AN to read WM signal magnitudes, not just patterns.
The AN must learn: "which of these 5 options does my WM know the most
about?" — a meta-cognitive skill that transfers to sandbox exploration.

Each round presents 5 tokens from mixed domains. Some are well-known
to the WM (high edge count, many sequences), others are rare or unknown.
The agent must identify the most familiar one.

Actions: 0-4 (select the option the WM knows best)

Requires set_wm() to provide a WM reference for familiarity computation.
"""

import random
import torch
from .base import Environment


# Token pools by expected WM familiarity level
FAMILIAR_TOKENS = [
    # From facts_starter_library — should be well-known
    "France", "Paris", "Japan", "Tokyo", "Germany", "Berlin",
    "cat", "mammal", "dog", "bird", "eagle", "fish",
    "oxygen", "O", "hydrogen", "H", "carbon", "C",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "January", "February", "March", "April",
    "has_capital", "is_a", "has_symbol", "followed_by",
]

UNFAMILIAR_TOKENS = [
    # Unlikely to be in standard WM
    "quasar", "mitochondria", "algorithm", "fibonacci",
    "photon", "enzyme", "transistor", "polymer",
    "syntax", "metadata", "protocol", "bandwidth",
    "genome", "isotope", "catalyst", "neutron",
    "quaternion", "topology", "morpheme", "phoneme",
    "cortisol", "serotonin", "dopamine", "ribosome",
    "asteroid", "supernova", "pulsar", "nebula",
]

MEDIUM_TOKENS = [
    # Might be partially known depending on WM content
    "water", "sun", "earth", "moon", "light", "energy",
    "king", "queen", "prince", "castle", "forest", "river",
    "number", "add", "multiply", "equal", "zero", "one",
    "the", "is", "and", "of", "to", "in",
]


class ConfidenceChoiceEnv(Environment):
    """
    Pick the option the WM knows best.

    Requires set_wm() before use — the environment queries the WM
    to determine ground truth familiarity for each option.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 50):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self._wm = None

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self._best_idx: int = 0
        self._familiarity_scores: list[float] = []

    def set_wm(self, wm):
        """Provide WM reference for familiarity computation."""
        self._wm = wm

    def _compute_familiarity(self, token: str) -> float:
        """Query WM for how well it knows this token."""
        if self._wm is None:
            return 0.0
        if token not in self._wm.vocab:
            return 0.0
        tid = self._wm.vocab[token]
        # Combine multiple signals
        import math
        neighbor_count = len(self._wm._neighbors.get(tid, set()))
        freq = self._wm._node_frequency[tid] if tid < len(self._wm._node_frequency) else 0
        seq_count = len(self._wm._token_sequences.get(tid, set()))
        # Weighted combination
        score = (math.log1p(neighbor_count) * 0.4
                 + math.log1p(freq) * 0.3
                 + math.log1p(seq_count) * 0.3)
        return score

    def _generate_problem(self):
        if self.difficulty <= 1:
            # Easy: 1 familiar + 4 unfamiliar
            familiar = random.sample(FAMILIAR_TOKENS, 1)
            unfamiliar = random.sample(UNFAMILIAR_TOKENS, 4)
            candidates = familiar + unfamiliar
        elif self.difficulty <= 2:
            # Medium: 2 familiar + 1 medium + 2 unfamiliar
            familiar = random.sample(FAMILIAR_TOKENS, 2)
            medium = random.sample(MEDIUM_TOKENS, 1)
            unfamiliar = random.sample(UNFAMILIAR_TOKENS, 2)
            candidates = familiar + medium + unfamiliar
        else:
            # Hard: mixed familiarity, must discriminate fine differences
            familiar = random.sample(FAMILIAR_TOKENS, 2)
            medium = random.sample(MEDIUM_TOKENS, 2)
            unfamiliar = random.sample(UNFAMILIAR_TOKENS, 1)
            candidates = familiar + medium + unfamiliar

        random.shuffle(candidates)
        self.options = candidates[:5]

        # Compute ground truth familiarity
        self._familiarity_scores = [self._compute_familiarity(t)
                                     for t in self.options]
        self._best_idx = self._familiarity_scores.index(
            max(self._familiarity_scores))

        self.context_tokens = ["confidence", "which", "most", "familiar"]

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1

        correct = (action == self._best_idx)

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            # Partial credit if picked a reasonably familiar option
            if action < len(self._familiarity_scores):
                chosen_score = self._familiarity_scores[action]
                best_score = self._familiarity_scores[self._best_idx]
                if best_score > 0:
                    ratio = chosen_score / best_score
                    reward = -1.0 + ratio  # ranges from -1 to 0
                else:
                    reward = -0.5  # all unfamiliar
            else:
                reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)

        info = {
            "correct": correct,
            "accuracy": accuracy,
            "best_option": self.options[self._best_idx],
            "best_score": self._familiarity_scores[self._best_idx],
            "chosen_score": (self._familiarity_scores[action]
                            if action < len(self._familiarity_scores) else 0),
        }

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
