"""
Kinship Reasoning — CLUTRR-style compositional generalization.

Given family relationship facts, infer indirect relationships.
Tests systematic generalization: train on k-hop, test on k+1 hop.

Hop levels:
  d1: 1-hop direct ("A is B's parent" → parent)
  d2: 2-hop composition ("A is B's parent, B is C's parent" → A is C's grandparent)
  d3: 3-hop composition ("A→B→C→D" → A is D's great-grandparent)

Relations: parent, child, sibling, spouse, grandparent, grandchild,
           uncle/aunt, nephew/niece, cousin

Actions: 0-4 (select relationship from options)
"""

import random
import torch
from .base import Environment


# ── Kinship relation composition rules ──
# (rel_A_to_B, rel_B_to_C) → rel_A_to_C
COMPOSITION_RULES = {
    ("parent", "parent"): "grandparent",
    ("parent", "sibling"): "uncle_aunt",
    ("parent", "spouse"): "parent",
    ("parent", "child"): "sibling",
    ("child", "child"): "grandchild",
    ("child", "parent"): "sibling",
    ("child", "sibling"): "cousin",
    ("sibling", "child"): "nephew_niece",
    ("sibling", "parent"): "parent",
    ("sibling", "sibling"): "sibling",
    ("grandparent", "parent"): "great_grandparent",
    ("grandchild", "child"): "great_grandchild",
    ("spouse", "parent"): "parent_in_law",
    ("spouse", "sibling"): "sibling_in_law",
    ("spouse", "child"): "child",
}

ALL_RELATIONS = [
    "parent", "child", "sibling", "spouse",
    "grandparent", "grandchild",
    "uncle_aunt", "nephew_niece", "cousin",
    "great_grandparent", "great_grandchild",
    "parent_in_law", "sibling_in_law",
]

# ── Name pools ──
NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Hank",
    "Iris", "Jack", "Kate", "Leo", "Maya", "Noah", "Olivia", "Pete",
    "Quinn", "Rosa", "Sam", "Tina", "Uma", "Vic", "Wendy", "Xander",
]

# ── Direct (1-hop) relations for teaching ──
DIRECT_RELATIONS = ["parent", "child", "sibling", "spouse"]


def _generate_1hop() -> list[tuple[list[str], str, list[str]]]:
    """Generate 1-hop direct relationship problems."""
    problems = []
    for _ in range(30):
        a, b = random.sample(NAMES, 2)
        rel = random.choice(DIRECT_RELATIONS)
        context = [a, "is", b + "'s", rel]
        distractors = [r for r in ALL_RELATIONS if r != rel]
        random.shuffle(distractors)
        problems.append((context, rel, distractors[:4]))
    return problems


def _generate_2hop() -> list[tuple[list[str], str, list[str]]]:
    """Generate 2-hop compositional problems."""
    problems = []
    for _ in range(30):
        a, b, c = random.sample(NAMES, 3)
        # Pick a valid composition
        valid_pairs = [(r1, r2) for (r1, r2) in COMPOSITION_RULES.keys()
                       if r1 in DIRECT_RELATIONS and r2 in DIRECT_RELATIONS]
        r1, r2 = random.choice(valid_pairs)
        composed = COMPOSITION_RULES[(r1, r2)]

        context = [a, "is", b + "'s", r1,
                   b, "is", c + "'s", r2,
                   "what", "is", a, "to", c]
        distractors = [r for r in ALL_RELATIONS if r != composed]
        random.shuffle(distractors)
        problems.append((context, composed, distractors[:4]))
    return problems


def _generate_3hop() -> list[tuple[list[str], str, list[str]]]:
    """Generate 3-hop compositional problems."""
    problems = []
    for _ in range(20):
        a, b, c, d = random.sample(NAMES, 4)
        # Build a valid 3-hop chain
        valid_pairs = [(r1, r2) for (r1, r2) in COMPOSITION_RULES.keys()
                       if r1 in DIRECT_RELATIONS and r2 in DIRECT_RELATIONS]
        r1, r2 = random.choice(valid_pairs)
        mid_rel = COMPOSITION_RULES[(r1, r2)]

        # Find a third relation that composes with mid_rel
        third_options = [(mid_rel, r3) for r3 in DIRECT_RELATIONS
                         if (mid_rel, r3) in COMPOSITION_RULES]
        if not third_options:
            continue

        _, r3 = random.choice(third_options)
        composed = COMPOSITION_RULES[(mid_rel, r3)]

        context = [a, "is", b + "'s", r1,
                   b, "is", c + "'s", r2,
                   c, "is", d + "'s", r3,
                   "what", "is", a, "to", d]
        distractors = [r for r in ALL_RELATIONS if r != composed]
        random.shuffle(distractors)
        problems.append((context, composed, distractors[:4]))
    return problems


class KinshipReasoningEnv(Environment):
    """
    CLUTRR-style kinship reasoning.

    Tests compositional generalization: can the agent compose
    relationship chains it hasn't seen during training?
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 50):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        self._rebuild_problems()

    def _rebuild_problems(self):
        if self.difficulty <= 1:
            self.problems = _generate_1hop()
        elif self.difficulty <= 2:
            self.problems = _generate_1hop() + _generate_2hop()
        else:
            self.problems = (_generate_1hop() + _generate_2hop()
                             + _generate_3hop())

    def get_teaching_sequences(self) -> list[list[str]]:
        """Return sequences for WM pre-teaching."""
        seqs = []
        # Teach direct relations
        for _ in range(5):
            for r1, r2 in COMPOSITION_RULES.keys():
                a, b, c = random.sample(NAMES, 3)
                seqs.append([a, "is", b + "'s", r1])
                seqs.append([b, "is", c + "'s", r2])
                composed = COMPOSITION_RULES[(r1, r2)]
                seqs.append([a, "is", c + "'s", composed])
        # Teach relation names
        for rel in ALL_RELATIONS:
            seqs.append(["relation", rel])
        return seqs

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._rebuild_problems()
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self):
        context, correct, distractors = random.choice(self.problems)
        self.context_tokens = list(context)

        self.correct_idx = random.randint(0, 4)
        self.options = []
        pool = list(distractors)
        random.shuffle(pool)

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct)
            else:
                if pool:
                    self.options.append(pool.pop())
                else:
                    self.options.append(f"unknown_{i}")

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens + ["?"]

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.round += 1
        self.total_count += 1
        correct = (action == self.correct_idx)

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        done = self.round >= self.max_rounds
        accuracy = self.correct_count / max(self.total_count, 1)
        info = {"correct": correct, "accuracy": accuracy}

        if not done:
            self._generate_problem()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
