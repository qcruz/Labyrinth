"""
Kinship Reasoning — CLUTRR-style compositional generalization via control tokens.

Given family relationship facts, infer indirect relationships.
Tests systematic generalization: train on k-hop, test on k+1 hop.

Hop levels:
  d1: 1-hop direct ("A is B's parent" → parent)
  d2: 2-hop composition ("A is B's parent, B is C's parent" → A is C's grandparent)
  d3: 3-hop composition ("A→B→C→D" → A is D's great-grandparent)

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


# ── Kinship relation composition rules ──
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

NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Hank",
    "Iris", "Jack", "Kate", "Leo", "Maya", "Noah", "Olivia", "Pete",
    "Quinn", "Rosa", "Sam", "Tina", "Uma", "Vic", "Wendy", "Xander",
]

DIRECT_RELATIONS = ["parent", "child", "sibling", "spouse"]


def _generate_1hop() -> list[tuple[list[str], str, list[str]]]:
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
    problems = []
    for _ in range(30):
        a, b, c = random.sample(NAMES, 3)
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
    problems = []
    for _ in range(20):
        a, b, c, d = random.sample(NAMES, 4)
        valid_pairs = [(r1, r2) for (r1, r2) in COMPOSITION_RULES.keys()
                       if r1 in DIRECT_RELATIONS and r2 in DIRECT_RELATIONS]
        r1, r2 = random.choice(valid_pairs)
        mid_rel = COMPOSITION_RULES[(r1, r2)]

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


class KinshipReasoningEnv(ControlEnv):
    """
    CLUTRR-style kinship reasoning via control tokens.
    """

    def __init__(self, difficulty: int = 1, rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def get_teaching_sequences(self) -> list[list[str]]:
        """Return sequences for WM pre-teaching."""
        seqs = []
        for _ in range(5):
            for r1, r2 in COMPOSITION_RULES.keys():
                a, b, c = random.sample(NAMES, 3)
                seqs.append([a, "is", b + "'s", r1])
                seqs.append([b, "is", c + "'s", r2])
                composed = COMPOSITION_RULES[(r1, r2)]
                seqs.append([a, "is", c + "'s", composed])
        for rel in ALL_RELATIONS:
            seqs.append(["relation", rel])
        return seqs

    def _rebuild_problems(self):
        if self.difficulty <= 1:
            self.problems = _generate_1hop()
        elif self.difficulty <= 2:
            self.problems = _generate_1hop() + _generate_2hop()
        elif self.difficulty <= 3:
            self.problems = (_generate_1hop() + _generate_2hop()
                             + _generate_3hop())
        elif self.difficulty <= 5:
            # D4-D5: heavier mix of 2-hop and 3-hop, fewer 1-hop
            self.problems = (_generate_1hop()[:10] + _generate_2hop() * 2
                             + _generate_3hop() * 2)
        else:
            # D6+: NL phrasing + all hop levels
            self.problems = (_generate_1hop() + _generate_2hop() * 2
                             + _generate_3hop() * 2)
            self._nl_mode = True

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._rebuild_problems()
        self._new_question()

    def _new_question(self):
        context, correct, distractors = random.choice(self.problems)
        if getattr(self, '_nl_mode', False):
            # Convert structured to NL: "A is B's parent" stays readable,
            # but wrap question part in natural phrasing
            nl_ctx = []
            i = 0
            while i < len(context):
                if i + 3 < len(context) and context[i + 1] == "is" and "'s" in context[i + 2]:
                    nl_ctx.extend([context[i], "is", "the", context[i + 3],
                                   "of", context[i + 2].replace("'s", "")])
                    i += 4
                else:
                    nl_ctx.append(context[i])
                    i += 1
            self.context_tokens = nl_ctx + ["?"]
        else:
            self.context_tokens = list(context) + ["?"]
        self.working_buffer = list(context)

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

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct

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
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
