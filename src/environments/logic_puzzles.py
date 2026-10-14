"""
Logic Puzzles — Deductive reasoning from given premises.

Tests whether the AN can use WM-stored premises to derive conclusions.
Each round presents premises as context and asks the agent to pick
the correct conclusion from 5 options.

Puzzle types:
  - Syllogisms: "All A are B. X is A. Therefore X is ?"
  - Ordering: "A > B, B > C. Who is biggest?"
  - Set membership: "A is in {X,Y,Z}. B is not in {X,Y}. B is ?"
  - Conditional: "If A then B. A is true. Therefore B is ?"

Actions: 0-4 (select conclusion from options)
"""

import random
import torch
from .base import Environment


def _generate_syllogisms() -> list[tuple[list[str], str, list[str]]]:
    """Generate syllogistic reasoning problems."""
    categories = {
        "mortal": ["Socrates", "Plato", "Aristotle", "Caesar", "Cleopatra"],
        "flying": ["eagle", "sparrow", "robin", "hawk", "falcon"],
        "aquatic": ["salmon", "trout", "tuna", "cod", "bass"],
        "metallic": ["iron", "copper", "gold", "silver", "tin"],
        "wooden": ["oak", "pine", "maple", "birch", "cedar"],
    }

    problems = []
    for category, members in categories.items():
        for member in members:
            # "All [members] are [category]. X is a [member-type]. X is ?"
            context = ["all", members[0], "are", category,
                       member, "is", "a", members[0].lower()]
            distractors = [c for c in categories.keys() if c != category]
            problems.append((context, category, distractors))

    return problems


def _generate_ordering() -> list[tuple[list[str], str, list[str]]]:
    """Generate ordering/comparison problems."""
    names = ["Alice", "Bob", "Carol", "Dave", "Eve",
             "Frank", "Grace", "Hank", "Iris", "Jack"]
    properties = ["taller", "faster", "older", "heavier", "smarter"]

    problems = []
    for prop in properties:
        # Pick 3-4 names for a chain
        chain = random.sample(names, 4)
        # chain[0] > chain[1] > chain[2] > chain[3]

        # "A is [prop] than B. B is [prop] than C. Who is most [prop]?"
        context = [chain[0], "is", prop, "than", chain[1],
                   chain[1], "is", prop, "than", chain[2],
                   "who", "is", "most", prop]
        correct = chain[0]
        distractors = [n for n in chain[1:]] + random.sample(
            [n for n in names if n not in chain], 1)
        problems.append((context, correct, distractors))

        # "Who is least [prop]?"
        context2 = [chain[0], "is", prop, "than", chain[1],
                    chain[1], "is", prop, "than", chain[2],
                    "who", "is", "least", prop]
        correct2 = chain[2]
        distractors2 = [n for n in chain[:2]] + random.sample(
            [n for n in names if n not in chain], 2)
        problems.append((context2, correct2, distractors2))

        # Middle: "Who is between A and C?"
        context3 = [chain[0], "is", prop, "than", chain[1],
                    chain[1], "is", prop, "than", chain[2],
                    "who", "is", "between", chain[0], "and", chain[2]]
        correct3 = chain[1]
        distractors3 = [chain[0], chain[2]] + random.sample(
            [n for n in names if n not in chain], 2)
        problems.append((context3, correct3, distractors3))

    return problems


def _generate_conditionals() -> list[tuple[list[str], str, list[str]]]:
    """Generate conditional/if-then problems."""
    conditions = [
        (["if", "it", "rains", "then", "ground", "is", "wet",
          "it", "is", "raining"], "wet",
         ["dry", "hot", "cold", "frozen"]),
        (["if", "temperature", "below", "zero", "then", "water", "freezes",
          "temperature", "is", "below", "zero"], "freezes",
         ["boils", "evaporates", "melts", "flows"]),
        (["if", "sun", "sets", "then", "sky", "is", "dark",
          "sun", "has", "set"], "dark",
         ["bright", "blue", "clear", "warm"]),
        (["if", "plant", "gets", "light", "then", "plant", "grows",
          "plant", "gets", "light"], "grows",
         ["dies", "shrinks", "stops", "sleeps"]),
        (["if", "student", "studies", "then", "student", "passes",
          "student", "studies"], "passes",
         ["fails", "quits", "sleeps", "forgets"]),
    ]

    # Modus tollens: if A then B, not B, therefore not A
    tollens = [
        (["if", "it", "rains", "then", "ground", "is", "wet",
          "ground", "is", "not", "wet"], "not_raining",
         ["raining", "wet", "dry", "cold"]),
        (["if", "sun", "shines", "then", "warm",
          "it", "is", "not", "warm"], "not_shining",
         ["shining", "warm", "bright", "hot"]),
    ]

    return conditions + tollens


def _generate_set_problems() -> list[tuple[list[str], str, list[str]]]:
    """Generate set membership / elimination problems."""
    problems = []

    items = ["red", "blue", "green", "yellow", "purple",
             "orange", "pink", "black", "white", "brown"]

    for _ in range(10):
        subset = random.sample(items, 5)
        target = random.choice(subset)
        eliminated = [x for x in subset if x != target]
        random.shuffle(eliminated)

        # "The answer is one of [a,b,c,d,e]. It is not [a]. Not [b]. Not [c]. Not [d]. It is?"
        context = ["answer", "is", "one", "of"] + subset
        for e in eliminated:
            context.extend(["not", e])
        context.append("answer")

        distractors = eliminated
        problems.append((context, target, distractors))

    return problems


class LogicPuzzleEnv(Environment):
    """
    Deductive reasoning environment.

    Each round presents premises and asks for a conclusion.
    Tests whether the agent can follow logical rules.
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

        # Build problem pool based on difficulty
        if difficulty <= 1:
            self.problems = _generate_conditionals()
        elif difficulty <= 2:
            self.problems = (_generate_conditionals()
                             + _generate_syllogisms())
        else:
            self.problems = (_generate_conditionals()
                             + _generate_syllogisms()
                             + _generate_ordering()
                             + _generate_set_problems())

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        # Re-randomize ordering problems each reset
        if self.difficulty >= 3:
            self.problems = (_generate_conditionals()
                             + _generate_syllogisms()
                             + _generate_ordering()
                             + _generate_set_problems())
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
                    self.options.append(f"wrong{i}")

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
