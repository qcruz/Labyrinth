"""
Logic Puzzles — Deductive reasoning from given premises via control tokens.

Tests whether the AN can use WM-stored premises to derive conclusions.
Each round presents premises as context and asks the agent to pick
the correct conclusion via optionState.

Puzzle types:
  - Syllogisms: "All A are B. X is A. Therefore X is ?"
  - Ordering: "A > B, B > C. Who is biggest?"
  - Set membership: "A is in {X,Y,Z}. B is not in {X,Y}. B is ?"
  - Conditional: "If A then B. A is true. Therefore B is ?"

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv

# LogiQA integration — loaded lazily on first D2+ reset
_LOGIQA_CACHE: dict[str, list] | None = None


def _load_logiqa() -> dict[str, list[tuple[list[str], str, list[str]]]]:
    """Load LogiQA problems, converted to (context, correct, distractors) format."""
    global _LOGIQA_CACHE
    if _LOGIQA_CACHE is not None:
        return _LOGIQA_CACHE

    try:
        from src.data_generators.logiqa_loader import load_logiqa_by_difficulty
    except ImportError:
        _LOGIQA_CACHE = {"easy": [], "medium": [], "hard": []}
        return _LOGIQA_CACHE

    raw = load_logiqa_by_difficulty("train")
    result = {}
    for tier, problems in raw.items():
        converted = []
        for ctx_tokens, opt_strings, correct_idx in problems:
            correct = opt_strings[correct_idx]
            distractors = [o for i, o in enumerate(opt_strings) if i != correct_idx]
            converted.append((ctx_tokens, correct, distractors))
        result[tier] = converted

    _LOGIQA_CACHE = result
    return result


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
        chain = random.sample(names, 4)

        context = [chain[0], "is", prop, "than", chain[1],
                   chain[1], "is", prop, "than", chain[2],
                   "who", "is", "most", prop]
        correct = chain[0]
        distractors = [n for n in chain[1:]] + random.sample(
            [n for n in names if n not in chain], 1)
        problems.append((context, correct, distractors))

        context2 = [chain[0], "is", prop, "than", chain[1],
                    chain[1], "is", prop, "than", chain[2],
                    "who", "is", "least", prop]
        correct2 = chain[2]
        distractors2 = [n for n in chain[:2]] + random.sample(
            [n for n in names if n not in chain], 2)
        problems.append((context2, correct2, distractors2))

        context3 = [chain[0], "is", prop, "than", chain[1],
                    chain[1], "is", prop, "than", chain[2],
                    "who", "is", "between", chain[0], "and", chain[2]]
        correct3 = chain[1]
        distractors3 = [chain[0], chain[2]] + random.sample(
            [n for n in names if n not in chain], 2)
        problems.append((context3, correct3, distractors3))

    return problems


def _generate_simple_association() -> list[tuple[list[str], str, list[str]]]:
    """D1: Simple cause→effect completion. WM should have direct signal."""
    problems = [
        # Weather
        (["rain", "causes"], "wet", ["dry", "hot", "bright", "hard"]),
        (["sun", "causes"], "warm", ["cold", "wet", "dark", "heavy"]),
        (["cloud", "causes"], "rain", ["sun", "dry", "hot", "clear"]),
        (["snow", "causes"], "cold", ["hot", "wet", "bright", "dry"]),
        (["storm", "causes"], "wind", ["calm", "dry", "warm", "light"]),
        (["frost", "causes"], "cold", ["hot", "warm", "dry", "soft"]),
        # Temperature
        (["fire", "causes"], "hot", ["cold", "wet", "dark", "soft"]),
        (["freeze", "causes"], "ice", ["fire", "warm", "liquid", "soft"]),
        (["heat", "causes"], "hot", ["cold", "frozen", "dark", "wet"]),
        (["boil", "causes"], "steam", ["ice", "cold", "frozen", "solid"]),
        # Nature
        (["light", "causes"], "grow", ["shrink", "dark", "cold", "fall"]),
        (["seed", "causes"], "plant", ["rock", "metal", "fire", "ice"]),
        (["water", "causes"], "grow", ["shrink", "burn", "freeze", "break"]),
        # Human
        (["study", "causes"], "learn", ["forget", "sleep", "break", "fall"]),
        (["sleep", "causes"], "rest", ["work", "run", "burn", "fight"]),
        (["exercise", "causes"], "strong", ["weak", "tired", "cold", "dark"]),
        (["eat", "causes"], "energy", ["sleep", "cold", "dark", "empty"]),
        (["practice", "causes"], "improve", ["forget", "break", "fall", "lose"]),
        # Physical
        (["push", "causes"], "move", ["stop", "freeze", "break", "fall"]),
        (["drop", "causes"], "fall", ["rise", "stop", "grow", "freeze"]),
    ]
    return problems


def _generate_one_step_causal() -> list[tuple[list[str], str, list[str]]]:
    """D2: One-step if-then. Slightly more structured than D1."""
    problems = [
        (["if", "rain", "then"], "wet", ["dry", "hot", "bright", "hard"]),
        (["if", "sun", "then"], "warm", ["cold", "wet", "dark", "heavy"]),
        (["if", "cloud", "then"], "rain", ["sun", "dry", "hot", "clear"]),
        (["if", "fire", "then"], "hot", ["cold", "wet", "dark", "soft"]),
        (["if", "freeze", "then"], "cold", ["hot", "warm", "bright", "soft"]),
        (["if", "snow", "then"], "cold", ["hot", "dry", "bright", "soft"]),
        (["if", "light", "then"], "grow", ["shrink", "dark", "cold", "fall"]),
        (["if", "study", "then"], "learn", ["forget", "sleep", "break", "fall"]),
        (["if", "sleep", "then"], "rest", ["work", "run", "burn", "fight"]),
        (["if", "push", "then"], "move", ["stop", "freeze", "break", "shrink"]),
        (["if", "drop", "then"], "fall", ["rise", "stop", "grow", "freeze"]),
        (["if", "heat", "then"], "hot", ["cold", "frozen", "dark", "wet"]),
        (["if", "exercise", "then"], "strong", ["weak", "cold", "dark", "empty"]),
        (["if", "eat", "then"], "energy", ["sleep", "cold", "dark", "empty"]),
        (["if", "practice", "then"], "improve", ["forget", "break", "fall", "lose"]),
    ]
    return problems


def _generate_chain_causal() -> list[tuple[list[str], str, list[str]]]:
    """D3: Two-step chains. Must follow A→B, B→C."""
    problems = [
        (["cloud", "causes", "rain", "rain", "causes"], "wet",
         ["dry", "hot", "bright", "clear"]),
        (["rain", "is", "water", "water", "causes"], "wet",
         ["dry", "hot", "cold", "hard"]),
        (["seed", "causes", "plant", "plant", "causes"], "grow",
         ["shrink", "burn", "freeze", "break"]),
        (["study", "causes", "learn", "learn", "causes"], "know",
         ["forget", "sleep", "break", "fall"]),
        (["fire", "causes", "hot", "hot", "causes"], "burn",
         ["freeze", "cold", "wet", "dark"]),
        (["storm", "causes", "rain", "rain", "causes"], "wet",
         ["dry", "hot", "bright", "calm"]),
        (["cold", "causes", "freeze", "freeze", "causes"], "ice",
         ["fire", "warm", "liquid", "steam"]),
        (["sun", "causes", "light", "light", "causes"], "grow",
         ["shrink", "dark", "cold", "fall"]),
        (["eat", "causes", "energy", "energy", "causes"], "strong",
         ["weak", "tired", "cold", "empty"]),
        (["practice", "causes", "improve", "improve", "causes"], "strong",
         ["weak", "cold", "dark", "empty"]),
    ]
    return problems


def _generate_conditionals() -> list[tuple[list[str], str, list[str]]]:
    """D4: Full conditional statements (modus ponens + tollens)."""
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

    tollens = [
        (["if", "it", "rains", "then", "ground", "is", "wet",
          "ground", "is", "not", "wet"], "clear",
         ["raining", "wet", "stormy", "flooding"]),
        (["if", "sun", "shines", "then", "warm",
          "it", "is", "not", "warm"], "cloudy",
         ["shining", "sunny", "bright", "hot"]),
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

        context = ["answer", "is", "one", "of"] + subset
        for e in eliminated:
            context.extend(["not", e])
        context.append("answer")

        distractors = eliminated
        problems.append((context, target, distractors))

    return problems


class LogicPuzzleEnv(ControlEnv):
    """
    Deductive reasoning via control tokens.

    Each round: premises in context → retrieve → optionState → pick conclusion.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _rebuild_problems(self):
        if self.difficulty <= 1:
            # D1: Simple cause→effect association
            self.problems = _generate_simple_association()
        elif self.difficulty <= 2:
            # D2: One-step if-then
            self.problems = (_generate_simple_association()
                             + _generate_one_step_causal())
        elif self.difficulty <= 3:
            # D3: Two-step chains
            self.problems = (_generate_simple_association()
                             + _generate_one_step_causal()
                             + _generate_chain_causal())
        elif self.difficulty <= 4:
            # D4: Full conditional statements
            self.problems = (_generate_one_step_causal()
                             + _generate_chain_causal()
                             + _generate_conditionals())
        elif self.difficulty <= 5:
            # D5: + syllogisms
            self.problems = (_generate_chain_causal()
                             + _generate_conditionals()
                             + _generate_syllogisms())
            logiqa = _load_logiqa()
            self.problems.extend(logiqa.get("easy", []))
        else:
            # D6+: all procedural + LogiQA
            self.problems = (_generate_conditionals()
                             + _generate_syllogisms()
                             + _generate_ordering()
                             + _generate_set_problems())
            logiqa = _load_logiqa()
            self.problems.extend(logiqa.get("easy", []))
            self.problems.extend(logiqa.get("medium", []))

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._rebuild_problems()
        self._new_question()

    def _new_question(self):
        context, correct, distractors = random.choice(self.problems)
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
                self._answer_options.append(f"wrong{i}")

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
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
