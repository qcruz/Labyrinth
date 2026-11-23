"""
Category Membership — "Which of these is a [category]?" via control tokens.

The agent sees a category name in context and uses control tokens to identify
which option belongs to that category:
  1. Category + relation presented as context
  2. `retrieve` (optional) — pull WM neighbors for signal
  3. `optionState` — switch to content selection, see 5 candidates
  4. Pick correct member — scored, advance to next question

D1-D8: Multiple choice (structured or natural language).
D9: TextGen generate mode — natural language question, AN must generate answer.
D10: Precise TextGen match required.

Multiple rounds per episode.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

# Natural language question templates for D6+ (keyed by relation type)
_CAT_NL_TEMPLATES = {
    "includes": [
        "name something in the category {entity}",
        "give an example of {entity}",
        "what is a type of {entity}",
        "name a {entity}",
    ],
    "contains": [
        "name a country in {entity}",
        "which country is in {entity}",
        "give an example of a country in {entity}",
    ],
}

from ..data_generators.facts_generator import (
    CATEGORIES, CONTINENTS, ELEMENTS, CAPITALS,
)


def _build_identity_questions() -> list[tuple[list[str], str, list[str]]]:
    """D1: context-echo membership — answer appears in context.

    'apple fruit ?' → apple (distractor: hydrogen)
    The correct answer is literally in the context, so the scoring AN
    just needs to match a context token — same pattern as Equiv identity.
    """
    questions = []

    # Collect distant distractor pools
    all_animal = []
    for cat in ("mammal", "bird", "fish", "reptile", "insect"):
        all_animal.extend(CATEGORIES.get(cat, []))
    all_elements = list(ELEMENTS.keys())
    all_countries = list(CAPITALS.keys())

    # Animals/plants get element distractors, elements get animal distractors
    distant_pools = {
        "mammal": all_elements, "bird": all_elements, "fish": all_elements,
        "reptile": all_elements, "insect": all_elements,
        "fruit": all_elements, "vegetable": all_elements,
    }

    for category, members in CATEGORIES.items():
        pool = distant_pools.get(category, all_elements)
        for member in members:
            distractors = [d for d in pool if d != member]
            # Context includes the member so AN can echo-match
            questions.append(([member, category, "?"], member, distractors))

    # Continents
    for continent, countries in CONTINENTS.items():
        for country in countries:
            distractors = [d for d in all_elements if d != country]
            questions.append(([country, continent, "?"], country, distractors))

    # Element states
    state_groups: dict[str, list[str]] = {}
    for elem, props in ELEMENTS.items():
        state_groups.setdefault(props["state"], []).append(elem)
    for state, elems in state_groups.items():
        for elem in elems:
            distractors = [d for d in all_animal if d != elem]
            questions.append(([elem, state, "?"], elem, distractors))

    return questions


def _build_membership_questions() -> list[tuple[list[str], str, list[str]]]:
    """D2+: membership questions with same-domain distractors."""
    questions = []

    all_members = []
    for members in CATEGORIES.values():
        all_members.extend(members)

    for category, members in CATEGORIES.items():
        for member in members:
            distractors = [m for m in all_members if m not in members]
            questions.append(
                ([category, "includes"], member, distractors)
            )

    all_countries = list(CAPITALS.keys())
    for continent, countries in CONTINENTS.items():
        for country in countries:
            distractors = [c for c in all_countries if c not in countries]
            questions.append(
                ([continent, "contains"], country, distractors)
            )

    state_groups: dict[str, list[str]] = {}
    for elem, props in ELEMENTS.items():
        state_groups.setdefault(props["state"], []).append(elem)

    all_elements = list(ELEMENTS.keys())
    for state, elems in state_groups.items():
        for elem in elems:
            distractors = [e for e in all_elements if e not in elems]
            questions.append(
                ([state, "includes"], elem, distractors)
            )

    return questions


class CategoryMembershipEnv(ControlEnv):
    """
    Category membership via control tokens with optionState.

    Each round: category in context → retrieve (optional) → optionState →
    pick member → scored → next question.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        # D9+: generate mode — TextGen produces answer
        self.generate_mode = difficulty >= 9

        if difficulty <= 1:
            # D1: direct membership with distant distractors
            self.questions = _build_identity_questions()
        elif difficulty <= 2:
            # D2: same-domain distractors, basic categories only
            all_questions = _build_membership_questions()
            categories = set(CATEGORIES.keys())
            self.questions = [q for q in all_questions
                              if q[0][0] in categories]
        elif difficulty <= 3:
            # D3: all membership types (includes, contains)
            self.questions = _build_membership_questions()
        else:
            # D4+: all questions
            self.questions = _build_membership_questions()

        # For generate mode, build valid answers set per category
        # (any member of the category is correct, not just the one drawn)
        self._valid_answers: dict[str, set[str]] = {}
        for ctx, correct, distractors in _build_membership_questions():
            cat = ctx[0]
            if cat not in self._valid_answers:
                self._valid_answers[cat] = set()
            self._valid_answers[cat].add(correct.lower())

        self.current_question: list[str] = []
        self.correct_answer: str = ""
        self._relation: str = ""
        self._category: str = ""
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        context, correct, distractors = random.choice(self.questions)
        self.current_question = list(context)
        self.correct_answer = correct
        self._relation = context[1] if len(context) > 1 else ""
        self._category = context[0]
        self.steps_this_round = 0

        # D6+: natural language question format
        if self.difficulty >= 6 and self._relation in _CAT_NL_TEMPLATES:
            templates = _CAT_NL_TEMPLATES[self._relation]
            nl = random.choice(templates).format(entity=context[0])
            self.context_tokens = nl.split()
        else:
            self.context_tokens = self.current_question + ["?"]

        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

        if self.generate_mode:
            self._answer_options = []
            self._answer_correct_idx = 0
        else:
            self._answer_correct_idx = random.randint(0, 4)
            pool = list(distractors)
            random.shuffle(pool)
            self._answer_options = []
            for i in range(5):
                if i == self._answer_correct_idx:
                    self._answer_options.append(correct)
                elif pool:
                    self._answer_options.append(pool.pop())
                else:
                    self._answer_options.append(f"unknown{i}")

    def _get_correct_idx(self) -> int:
        for i, opt in enumerate(self.options):
            if len(self.working_buffer) <= len(self.current_question) and opt == CTRL_RETRIEVE:
                return i
            if opt == CTRL_OPTION_STATE:
                return i
        return 0

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self.correct_answer
        info["question"] = " ".join(self.current_question)

        if correct:
            self.streak += 1
            self.correct_count += 1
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

    def _on_submit(self, info):
        """Score TextGen output in generate mode."""
        if not self.generate_mode:
            return super()._on_submit(info)

        self.total_count += 1
        generated = [t.lower() for t in self.output_buffer]
        gen_text = " ".join(generated)

        # Any valid member of the category counts as correct
        valid = self._valid_answers.get(self._category, {self.correct_answer.lower()})

        if self.difficulty >= 10:
            # D10: exact match — generated must be exactly one valid answer
            correct = gen_text in valid
        else:
            # D9: any valid answer contained in output
            correct = any(v in gen_text for v in valid)

        info["correct"] = correct
        info["generated"] = self.output_buffer
        info["expected"] = self.correct_answer
        info["question"] = " ".join(self.context_tokens)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 3.0
        else:
            self.streak = 0
            reward = -0.5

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
        info["generate_mode"] = self.generate_mode

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
