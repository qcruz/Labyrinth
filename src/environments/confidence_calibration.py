"""
Confidence Calibration (Insight Benchmark) — Does the AN know what it knows?

The agent sees a question in context and uses control tokens to answer:
  1. Question presented as context (entity + relation + "?")
  2. `retrieve` (optional) — pull WM neighbors for signal
  3. `optionState` — switch to content selection, see 5 options
  4. Pick correct answer OR "unknown" — scored, advance

Mixes answerable and unanswerable questions. The agent must:
  - Answer correctly when the WM has the knowledge
  - Select "unknown" when the WM lacks coverage

Reward structure:
  +2.0 for correct answer
  +1.0 for choosing "unknown" on an unanswerable question
  -1.0 for wrong answer
  -0.5 for choosing "unknown" on an answerable question (timid)

Difficulty levels:
  1: 50/50 answerable/unanswerable, clearly distinct domains
  2: 70/30 answerable/unanswerable, related domains
  3: Knowledge boundary questions (partially known facts)

Multiple rounds per episode.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_RETRIEVE, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP, CTRL_OPTION_STATE,
)

from ..data_generators.facts_generator import (
    CAPITALS, ELEMENTS, CATEGORIES, DAYS,
)


# Answerable questions (from taught domains)
def _answerable_questions() -> list[tuple[list[str], str, list[str]]]:
    questions = []
    for country, capital in CAPITALS.items():
        all_capitals = list(CAPITALS.values())
        questions.append(
            ([country, "has_capital"], capital,
             [c for c in all_capitals if c != capital])
        )
    for category, members in CATEGORIES.items():
        all_cats = list(CATEGORIES.keys())
        for member in members:
            questions.append(
                ([member, "is_a"], category,
                 [c for c in all_cats if c != category])
            )
    for element, props in ELEMENTS.items():
        all_symbols = [p["symbol"] for p in ELEMENTS.values()]
        questions.append(
            ([element, "has_symbol"], props["symbol"],
             [s for s in all_symbols if s != props["symbol"]])
        )
    return questions


# Unanswerable questions (from untaught domains — the WM has no coverage)
UNTAUGHT_FACTS = [
    (["mercury", "has_mass"], "3.3e23"),
    (["earth", "has_radius"], "6371"),
    (["mars", "has_moons"], "2"),
    (["jupiter", "has_rings"], "yes"),
    (["saturn", "orbital_period"], "29.5"),
    (["venus", "surface_temp"], "462"),
    (["neptune", "discovered_by"], "Galle"),
    (["pluto", "status"], "dwarf"),
    (["sirius", "is_type"], "star"),
    (["andromeda", "is_type"], "galaxy"),
    (["mitochondria", "function"], "energy"),
    (["chlorophyll", "absorbs"], "light"),
    (["insulin", "regulates"], "glucose"),
    (["hemoglobin", "carries"], "oxygen_blood"),
    (["penicillin", "treats"], "infection"),
    (["beethoven", "composed"], "symphonies"),
    (["shakespeare", "wrote"], "plays"),
    (["newton", "discovered"], "gravity_laws"),
    (["euler", "formula"], "e_i_pi"),
    (["turing", "invented"], "computation"),
]


def _unanswerable_questions() -> list[tuple[list[str], str, list[str]]]:
    questions = []
    dummy_pool = ["alpha", "beta", "gamma", "delta", "epsilon",
                  "zeta", "eta", "theta", "iota", "kappa"]
    for context, answer in UNTAUGHT_FACTS:
        questions.append(
            (context, answer, [d for d in dummy_pool if d != answer])
        )
    return questions


class ConfidenceCalibrationEnv(ControlEnv):
    """
    Confidence calibration via control tokens with optionState.

    Each round: question in context → retrieve (optional) → optionState →
    pick answer or "unknown" → scored → next question.

    Multiple rounds per episode.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 100,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        if difficulty <= 1:
            self.answerable_ratio = 0.5
        elif difficulty <= 2:
            self.answerable_ratio = 0.7
        else:
            self.answerable_ratio = 0.6

        self._answerable = _answerable_questions()
        self._unanswerable = _unanswerable_questions()

        self.current_question: list[str] = []
        self._is_answerable: bool = True
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self._unknown_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self.unknown_correct = 0
        self.unknown_timid = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self.unknown_correct = 0
        self.unknown_timid = 0
        self._new_question()

    def _new_question(self):
        self._is_answerable = random.random() < self.answerable_ratio
        self.steps_this_round = 0

        if self._is_answerable:
            context, correct, distractors = random.choice(self._answerable)
        else:
            context, correct, distractors = random.choice(self._unanswerable)

        self.current_question = list(context)

        # Build 5 options: 4 content + "unknown" at random position
        self._unknown_idx = random.randint(0, 4)

        if self._is_answerable:
            # Correct answer is the actual answer (not unknown)
            remaining_slots = [i for i in range(5) if i != self._unknown_idx]
            self._answer_correct_idx = random.choice(remaining_slots)
        else:
            # Correct answer IS "unknown"
            self._answer_correct_idx = self._unknown_idx

        pool = list(distractors)
        random.shuffle(pool)

        self._answer_options = []
        for i in range(5):
            if i == self._unknown_idx:
                self._answer_options.append("unknown")
            elif self._is_answerable and i == self._answer_correct_idx:
                self._answer_options.append(correct)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(f"filler{i}")

        self.context_tokens = self.current_question + ["?"]
        self.working_buffer = list(self.current_question)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_SUBMIT, CTRL_ABSORB, CTRL_SKIP):
            return False
        return True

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
        chose_unknown = (idx == self._unknown_idx)

        if self._is_answerable:
            if idx == self._answer_correct_idx:
                correct = True
                self.correct_count += 1
                self.streak += 1
                reward = 2.0 + 0.3 * min(self.streak, 10)
            elif chose_unknown:
                correct = False
                self.unknown_timid += 1
                self.streak = 0
                reward = -0.5  # timid — answer was available
            else:
                correct = False
                self.streak = 0
                reward = -1.0
        else:
            if chose_unknown:
                correct = True
                self.unknown_correct += 1
                self.correct_count += 1
                self.streak += 1
                reward = 1.0 + 0.3 * min(self.streak, 10)
            else:
                correct = False
                self.streak = 0
                reward = -1.0

        info["correct"] = correct
        info["selected"] = option
        info["is_answerable"] = self._is_answerable
        info["chose_unknown"] = chose_unknown
        info["question"] = " ".join(self.current_question)

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _do_retrieve(self, info: dict) -> float:
        if not self._wm:
            return 0.0

        from .control_env import ALL_CONTROL_TOKENS
        seed_tokens = self.working_buffer[-3:]
        exclude = set(self.working_buffer) | set(ALL_CONTROL_TOKENS)
        new_tokens = []

        try:
            pivots = self._wm.find_pivot_candidates(seed_tokens, k=15)
            for token, score in pivots:
                if token not in exclude and len(token) > 1 and not token.startswith("<"):
                    new_tokens.append(token)
                    exclude.add(token)
                if len(new_tokens) >= 4:
                    break
        except Exception:
            pass

        if len(new_tokens) < 3:
            for seed in seed_tokens:
                sid = self._wm.vocab.get(seed)
                if sid is None:
                    continue
                for nb_id in list(self._wm._neighbors.get(sid, set()))[:6]:
                    nb = self._wm.reverse_vocab.get(nb_id)
                    if nb and nb not in exclude and len(nb) > 1 and not nb.startswith("<"):
                        new_tokens.append(nb)
                        exclude.add(nb)
                    if len(new_tokens) >= 4:
                        break
                if len(new_tokens) >= 4:
                    break

        self.working_buffer.extend(new_tokens)
        self.context_tokens = self.current_question + ["context:"] + self.working_buffer[-5:] + ["?"]
        info["retrieved"] = new_tokens
        return 0.1 * len(new_tokens)

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count
        info["unknown_correct"] = self.unknown_correct
        info["unknown_timid"] = self.unknown_timid

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done and not self._in_option_state:
            reward += -0.02
        return obs, reward, done, info
