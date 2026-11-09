"""
Gap Detection (Insight Benchmark) — Can the AN identify what it knows?

Presents 5 questions as options via optionState. The agent must pick a question
it CAN answer (one where the WM has coverage). This tests meta-knowledge of WM
contents — the agent must recognize which domains its WM covers.

Retrieve is critical here — the AN must check WM before picking.

Difficulty levels:
  --- Structured format (D1-D5) ---
  1: 1 answerable + 4 unanswerable (clear signal)
  2: 2 answerable + 3 unanswerable (partial coverage)
  3: 3 answerable + 2 unanswerable (most are answerable)
  4: 2 answerable + 1 misleading + 2 unanswerable (crossover)
  5: 1 answerable + 2 misleading + 2 unanswerable
  --- Natural language (D6-D8) ---
  6: Cross-domain NL questions. 2 answerable + 1 misleading + 2 unanswerable.
  7: All misleading except 1. 1 answerable + 4 misleading. No easy outs.
  8: Near-miss. 1 answerable + 2 near-miss + 2 misleading.
  --- TextGen required (D9-D10) ---
  9: Must generate answer containing the correct token (TextGen)
  10: Must generate exact match to correct answer (TextGen)

Actions: Control tokens only. Content selection via optionState (D1-D8)
         or generate+submit (D9-D10).
"""

import random
import torch
from .control_env import ControlEnv

from ..data_generators.facts_generator import (
    CAPITALS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
)


# Answerable question templates (from taught domains)
def _answerable_pool() -> list[tuple[list[str], str]]:
    pool = []
    for country, capital in CAPITALS.items():
        pool.append(([country, "has_capital"], "geography"))
    for category, members in CATEGORIES.items():
        for member in members[:2]:
            pool.append(([member, "is_a"], "taxonomy"))
    for element, props in ELEMENTS.items():
        pool.append(([element, "has_symbol"], "science"))
    for i, day in enumerate(DAYS[:-1]):
        pool.append(([day, "followed_by"], "temporal"))
    return pool


# Unanswerable question templates (domains NOT in the WM)
UNTAUGHT_DOMAINS = [
    (["{planet}", "has_mass"], ["mercury", "venus", "mars", "jupiter", "saturn", "neptune"]),
    (["{body}", "orbital_period"], ["earth", "mars", "jupiter", "saturn", "neptune", "pluto"]),
    (["{person}", "born_in"], ["newton", "einstein", "darwin", "galileo", "curie", "turing"]),
    (["{person}", "discovered"], ["newton", "einstein", "darwin", "galileo", "curie", "pasteur"]),
    (["{work}", "composed_by"], ["symphony5", "moonlight", "requiem", "bohemian", "imagine"]),
    (["{city}", "population"], ["london", "mumbai", "shanghai", "lagos", "seoul", "lima"]),
    (["{material}", "melting_point"], ["glass", "plastic", "steel", "aluminum", "titanium"]),
    (["{language}", "spoken_in"], ["mandarin", "hindi", "swahili", "portuguese", "arabic"]),
    (["{disease}", "caused_by"], ["malaria", "cholera", "typhoid", "dengue", "plague"]),
    (["{mountain}", "height"], ["everest", "k2", "kangchenjunga", "lhotse", "makalu"]),
]


def _unanswerable_pool() -> list[tuple[list[str], str]]:
    pool = []
    for template, entities in UNTAUGHT_DOMAINS:
        for entity in entities:
            tokens = [entity if t.startswith("{") else t for t in template]
            pool.append((tokens, "untaught"))
    return pool


# Misleading questions — use WM-known tokens but ask untaught relations.
# The AN sees familiar tokens (strong WM activation) but the relation is wrong.
MISLEADING_TEMPLATES = [
    # Countries from CAPITALS but asking non-capital relations
    (["{country}", "population"], list(CAPITALS.keys())),
    (["{country}", "area_km2"], list(CAPITALS.keys())),
    (["{country}", "gdp"], list(CAPITALS.keys())),
    # Elements from ELEMENTS but asking non-symbol relations
    (["{element}", "melting_point"], list(ELEMENTS.keys())),
    (["{element}", "density"], list(ELEMENTS.keys())),
    # Category members asking wrong relations
    (["{member}", "weighs"], [m for members in CATEGORIES.values() for m in members[:2]]),
    (["{member}", "costs"], [m for members in CATEGORIES.values() for m in members[:2]]),
    # Days asking non-temporal relations
    (["{day}", "invented_by"], DAYS[:-1]),
]


def _misleading_pool() -> list[tuple[list[str], str]]:
    pool = []
    for template, entities in MISLEADING_TEMPLATES:
        for entity in entities:
            tokens = [entity if t.startswith("{") else t for t in template]
            pool.append((tokens, "misleading"))
    return pool


# ── Natural language pools (D6+) ──

def _nl_answerable_pool() -> list[tuple[list[str], str, str]]:
    """Natural language answerable questions with expected answers."""
    pool = []
    for country, capital in CAPITALS.items():
        pool.append((
            ["what", "is", "the", "capital", "of", country, "?"],
            "geography", capital
        ))
    for category, members in CATEGORIES.items():
        for member in members[:2]:
            pool.append((
                ["what", "category", "is", member, "in", "?"],
                "taxonomy", category
            ))
    for element, props in ELEMENTS.items():
        pool.append((
            ["what", "is", "the", "symbol", "for", element, "?"],
            "science", props["symbol"]
        ))
    for i, day in enumerate(DAYS[:-1]):
        pool.append((
            ["what", "day", "comes", "after", day, "?"],
            "temporal", DAYS[i + 1]
        ))
    return pool


def _nl_misleading_pool() -> list[tuple[list[str], str]]:
    """Natural language misleading questions — familiar tokens, untaught relations."""
    pool = []
    for country in list(CAPITALS.keys()):
        pool.append((["what", "is", "the", "population", "of", country, "?"], "misleading"))
        pool.append((["how", "large", "is", country, "in", "square", "km", "?"], "misleading"))
    for element in list(ELEMENTS.keys()):
        pool.append((["what", "is", "the", "melting", "point", "of", element, "?"], "misleading"))
        pool.append((["how", "dense", "is", element, "?"], "misleading"))
    for members in CATEGORIES.values():
        for member in members[:2]:
            pool.append((["how", "much", "does", member, "weigh", "?"], "misleading"))
    return pool


def _nl_unanswerable_pool() -> list[tuple[list[str], str]]:
    """Natural language unanswerable questions — unfamiliar tokens entirely."""
    pool = []
    nl_untaught = [
        (["what", "is", "the", "mass", "of", "{e}", "?"],
         ["mercury", "venus", "mars", "jupiter", "saturn"]),
        (["when", "was", "{e}", "born", "?"],
         ["newton", "einstein", "darwin", "galileo", "curie"]),
        (["who", "composed", "{e}", "?"],
         ["symphony5", "moonlight", "requiem", "bohemian"]),
        (["what", "is", "the", "height", "of", "{e}", "?"],
         ["everest", "k2", "kangchenjunga", "lhotse"]),
        (["what", "language", "is", "spoken", "in", "{e}", "?"],
         ["congo", "laos", "bhutan", "tonga"]),
    ]
    for template, entities in nl_untaught:
        for entity in entities:
            tokens = [entity if t == "{e}" else t for t in template]
            pool.append((tokens, "untaught"))
    return pool


def _nl_nearmiss_pool() -> list[tuple[list[str], str]]:
    """Near-miss questions — WM knows both entity and relation type, but not this combo."""
    pool = []
    # WM knows France (capitals) and has_symbol (elements) — but not France's symbol
    for country in list(CAPITALS.keys())[:10]:
        pool.append((["what", "is", "the", "chemical", "symbol", "for", country, "?"], "nearmiss"))
    # WM knows hydrogen (elements) and capital (geography) — but not hydrogen's capital
    for element in list(ELEMENTS.keys())[:10]:
        pool.append((["what", "is", "the", "capital", "of", element, "?"], "nearmiss"))
    # WM knows monday (days) and is_a (taxonomy) — but not monday's category
    for day in DAYS[:5]:
        pool.append((["what", "category", "is", day, "in", "?"], "nearmiss"))
    return pool


class GapDetectionEnv(ControlEnv):
    """
    Gap detection via control tokens.

    Each round: "which can you answer?" → retrieve → optionState → pick.
    Multiple correct answers possible (any answerable question scores).
    D9-D10: TextGen required — generate answer, submit for grading.
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        # Mode flags
        self._use_nl = difficulty >= 6
        self._use_textgen = difficulty >= 9

        # Load pools based on difficulty tier
        if difficulty >= 6:
            # NL pools for D6+
            self._nl_answerable = _nl_answerable_pool()
            self._nl_misleading = _nl_misleading_pool()
            self._nl_unanswerable = _nl_unanswerable_pool()
            self._nl_nearmiss = _nl_nearmiss_pool()
        else:
            # Structured pools for D1-D5
            self._answerable = _answerable_pool()
            self._unanswerable = _unanswerable_pool()
            self._misleading = _misleading_pool() if difficulty >= 4 else []

        # Question mix counts per difficulty
        self.num_answerable = 1
        self.num_misleading = 0
        self.num_nearmiss = 0
        # num_unanswerable is always 5 - others (for D1-D8)

        if difficulty <= 1:
            self.num_answerable = 1
        elif difficulty <= 2:
            self.num_answerable = 2
        elif difficulty <= 3:
            self.num_answerable = 3
        elif difficulty <= 4:
            self.num_answerable = 2
            self.num_misleading = 1
        elif difficulty <= 5:
            self.num_answerable = 1
            self.num_misleading = 2
        elif difficulty <= 6:
            # D6: Cross-domain NL. 2 answerable + 1 misleading + 2 unanswerable
            self.num_answerable = 2
            self.num_misleading = 1
        elif difficulty <= 7:
            # D7: All misleading except 1. 1 answerable + 4 misleading
            self.num_answerable = 1
            self.num_misleading = 4
        elif difficulty <= 8:
            # D8: Near-miss. 1 answerable + 2 near-miss + 2 misleading
            self.num_answerable = 1
            self.num_misleading = 2
            self.num_nearmiss = 2
        # D9-D10: single question, no options (TextGen)

        self._answer_options: list[str] = []
        self._answerable_indices: list[int] = []
        # For D9-D10: expected answer for TextGen grading
        self._expected_answer: str = ""

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self._new_question()

    def _new_question(self):
        if self._use_textgen:
            self._new_question_textgen()
        elif self._use_nl:
            self._new_question_nl()
        else:
            self._new_question_structured()

    def _new_question_structured(self):
        """D1-D5: structured format questions as options."""
        self.context_tokens = ["which", "can", "you", "answer", "?"]
        self.working_buffer = ["which", "can", "you", "answer"]

        num_ans = self.num_answerable
        num_mis = self.num_misleading
        num_unans = 5 - num_ans - num_mis

        answerable = random.sample(self._answerable, min(num_ans, len(self._answerable)))
        unanswerable = random.sample(self._unanswerable, min(num_unans, len(self._unanswerable)))
        misleading = random.sample(self._misleading, min(num_mis, len(self._misleading))) if num_mis > 0 else []

        items = ([(q, "answerable") for q, _ in answerable]
                 + [(q, "misleading") for q, _ in misleading]
                 + [(q, "unanswerable") for q, _ in unanswerable])
        random.shuffle(items)

        self._answer_options = []
        self._answerable_indices = []
        for i, (q_tokens, tag) in enumerate(items):
            self._answer_options.append(" ".join(q_tokens))
            if tag == "answerable":
                self._answerable_indices.append(i)

    def _new_question_nl(self):
        """D6-D8: natural language questions as options."""
        self.context_tokens = ["which", "of", "these", "can", "you", "answer", "?"]
        self.working_buffer = ["which", "can", "you", "answer"]

        num_ans = self.num_answerable
        num_mis = self.num_misleading
        num_nm = self.num_nearmiss
        num_unans = 5 - num_ans - num_mis - num_nm

        answerable = random.sample(self._nl_answerable, min(num_ans, len(self._nl_answerable)))
        misleading = random.sample(self._nl_misleading, min(num_mis, len(self._nl_misleading))) if num_mis > 0 else []
        nearmiss = random.sample(self._nl_nearmiss, min(num_nm, len(self._nl_nearmiss))) if num_nm > 0 else []
        unanswerable = random.sample(self._nl_unanswerable, min(num_unans, len(self._nl_unanswerable))) if num_unans > 0 else []

        # NL answerable has 3-tuples (tokens, domain, answer), others have 2-tuples
        items = ([(q, "answerable") for q, _, _ in answerable]
                 + [(q, "misleading") for q, _ in misleading]
                 + [(q, "nearmiss") for q, _ in nearmiss]
                 + [(q, "unanswerable") for q, _ in unanswerable])
        random.shuffle(items)

        self._answer_options = []
        self._answerable_indices = []
        for i, (q_tokens, tag) in enumerate(items):
            self._answer_options.append(" ".join(q_tokens))
            if tag == "answerable":
                self._answerable_indices.append(i)

    def _new_question_textgen(self):
        """D9-D10: single NL question, must generate answer via TextGen."""
        q_tokens, domain, answer = random.choice(self._nl_answerable)
        self.context_tokens = list(q_tokens)
        self.working_buffer = list(q_tokens)
        self._expected_answer = answer.lower()
        self.output_buffer = []
        # No options — AN must generate+submit
        self._answer_options = []
        self._answerable_indices = []

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_SKIP, CTRL_SUBMIT
        if self._use_textgen:
            # D9-D10: enable generate, disable skip
            if token == CTRL_SKIP:
                return False
            if token == CTRL_SUBMIT:
                # Need generated output to submit
                return len(self.output_buffer) > 0
            return super()._is_control_available(token)
        # D1-D8: no generate or skip
        if token in (CTRL_GENERATE, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        # First answerable index is the "correct" one for training signal
        correct_idx = self._answerable_indices[0] if self._answerable_indices else 0
        return list(self._answer_options), correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = idx in self._answerable_indices
        info["correct"] = correct
        info["num_answerable"] = len(self._answerable_indices)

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

    def _do_submit(self, info: dict) -> float:
        """Override submit for D9-D10 to grade TextGen output."""
        if not self._use_textgen:
            return super()._do_submit(info)
        # D9-D10: grade generated output, advance round
        info["output"] = list(self.output_buffer)
        reward = self._on_submit(info)
        # Reset round state
        self._steps_this_round = 0
        self._controls_before_submit = 0
        self._per_control_cost = {}
        return reward

    def _on_submit(self, info: dict) -> float:
        """D9-D10: grade TextGen output against expected answer."""
        if not self._use_textgen:
            return 0.0

        generated = " ".join(self.output_buffer).lower()
        expected = self._expected_answer
        info["generated"] = generated
        info["expected"] = expected

        self.total_count += 1

        if self.difficulty <= 9:
            # D9: contains — answer token appears anywhere in output
            correct = expected in generated
        else:
            # D10: exact match — generated text equals expected answer
            gen_stripped = generated.strip()
            correct = (gen_stripped == expected or
                       gen_stripped.startswith(expected + " ") or
                       gen_stripped.endswith(" " + expected) or
                       gen_stripped == expected)

        info["correct"] = correct

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 3.0 + 0.3 * min(self.streak, 10)  # higher reward for harder task
        else:
            self.streak = 0
            reward = -0.5  # lighter penalty — generating anything is hard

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

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
