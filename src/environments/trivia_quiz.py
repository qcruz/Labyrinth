"""
Trivia Quiz — General knowledge multiple choice (ControlEnv version)

Built-in question pools across geography, science, history, and culture.
Can also load external JSON question sets (ARC, MMLU format).

Difficulty:
  1: geography + science (2 options)
  2: + history (3 options)
  3: + culture (4 options)
  4+: all categories (5 options)
"""

import json
import random
from .control_env import ControlEnv


# ── Built-in question pools ──

GEOGRAPHY_QUESTIONS = [
    (["What", "is", "the", "largest", "continent"], "Asia",
     ["Africa", "Europe", "North_America", "Antarctica"]),
    (["What", "ocean", "is", "the", "deepest"], "Pacific",
     ["Atlantic", "Indian", "Arctic", "Southern"]),
    (["What", "is", "the", "longest", "river"], "Nile",
     ["Amazon", "Mississippi", "Yangtze", "Danube"]),
    (["What", "is", "the", "smallest", "country"], "Vatican_City",
     ["Monaco", "Nauru", "San_Marino", "Liechtenstein"]),
    (["What", "desert", "is", "the", "largest"], "Sahara",
     ["Gobi", "Arabian", "Kalahari", "Antarctic"]),
    (["What", "mountain", "is", "the", "tallest"], "Everest",
     ["K2", "Kangchenjunga", "Denali", "Kilimanjaro"]),
    (["What", "lake", "is", "the", "deepest"], "Baikal",
     ["Tanganyika", "Caspian", "Superior", "Victoria"]),
    (["What", "country", "has", "most", "people"], "China",
     ["India", "USA", "Indonesia", "Brazil"]),
    (["What", "island", "is", "the", "largest"], "Greenland",
     ["Borneo", "Madagascar", "New_Guinea", "Sumatra"]),
    (["What", "waterfall", "is", "the", "tallest"], "Angel_Falls",
     ["Niagara", "Victoria", "Iguazu", "Yosemite"]),
]

SCIENCE_QUESTIONS = [
    (["What", "planet", "has", "most", "moons"], "Saturn",
     ["Jupiter", "Uranus", "Neptune", "Mars"]),
    (["What", "gas", "do", "plants", "absorb"], "carbon_dioxide",
     ["oxygen", "nitrogen", "hydrogen", "helium"]),
    (["What", "is", "the", "hardest", "natural", "substance"], "diamond",
     ["steel", "titanium", "quartz", "sapphire"]),
    (["How", "many", "chromosomes", "do", "humans", "have"], "46",
     ["23", "48", "44", "42"]),
    (["What", "organ", "pumps", "blood"], "heart",
     ["lungs", "liver", "brain", "kidney"]),
    (["What", "force", "keeps", "planets", "in", "orbit"], "gravity",
     ["magnetism", "friction", "inertia", "pressure"]),
    (["What", "is", "the", "most", "abundant", "element", "in", "universe"], "hydrogen",
     ["helium", "oxygen", "carbon", "nitrogen"]),
    (["How", "many", "teeth", "does", "adult", "human", "have"], "32",
     ["28", "30", "36", "34"]),
]

HISTORY_QUESTIONS = [
    (["What", "year", "did", "World", "War", "II", "end"], "1945",
     ["1944", "1946", "1943", "1947"]),
    (["Who", "was", "the", "first", "president", "of", "USA"], "Washington",
     ["Adams", "Jefferson", "Lincoln", "Franklin"]),
    (["What", "ancient", "wonder", "is", "in", "Egypt"], "pyramids",
     ["lighthouse", "colossus", "temple", "gardens"]),
    (["What", "year", "did", "humans", "land", "on", "moon"], "1969",
     ["1968", "1970", "1971", "1967"]),
    (["What", "empire", "built", "the", "Colosseum"], "Roman",
     ["Greek", "Persian", "Ottoman", "Byzantine"]),
    (["Who", "invented", "the", "telephone"], "Bell",
     ["Edison", "Tesla", "Marconi", "Morse"]),
    (["What", "ship", "sank", "in", "1912"], "Titanic",
     ["Lusitania", "Britannic", "Olympic", "Bismarck"]),
    (["What", "wall", "divided", "Berlin"], "Berlin_Wall",
     ["Great_Wall", "Hadrian", "Iron_Curtain", "Western_Wall"]),
]

CULTURE_QUESTIONS = [
    (["What", "instrument", "has", "88", "keys"], "piano",
     ["guitar", "violin", "organ", "harp"]),
    (["What", "sport", "uses", "a", "shuttlecock"], "badminton",
     ["tennis", "squash", "volleyball", "cricket"]),
    (["How", "many", "players", "on", "a", "soccer", "team"], "11",
     ["9", "10", "12", "13"]),
    (["What", "language", "has", "the", "most", "native", "speakers"], "Mandarin",
     ["English", "Spanish", "Hindi", "Arabic"]),
    (["What", "is", "the", "largest", "land", "animal"], "elephant",
     ["giraffe", "hippo", "rhino", "whale"]),
    (["How", "many", "colors", "in", "a", "rainbow"], "7",
     ["5", "6", "8", "9"]),
    (["What", "unit", "measures", "electrical", "resistance"], "ohm",
     ["volt", "watt", "ampere", "farad"]),
    (["What", "is", "the", "currency", "of", "Japan"], "yen",
     ["yuan", "won", "baht", "rupee"]),
]


class TriviaQuizEnv(ControlEnv):
    """General knowledge quiz with built-in question pools."""

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 6,
                 external_questions: list | None = None):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = difficulty
        self.max_rounds = max_rounds

        if external_questions:
            self._questions = external_questions
        else:
            self._questions = list(GEOGRAPHY_QUESTIONS + SCIENCE_QUESTIONS)
            if difficulty >= 2:
                self._questions += HISTORY_QUESTIONS
            if difficulty >= 3:
                self._questions += CULTURE_QUESTIONS

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0
        self.correct_answer: str = ""
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        context_tokens, correct, distractors = random.choice(self._questions)
        self.correct_answer = correct
        self.context_tokens = list(context_tokens) + ["?"]
        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

        n_opts = min(1 + self.difficulty, 5)
        self._answer_correct_idx = random.randint(0, n_opts - 1)
        pool = list(distractors)
        random.shuffle(pool)

        self._answer_options = []
        for i in range(n_opts):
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
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self.correct_answer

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

    @classmethod
    def from_json(cls, path: str, rounds: int = 20):
        """Load questions from JSON file (ARC/MMLU format)."""
        with open(path) as f:
            data = json.load(f)
        questions = []
        for item in data:
            q = item["question"] if isinstance(item["question"], list) else item["question"].split()
            questions.append((q, item["answer"], item["distractors"][:4]))
        return cls(external_questions=questions, max_rounds=rounds)
