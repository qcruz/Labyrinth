"""
Trivia Quiz — General knowledge multiple choice.

Can load questions from:
  1. Built-in pools (geography, science, history, culture)
  2. External JSON files (for benchmark datasets like ARC, MMLU)

Each round: question tokens + 5 answer options. Standard interface.

Actions: 0-4 (select answer from options)
"""

import json
import random
import torch
from .base import Environment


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
    (["What", "is", "the", "speed", "of", "light", "m/s"], "300000000",
     ["150000000", "100000000", "500000000", "200000000"]),
    (["What", "gas", "do", "plants", "absorb"], "carbon_dioxide",
     ["oxygen", "nitrogen", "hydrogen", "helium"]),
    (["What", "is", "the", "hardest", "natural", "substance"], "diamond",
     ["steel", "titanium", "quartz", "sapphire"]),
    (["How", "many", "chromosomes", "do", "humans", "have"], "46",
     ["23", "48", "44", "42"]),
    (["What", "is", "absolute", "zero", "in", "Celsius"], "-273",
     ["-100", "-373", "-0", "-459"]),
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


class TriviaQuizEnv(Environment):
    """
    General knowledge quiz environment.

    Can use built-in questions or load from external JSON.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 50,
                 external_questions: list | None = None):
        self.difficulty = difficulty
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

        if external_questions:
            self.questions = external_questions
        else:
            if difficulty <= 1:
                self.questions = GEOGRAPHY_QUESTIONS + SCIENCE_QUESTIONS
            elif difficulty <= 2:
                self.questions = (GEOGRAPHY_QUESTIONS + SCIENCE_QUESTIONS
                                  + HISTORY_QUESTIONS)
            else:
                self.questions = (GEOGRAPHY_QUESTIONS + SCIENCE_QUESTIONS
                                  + HISTORY_QUESTIONS + CULTURE_QUESTIONS)

    @classmethod
    def from_json(cls, path: str, rounds: int = 50):
        """Load questions from JSON file.

        Expected format: list of {"question": [...tokens], "answer": str,
                                   "distractors": [str, ...]}
        """
        with open(path) as f:
            data = json.load(f)
        questions = []
        for item in data:
            q = item["question"] if isinstance(item["question"], list) else item["question"].split()
            questions.append((q, item["answer"], item["distractors"][:4]))
        return cls(external_questions=questions, rounds=rounds)

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_problem()
        return torch.zeros(self.OBS_SIZE)

    def _generate_problem(self):
        context, correct, distractors = random.choice(self.questions)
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
                    self.options.append(f"unknown{i}")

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
