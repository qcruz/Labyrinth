"""
WordRelations — Synonym, antonym, and definition recognition via control tokens.

Tests whether the model can discriminate semantic relationships:
  - Synonym: "happy" → pick "joyful"
  - Antonym: "hot" opposite → pick "cold"
  - Definition: "a large body of salt water" → pick "ocean"

D1: Synonyms only (co-occurrence friendly — synonyms appear in similar contexts)
D2: + Antonyms (harder — antonyms also co-occur frequently)
D3: + Definitions (hardest — multi-word descriptions → single concept)

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


# ── Synonym pairs ──
SYNONYMS = [
    ("happy", "joyful"), ("sad", "sorrowful"), ("big", "large"),
    ("small", "tiny"), ("fast", "quick"), ("slow", "sluggish"),
    ("smart", "intelligent"), ("dumb", "foolish"), ("brave", "courageous"),
    ("scared", "frightened"), ("angry", "furious"), ("calm", "peaceful"),
    ("beautiful", "gorgeous"), ("ugly", "hideous"), ("rich", "wealthy"),
    ("poor", "destitute"), ("old", "ancient"), ("young", "youthful"),
    ("strong", "powerful"), ("weak", "feeble"), ("hot", "scorching"),
    ("cold", "freezing"), ("bright", "luminous"), ("dark", "shadowy"),
    ("loud", "thunderous"), ("quiet", "silent"), ("hard", "difficult"),
    ("easy", "simple"), ("start", "begin"), ("end", "finish"),
    ("help", "assist"), ("hurt", "injure"), ("love", "adore"),
    ("hate", "despise"), ("build", "construct"), ("destroy", "demolish"),
    ("find", "discover"), ("lose", "misplace"), ("give", "donate"),
    ("take", "seize"), ("push", "shove"), ("pull", "tug"),
    ("rise", "ascend"), ("fall", "descend"), ("teach", "instruct"),
    ("learn", "study"), ("win", "triumph"), ("fail", "flounder"),
    ("run", "sprint"), ("walk", "stroll"),
]

# ── Antonym pairs ──
ANTONYMS = [
    ("happy", "sad"), ("big", "small"), ("fast", "slow"),
    ("hot", "cold"), ("bright", "dark"), ("loud", "quiet"),
    ("hard", "easy"), ("strong", "weak"), ("rich", "poor"),
    ("old", "young"), ("brave", "cowardly"), ("smart", "stupid"),
    ("beautiful", "ugly"), ("love", "hate"), ("start", "end"),
    ("give", "take"), ("push", "pull"), ("rise", "fall"),
    ("teach", "learn"), ("win", "lose"), ("build", "destroy"),
    ("find", "lose"), ("help", "hinder"), ("calm", "agitated"),
    ("deep", "shallow"), ("wide", "narrow"), ("thick", "thin"),
    ("wet", "dry"), ("full", "empty"), ("open", "closed"),
    ("light", "heavy"), ("sharp", "dull"), ("rough", "smooth"),
    ("sweet", "bitter"), ("clean", "dirty"), ("alive", "dead"),
    ("awake", "asleep"), ("true", "false"), ("safe", "dangerous"),
    ("kind", "cruel"), ("honest", "dishonest"), ("visible", "invisible"),
    ("possible", "impossible"), ("legal", "illegal"), ("normal", "abnormal"),
    ("war", "peace"), ("attack", "defend"), ("buy", "sell"),
    ("arrive", "depart"), ("accept", "reject"),
]

# ── Definitions ──
DEFINITIONS = [
    ("a large body of salt water", "ocean"),
    ("frozen water", "ice"),
    ("a device for telling time", "clock"),
    ("the star at the center of our solar system", "sun"),
    ("the natural satellite of earth", "moon"),
    ("a wheeled vehicle powered by an engine", "car"),
    ("a structure where people live", "house"),
    ("a portable device for communication", "phone"),
    ("water falling from clouds", "rain"),
    ("a large plant with trunk and branches", "tree"),
    ("a domesticated animal that barks", "dog"),
    ("a domesticated animal that purrs", "cat"),
    ("the organ that pumps blood", "heart"),
    ("the organ used for thinking", "brain"),
    ("a tool for cutting", "knife"),
    ("a tool for writing", "pen"),
    ("the color of grass", "green"),
    ("the color of the sky on a clear day", "blue"),
    ("a room for preparing food", "kitchen"),
    ("a room for sleeping", "bedroom"),
    ("a person who treats sick people", "doctor"),
    ("a person who teaches students", "teacher"),
    ("the solid surface of the earth", "ground"),
    ("moving air", "wind"),
    ("a large mass of ice and snow", "glacier"),
    ("the study of living organisms", "biology"),
    ("the study of matter and energy", "physics"),
    ("the study of numbers and shapes", "mathematics"),
    ("a group of stars forming a pattern", "constellation"),
    ("a massive burning ball of gas in space", "star"),
    ("the path an object takes around another", "orbit"),
    ("a piece of land surrounded by water", "island"),
    ("a very tall natural formation of rock", "mountain"),
    ("a large flowing body of fresh water", "river"),
    ("the layer of gases surrounding earth", "atmosphere"),
    ("a severe tropical storm with strong winds", "hurricane"),
    ("repeated shaking of the ground", "earthquake"),
    ("a material that conducts electricity well", "metal"),
    ("the force that pulls objects toward earth", "gravity"),
    ("the speed of something in a given direction", "velocity"),
]

# Distractor pool — common words for wrong options
DISTRACTOR_POOL = list(set(
    [w for pair in SYNONYMS for w in pair]
    + [w for pair in ANTONYMS for w in pair]
    + [d for _, d in DEFINITIONS]
    + ["table", "window", "paper", "stone", "water", "fire", "earth",
       "air", "food", "music", "color", "shape", "number", "letter",
       "animal", "plant", "metal", "glass", "wood", "cloth"]
))


class WordRelationsEnv(ControlEnv):
    """
    Synonym, antonym, and definition recognition.

    D1: synonyms only
    D2: synonyms + antonyms
    D3: synonyms + antonyms + definitions
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, min(3, difficulty))
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        # Build question pool based on difficulty
        question_types = ["synonym"]
        if self.difficulty >= 2:
            question_types.append("antonym")
        if self.difficulty >= 3:
            question_types.append("definition")

        qtype = random.choice(question_types)

        if qtype == "synonym":
            word, answer = random.choice(SYNONYMS)
            # Randomly swap direction
            if random.random() < 0.5:
                word, answer = answer, word
            self.context_tokens = ["synonym", "of", word, "?"]
            self.working_buffer = ["synonym", word]

        elif qtype == "antonym":
            word, answer = random.choice(ANTONYMS)
            if random.random() < 0.5:
                word, answer = answer, word
            self.context_tokens = ["opposite", "of", word, "?"]
            self.working_buffer = ["opposite", word]

        else:  # definition
            definition, answer = random.choice(DEFINITIONS)
            def_tokens = definition.split()
            self.context_tokens = def_tokens + ["?"]
            self.working_buffer = list(def_tokens)

        # Build 5 options
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        distractors = [w for w in DISTRACTOR_POOL if w != answer]
        # For antonyms, make sure the synonym isn't a distractor (too confusing)
        if qtype == "antonym":
            syn_matches = [s for w, s in SYNONYMS if w == word] + [w for w, s in SYNONYMS if s == word]
            distractors = [d for d in distractors if d not in syn_matches]
        random.shuffle(distractors)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]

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
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
