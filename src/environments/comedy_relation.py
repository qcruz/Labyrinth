"""
ComedyRelation — Humor-based linguistic reasoning via control tokens.

Tests whether the model can identify puns, irony, double meanings, and
absurd juxtapositions. This pushes beyond literal semantic relationships
into pragmatic/contextual understanding.

D1: Pun identification — "Which word makes this a pun?"
D2: + Irony detection — "Which statement is ironic?"
D3: + Double meaning — "What's the joke meaning vs literal meaning?"

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


# ── Pun data: (setup tokens, pun_word, non_pun_distractors) ──
# The pun_word is the answer that creates the double meaning
PUNS = [
    # Word that creates the pun, setup context, why it's funny
    (["time", "flies", "like", "an", "arrow", "fruit", "flies", "like", "a"], "banana",
     ["apple", "orange", "grape", "cherry"]),
    (["I", "used", "to", "be", "a", "banker", "but", "I", "lost"], "interest",
     ["money", "patience", "hope", "focus"]),
    (["the", "bicycle", "could", "not", "stand", "on", "its", "own", "it", "was", "too"], "tired",
     ["weak", "old", "small", "broken"]),
    (["I", "am", "reading", "a", "book", "about", "anti", "gravity", "it", "is", "impossible", "to", "put"], "down",
     ["away", "aside", "back", "together"]),
    (["the", "math", "teacher", "called", "in", "sick", "with", "a"], "calculus",
     ["fever", "headache", "cold", "virus"]),
    (["the", "grammarian", "was", "very", "logical", "he", "had", "a", "lot", "of"], "comma_sense",
     ["knowledge", "wisdom", "experience", "skill"]),
    (["the", "ocean", "said", "nothing", "it", "just"], "waved",
     ["moved", "flowed", "crashed", "splashed"]),
    (["I", "told", "a", "chemistry", "joke", "but", "got", "no"], "reaction",
     ["response", "answer", "laugh", "reply"]),
    (["broken", "pencils", "are"], "pointless",
     ["useless", "wasteful", "annoying", "disposable"]),
    (["the", "earthquake", "was", "not", "the", "builders"], "fault",
     ["problem", "mistake", "concern", "responsibility"]),
    (["the", "dead", "batteries", "were", "given", "out", "free", "of"], "charge",
     ["cost", "payment", "price", "fee"]),
    (["I", "was", "going", "to", "tell", "a", "pizza", "joke", "but", "it", "was", "too"], "cheesy",
     ["long", "bad", "simple", "boring"]),
    (["the", "calendar", "factory", "worker", "got", "fired", "because", "he", "took", "a", "day"], "off",
     ["away", "out", "back", "over"]),
    (["the", "scarecrow", "won", "an", "award", "he", "was", "outstanding", "in", "his"], "field",
     ["work", "role", "area", "job"]),
    (["when", "the", "window", "fell", "into", "the", "incinerator", "it", "was", "a", "pane", "in", "the"], "glass",
     ["fire", "furnace", "trash", "heat"]),
    (["I", "do", "not", "trust", "stairs", "they", "are", "always", "up", "to"], "something",
     ["trouble", "mischief", "nonsense", "tricks"]),
    (["the", "fish", "was", "told", "a", "secret", "now", "it", "is", "hooked", "on"], "bait",
     ["gossip", "news", "drama", "stories"]),
    (["the", "thief", "who", "stole", "a", "lamp", "got", "a", "very"], "light_sentence",
     ["harsh_punishment", "long_trial", "quick_arrest", "heavy_fine"]),
    (["I", "used", "to", "hate", "facial", "hair", "but", "then", "it", "grew", "on"], "me",
     ["him", "her", "them", "everyone"]),
    (["the", "electrician", "was", "shocked", "when", "he", "got", "his"], "bill",
     ["salary", "paycheck", "notice", "results"]),
]

# ── Irony data: (ironic_statement_tokens, why_ironic_label, non_ironic_statements) ──
IRONIC_STATEMENTS = [
    (["the", "fire", "station", "burned", "down"], "fire_station_fire",
     [["the", "school", "opened", "today"],
      ["the", "hospital", "treated", "patients"],
      ["the", "bank", "closed", "early"]]),
    (["the", "lifeguard", "drowned"], "lifeguard_drowned",
     [["the", "teacher", "taught", "class"],
      ["the", "pilot", "flew", "planes"],
      ["the", "chef", "cooked", "dinner"]]),
    (["the", "spelling", "bee", "champion", "misspelled", "champion"], "spelling_misspell",
     [["the", "math", "winner", "solved", "equations"],
      ["the", "race", "winner", "crossed", "finish"],
      ["the", "art", "winner", "painted", "murals"]]),
    (["the", "traffic", "cop", "got", "a", "speeding", "ticket"], "cop_ticket",
     [["the", "doctor", "prescribed", "medicine"],
      ["the", "lawyer", "filed", "paperwork"],
      ["the", "teacher", "graded", "papers"]]),
    (["the", "weatherman", "was", "caught", "in", "the", "rain", "without", "umbrella"], "weatherman_rain",
     [["the", "farmer", "harvested", "the", "crops"],
      ["the", "baker", "baked", "fresh", "bread"],
      ["the", "painter", "finished", "the", "wall"]]),
    (["the", "marriage", "counselor", "filed", "for", "divorce"], "counselor_divorce",
     [["the", "accountant", "filed", "taxes"],
      ["the", "plumber", "fixed", "pipes"],
      ["the", "mechanic", "repaired", "engines"]]),
    (["the", "diet", "book", "was", "full", "of", "fluff"], "diet_fluff",
     [["the", "cookbook", "had", "many", "recipes"],
      ["the", "novel", "had", "many", "chapters"],
      ["the", "textbook", "had", "many", "exercises"]]),
    (["the", "locksmith", "locked", "himself", "out"], "locksmith_locked",
     [["the", "carpenter", "built", "a", "table"],
      ["the", "electrician", "wired", "lights"],
      ["the", "plumber", "installed", "faucet"]]),
]

# ── Absurd juxtaposition: (setup, punchline_word, normal_endings) ──
ABSURD = [
    (["the", "penguin", "opened", "a"], "restaurant",
     ["fish", "egg", "nest", "burrow"]),
    (["the", "cat", "wrote", "a"], "novel",
     ["meow", "scratch", "purr", "nap"]),
    (["the", "tree", "applied", "for", "a"], "job",
     ["leaf", "root", "branch", "seed"]),
    (["the", "cloud", "started", "a"], "business",
     ["storm", "rain", "shadow", "fog"]),
    (["the", "sock", "went", "to"], "college",
     ["laundry", "drawer", "foot", "dryer"]),
]


class ComedyRelationEnv(ControlEnv):
    """
    Humor-based linguistic reasoning.

    D1: Pun identification — pick the word that creates a double meaning
    D2: + Irony detection — pick the ironic statement among options
    D3: + Absurd juxtaposition — pick the funny unexpected ending
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, difficulty)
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
        question_types = ["pun"]
        if self.difficulty >= 2:
            question_types.append("irony")
        if self.difficulty >= 3:
            question_types.append("absurd")
        # D4+: all types equally weighted
        # D6+: NL phrasing applied in question builders
        self._nl_mode = self.difficulty >= 6

        qtype = random.choice(question_types)

        if qtype == "pun":
            self._make_pun_question()
        elif qtype == "irony":
            self._make_irony_question()
        elif qtype == "absurd":
            self._make_absurd_question()

    def _make_pun_question(self):
        """Pick the word that completes the pun."""
        setup, answer, distractors = random.choice(PUNS)
        if getattr(self, '_nl_mode', False):
            self.context_tokens = (["which", "word", "completes", "the", "pun"] +
                                   list(setup) + ["?"])
        else:
            self.context_tokens = list(setup) + ["?"]
        self.working_buffer = list(setup[-4:])

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        dist = list(distractors)
        random.shuffle(dist)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif dist:
                self._answer_options.append(dist.pop())
            else:
                self._answer_options.append(f"word_{i}")

    def _make_irony_question(self):
        """Pick the ironic statement from the options."""
        entry = random.choice(IRONIC_STATEMENTS)
        ironic_tokens, label, non_ironic_list = entry

        # The ironic statement as a joined string option
        answer = " ".join(ironic_tokens)
        distractors = [" ".join(s) for s in non_ironic_list]

        # Pad distractors from other entries if needed
        while len(distractors) < 4:
            other = random.choice(IRONIC_STATEMENTS)
            if other is not entry:
                extra = [" ".join(s) for s in other[2] if " ".join(s) not in distractors]
                if extra:
                    distractors.append(random.choice(extra))

        if getattr(self, '_nl_mode', False):
            self.context_tokens = ["which", "of", "these", "statements", "is", "ironic", "?"]
        else:
            self.context_tokens = ["which", "is", "ironic", "?"]
        self.working_buffer = ["ironic"]

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        random.shuffle(distractors)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(distractors[0])

    def _make_absurd_question(self):
        """Pick the unexpectedly funny ending."""
        setup, answer, normal_endings = random.choice(ABSURD)
        if getattr(self, '_nl_mode', False):
            self.context_tokens = (["what", "is", "the", "funny", "ending"] +
                                   list(setup) + ["?"])
        else:
            self.context_tokens = list(setup) + ["?"]
        self.working_buffer = list(setup[-3:])

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        dist = list(normal_endings)
        random.shuffle(dist)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif dist:
                self._answer_options.append(dist.pop())
            else:
                self._answer_options.append(f"thing_{i}")

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = info.get("correct", idx == self._answer_correct_idx)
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
