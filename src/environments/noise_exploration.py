"""
NoiseExploration — Pure AN decision-making without WM context.

No context is given. The AN must learn to act (select options) based purely
on its own internal state. Tests baseline AN competency and exploration.

Question levels (mixed per difficulty):
  Level 1: Rewarded for selecting ANY option. Just learn to do optionState->submit.
  Level 2: Rewarded only if selection differs from last round's choice.
  Level 3: Rewarded only for choices not yet tried. Resets after all 4 chosen.
  Level 4: Pattern-in-noise — short numeric sequence in context, pick the true
           property (has_repeat, all_different, ascending, descending).
           Crossover with SignalRec pattern detection.
  Level 5: Sequence completion — short arithmetic/geometric sequence with ?,
           pick the next number. Crossover with TokenMath/Sequence.

Difficulty is a cumulative mix:
  D1: 100% level-1
  D2: 50% level-1 + 50% level-2
  D3: 33% level-1 + 33% level-2 + 33% level-3
  D4: 25% each of level 1-4
  D5: 20% each of level 1-5

Options are always A, B, C, D (no WM signal, pure AN decision).
Multiple rounds per episode.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_SKIP, CTRL_ABSORB,
)


class NoiseExplorationEnv(ControlEnv):

    def __init__(self, difficulty: int = 1, max_rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round,
                         max_steps_per_round=max_steps_per_round)
        self.difficulty = max(1, min(5, difficulty))
        self.max_rounds = max_rounds
        self.max_steps_per_round = max_steps_per_round

        self._options_pool = ["A", "B", "C", "D"]
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0

        # D2/D3 tracking
        self._last_choice: str | None = None
        self._choices_used: set[str] = set()
        self._round_level: int = 1  # level for current round

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.correct_count = 0
        self.total_count = 0
        self._last_choice = None
        self._choices_used = set()
        self._new_round()

    def _pick_round_level(self) -> int:
        """Pick question level for this round based on difficulty mix."""
        if self.difficulty == 1:
            return 1
        elif self.difficulty == 2:
            return random.choice([1, 2])
        elif self.difficulty == 3:
            return random.choice([1, 2, 3])
        elif self.difficulty == 4:
            return random.choice([1, 2, 3, 4])
        else:
            return random.choice([1, 2, 3, 4, 5])

    # Properties for level-4 pattern detection
    _PROPERTIES = ["has_repeat", "all_different", "ascending", "descending"]

    def _new_round(self):
        self.steps_this_round = 0
        self._round_level = self._pick_round_level()
        self.output_buffer = []

        if self._round_level == 5:
            self._setup_sequence_round()
        elif self._round_level == 4:
            self._setup_pattern_round()
        else:
            # Empty context — no WM signal
            self.context_tokens = []
            self.working_buffer = []
            self._answer_options = list(self._options_pool)
            random.shuffle(self._answer_options)
            self._answer_correct_idx = 0  # placeholder

    def _setup_pattern_round(self):
        """Level 4: generate a short sequence with one true property."""
        prop = random.choice(self._PROPERTIES)
        seq_len = random.randint(4, 6)

        if prop == "has_repeat":
            vals = random.sample(range(10, 60), seq_len - 1)
            repeat_val = random.choice(vals)
            vals.append(repeat_val)
            random.shuffle(vals)
        elif prop == "all_different":
            vals = random.sample(range(10, 60), seq_len)
        elif prop == "ascending":
            start = random.randint(10, 40)
            step = random.randint(2, 5)
            vals = [start + step * i for i in range(seq_len)]
        else:  # descending
            start = random.randint(40, 80)
            step = random.randint(2, 5)
            vals = [start - step * i for i in range(seq_len)]

        self.context_tokens = [str(v) for v in vals]
        self.working_buffer = list(self.context_tokens)

        # Options are the 4 properties; one is correct
        self._answer_options = list(self._PROPERTIES)
        random.shuffle(self._answer_options)
        self._answer_correct_idx = self._answer_options.index(prop)

    def _setup_sequence_round(self):
        """Level 5: what comes next in an arithmetic/geometric sequence?"""
        seq_type = random.choice(["arithmetic", "geometric"])

        if seq_type == "arithmetic":
            start = random.randint(1, 30)
            step = random.choice([2, 3, 4, 5, -2, -3])
            seq = [start + step * i for i in range(4)]
            answer = start + step * 4
        else:
            start = random.choice([1, 2, 3])
            ratio = random.choice([2, 3])
            seq = [start * (ratio ** i) for i in range(4)]
            answer = start * (ratio ** 4)

        self.context_tokens = [str(v) for v in seq] + ["?"]
        self.working_buffer = list(self.context_tokens)

        # Build 4 options: 1 correct + 3 distractors
        distractors = set()
        while len(distractors) < 3:
            d = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            if d != answer and d > 0:
                distractors.add(d)

        options = [str(answer)] + [str(d) for d in distractors]
        random.shuffle(options)
        self._answer_options = options
        self._answer_correct_idx = options.index(str(answer))

    def _is_control_available(self, token: str) -> bool:
        if token in (CTRL_GENERATE, CTRL_SKIP, CTRL_ABSORB):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        info["selected"] = option
        info["round_level"] = self._round_level

        if self._round_level == 1:
            correct = True
        elif self._round_level == 2:
            correct = (option != self._last_choice)
            info["last_choice"] = self._last_choice
        elif self._round_level == 3:
            correct = (option not in self._choices_used)
            info["choices_used"] = list(self._choices_used)
        else:  # level 4/5: pattern detection / sequence completion
            correct = (idx == self._answer_correct_idx)
            info["expected"] = self._answer_options[self._answer_correct_idx]

        info["correct"] = correct

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        # Update tracking
        self._last_choice = option
        self._choices_used.add(option)
        if len(self._choices_used) >= len(self._options_pool):
            self._choices_used = set()  # reset cycle

        self.round_num += 1
        if self.round_num >= self.max_rounds:
            self.submitted = True
        else:
            self._new_round()

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
