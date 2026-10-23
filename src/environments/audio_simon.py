"""
Audio Simon Says — Hear a tone sequence, reproduce it.

The agent observes a sequence of audio tokens through the WM, then must
reproduce the sequence from memory by selecting the correct audio tokens
in order. Tests audio memory and sequential recall.

Difficulty levels:
  1: 2-token sequences, 4 options per step
  2: 3-token sequences, 6 options per step
  3: 4-token sequences, 8 options per step
  4: 5-token sequences, 10 options per step

Episode structure (control-token workflow):
  1. Agent observes the target sequence (audio tokens via WM context)
  2. Each recall position: optionState loads candidates, submit selects
  3. Correct selections advance to next position; wrong ends the round
  4. Multiple rounds per episode
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_ABSORB, CTRL_SKIP,
)
from ..tools.audio_tool import AudioTool


class AudioSimonEnv(ControlEnv):
    """
    Simon Says with audio tokens — sequential recall from memory.

    The agent hears a sequence, then must reproduce it token by token
    using the control-token workflow (optionState -> submit per position).
    Correct selections advance; wrong selections end the round.
    """

    def __init__(self, difficulty: int = 1, rounds: int = 20,
                 max_steps_per_recall: int = 3):
        self.difficulty = min(max(difficulty, 1), 4)
        self.max_rounds = rounds
        seq_len = self.difficulty + 1  # d1=2, d2=3, d3=4, d4=5
        super().__init__(max_steps=rounds * seq_len * max_steps_per_recall)

        self.audio_tool = AudioTool()

        # Episode state (set in _on_reset)
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self.target_sequence: list[str] = []
        self.recall_position: int = 0
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)
        if self._wm:
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            for t in ["simon", "listen", "repeat", "recall"]:
                if t not in self._wm.vocab:
                    self._wm.observe_sequence([t])

    def _on_reset(self):
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_sequence()

    def _seq_len(self) -> int:
        return self.difficulty + 1  # d1=2, d2=3, d3=4, d4=5

    def _num_options(self) -> int:
        return min(self.difficulty * 2 + 2, 10)  # d1=4, d2=6, d3=8, d4=10

    def _generate_sequence(self):
        """Generate a new target sequence and set up the first recall step."""
        at = self.audio_tool
        seq_len = self._seq_len()
        all_tokens = at.get_vocab_tokens()

        # Pick distinct tokens for the sequence
        self.target_sequence = random.sample(
            all_tokens, min(seq_len, len(all_tokens)))

        self.recall_position = 0

        # Present the sequence through WM (read-only observation)
        if self._wm:
            self._wm.observe_tokens(self.target_sequence, read_only=True)

        # Set up context and first recall options
        self._setup_recall_step()

    def _setup_recall_step(self):
        """Set up options for the current recall position."""
        target = self.target_sequence[self.recall_position]
        all_tokens = self.audio_tool.get_vocab_tokens()
        n_opts = self._num_options()

        # Build answer options: correct + distractors
        distractors = [t for t in all_tokens if t != target]
        random.shuffle(distractors)

        self._answer_correct_idx = random.randint(
            0, min(n_opts, len(distractors) + 1) - 1)
        self._answer_options = []
        d_iter = iter(distractors)
        for i in range(min(n_opts, len(distractors) + 1)):
            if i == self._answer_correct_idx:
                self._answer_options.append(target)
            else:
                self._answer_options.append(next(d_iter))

        # Context: "simon repeat" + recalled tokens so far + "?"
        recalled_so_far = self.target_sequence[:self.recall_position]
        self.context_tokens = (["simon", "repeat"]
                               + recalled_so_far + ["?"])
        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        """Disable generate, review, absorb, skip — pure MC recall."""
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return candidate tokens and correct index for this recall step."""
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Check if the selected token is correct, advance or end round."""
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self.target_sequence[self.recall_position]
        info["round"] = self.round
        info["recall_position"] = self.recall_position

        if correct:
            self.correct_count += 1
            self.recall_position += 1

            if self.recall_position >= len(self.target_sequence):
                # Full sequence recalled — big reward
                info["sequence_complete"] = True
                self.round += 1
                if self.round >= self.max_rounds:
                    self.submitted = True  # end episode
                else:
                    self._generate_sequence()
                return 2.0
            else:
                # Partial recall — small reward, set up next position
                self._setup_recall_step()
                return 0.5
        else:
            # Wrong token — round ends
            info["sequence_complete"] = False
            info["recalled"] = self.recall_position
            info["target_len"] = len(self.target_sequence)
            self.round += 1
            if self.round >= self.max_rounds:
                self.submitted = True  # end episode
            else:
                self._generate_sequence()
            return -1.0

    def _on_done(self, info: dict):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty
        return obs, reward, done, info
