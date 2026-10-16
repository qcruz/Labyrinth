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

Episode structure:
  1. Agent observes the target sequence (audio tokens via WM)
  2. Agent selects tokens one at a time to reproduce the sequence
  3. Episode ends when sequence is complete or agent makes an error
  4. Reward based on how many tokens were correctly recalled
"""

import random
import torch
from .base import Environment
from ..tools.audio_tool import AudioTool


class AudioSimonEnv(Environment):
    """
    Simon Says with audio tokens — sequential recall from memory.

    The agent hears a sequence, then must reproduce it token by token.
    Correct selections advance; wrong selections end the episode.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 20):
        self.difficulty = min(max(difficulty, 1), 4)
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.audio_tool = AudioTool()
        self._wm = None

        # Episode state
        self.target_sequence: list[str] = []
        self.recall_position: int = 0
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self._in_recall: bool = False

    def set_tools(self, wm, textgen=None):
        self._wm = wm
        if self._wm:
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            for t in ["simon", "listen", "repeat", "recall"]:
                if t not in self._wm.vocab:
                    self._wm.observe_sequence([t])

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_sequence()
        return torch.zeros(self.OBS_SIZE)

    def _seq_len(self) -> int:
        return self.difficulty + 1  # d1=2, d2=3, d3=4, d4=5

    def _num_options(self) -> int:
        return min(self.difficulty * 2 + 2, 10)  # d1=4, d2=6, d3=8, d4=10

    def _generate_sequence(self):
        """Generate a new target sequence and present it."""
        at = self.audio_tool
        seq_len = self._seq_len()
        all_tokens = at.get_vocab_tokens()

        # Pick distinct tokens for the sequence
        self.target_sequence = random.sample(
            all_tokens, min(seq_len, len(all_tokens)))

        self.recall_position = 0
        self._in_recall = False

        # Present the sequence through WM
        if self._wm:
            self._wm.observe_tokens(self.target_sequence, read_only=True)

        # Context: "simon listen" + the full sequence as preview
        self.context_tokens = ["simon", "listen"] + list(self.target_sequence)

        # First step: just one option to start recall
        self.options = ["recall"]
        self.correct_idx = 0

    def _setup_recall_step(self):
        """Set up options for the current recall position."""
        self._in_recall = True
        target = self.target_sequence[self.recall_position]
        all_tokens = self.audio_tool.get_vocab_tokens()
        n_opts = self._num_options()

        # Build options: correct + distractors
        distractors = [t for t in all_tokens if t != target]
        random.shuffle(distractors)

        self.correct_idx = random.randint(0, min(n_opts, len(distractors) + 1) - 1)
        self.options = []
        d_iter = iter(distractors)
        for i in range(min(n_opts, len(distractors) + 1)):
            if i == self.correct_idx:
                self.options.append(target)
            else:
                self.options.append(next(d_iter))

        # Context: "simon repeat" + position indicator
        recalled_so_far = self.target_sequence[:self.recall_position]
        self.context_tokens = (["simon", "repeat"]
                               + recalled_so_far + ["?"])

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.context_tokens

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)

        info = {"correct": correct, "round": self.round,
                "chosen": chosen, "in_recall": self._in_recall}

        if not self._in_recall:
            # Agent chose "recall" — start the recall phase
            self._setup_recall_step()
            return torch.zeros(self.OBS_SIZE), 0.0, False, info

        # In recall phase
        self.total_count += 1
        if correct:
            self.correct_count += 1
            self.recall_position += 1

            if self.recall_position >= len(self.target_sequence):
                # Full sequence recalled — big reward
                reward = 2.0
                info["sequence_complete"] = True
                self.round += 1
                done = self.round >= self.max_rounds
                if not done:
                    self._generate_sequence()
                return torch.zeros(self.OBS_SIZE), reward, done, info
            else:
                # Partial recall — small reward, continue
                self._setup_recall_step()
                return torch.zeros(self.OBS_SIZE), 0.5, False, info
        else:
            # Wrong token — episode round ends
            reward = -1.0
            info["sequence_complete"] = False
            info["recalled"] = self.recall_position
            info["target_len"] = len(self.target_sequence)
            self.round += 1
            done = self.round >= self.max_rounds
            if not done:
                self._generate_sequence()
            return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
