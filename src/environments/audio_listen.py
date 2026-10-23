"""
Audio Listen — AN discriminates audio clips via control tokens.

The agent sees tokenized audio in context and uses control tokens to answer:
  1. Audio clip preview + question presented as context
  2. `retrieve` (optional) — pull WM neighbors to strengthen signal
  3. `optionState` — switch to content selection mode, see 5 answer options
  4. Pick correct answer — scored, advance to next question

Tests whether raw waveform tokens absorbed into the WM produce
useful signal for the AN to discriminate between audio patterns.

Multiple rounds per episode — each answer scores and advances.
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_ABSORB, CTRL_SKIP,
)
from ..tools.audio_tool import AudioTool


# Audio categories and their generators
CATEGORIES = {
    "silence": {"label": "silence", "group": "basic"},
    "low_tone": {"label": "low_tone", "group": "tone"},
    "mid_tone": {"label": "mid_tone", "group": "tone"},
    "high_tone": {"label": "high_tone", "group": "tone"},
    "beep": {"label": "beep", "group": "pattern"},
    "ascending": {"label": "ascending", "group": "direction"},
    "descending": {"label": "descending", "group": "direction"},
    "sweep_up": {"label": "sweep_up", "group": "direction"},
    "sweep_down": {"label": "sweep_down", "group": "direction"},
    "two_tone": {"label": "two_tone", "group": "complex"},
    "loud": {"label": "loud", "group": "dynamic"},
    "soft": {"label": "soft", "group": "dynamic"},
}


def _generate_clip(category: str, audio_tool: AudioTool,
                   rng: random.Random) -> list[str]:
    """Generate an audio clip as tokens for a given category."""
    if category == "silence":
        samples = audio_tool.generate_silence(rng.uniform(0.3, 0.6))

    elif category == "low_tone":
        freq = rng.uniform(200, 350)
        samples = audio_tool.generate_sine(freq, rng.uniform(0.3, 0.6))

    elif category == "mid_tone":
        freq = rng.uniform(400, 600)
        samples = audio_tool.generate_sine(freq, rng.uniform(0.3, 0.6))

    elif category == "high_tone":
        freq = rng.uniform(800, 1200)
        samples = audio_tool.generate_sine(freq, rng.uniform(0.3, 0.6))

    elif category == "beep":
        freq = rng.uniform(300, 800)
        samples = audio_tool.generate_beep(freq, 0.1, 0.1, rng.randint(2, 4))

    elif category == "ascending":
        freqs = [261.6, 329.6, 392.0, 523.3]
        samples = []
        for f in freqs:
            samples.extend(audio_tool.generate_sine(f, 0.15))

    elif category == "descending":
        freqs = [523.3, 392.0, 329.6, 261.6]
        samples = []
        for f in freqs:
            samples.extend(audio_tool.generate_sine(f, 0.15))

    elif category == "sweep_up":
        samples = audio_tool.generate_sweep(200, 800, rng.uniform(0.5, 1.0))

    elif category == "sweep_down":
        samples = audio_tool.generate_sweep(800, 200, rng.uniform(0.5, 1.0))

    elif category == "two_tone":
        f1 = rng.choice([261.6, 329.6, 392.0])
        f2 = rng.choice([440.0, 523.3, 659.3])
        samples = audio_tool.generate_two_tone(f1, f2, rng.uniform(0.3, 0.6))

    elif category == "loud":
        freq = rng.uniform(300, 600)
        samples = audio_tool.generate_sine(freq, 0.4, amplitude=0.9)

    elif category == "soft":
        freq = rng.uniform(300, 600)
        samples = audio_tool.generate_sine(freq, 0.4, amplitude=0.15)

    else:
        samples = audio_tool.generate_silence(0.3)

    return audio_tool.samples_to_tokens(samples)


# Discrimination tasks: (question_tokens, correct_group, wrong_group)
# The AN must identify which category the clip belongs to
TASKS = [
    # Level 1: silence vs any tone
    {
        "question": ["is", "this", "silence", "or", "tone"],
        "categories_a": ["silence"],
        "categories_b": ["low_tone", "mid_tone", "high_tone"],
        "label_a": "silence",
        "label_b": "tone",
    },
    # Level 2: low vs high
    {
        "question": ["is", "this", "low", "or", "high"],
        "categories_a": ["low_tone"],
        "categories_b": ["high_tone"],
        "label_a": "low",
        "label_b": "high",
    },
    # Level 3: ascending vs descending
    {
        "question": ["is", "this", "ascending", "or", "descending"],
        "categories_a": ["ascending", "sweep_up"],
        "categories_b": ["descending", "sweep_down"],
        "label_a": "ascending",
        "label_b": "descending",
    },
    # Level 4: loud vs soft
    {
        "question": ["is", "this", "loud", "or", "soft"],
        "categories_a": ["loud"],
        "categories_b": ["soft"],
        "label_a": "loud",
        "label_b": "soft",
    },
    # Level 5: steady vs pattern
    {
        "question": ["is", "this", "steady", "or", "pattern"],
        "categories_a": ["low_tone", "mid_tone", "high_tone"],
        "categories_b": ["beep", "ascending", "descending"],
        "label_a": "steady",
        "label_b": "pattern",
    },
]


class AudioListenEnv(ControlEnv):
    """
    Audio listening and discrimination environment (control-token architecture).

    The AN observes tokenized audio through the WM, then uses control tokens
    to answer a binary discrimination question. Tests whether raw waveform
    tokens produce useful WM signal for the AN.

    Multiple rounds per episode. Uses AudioTool internally.
    """

    def __init__(self, difficulty: int = 1, rounds: int = 30,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.max_rounds = rounds
        self.max_steps_per_round = max_steps_per_round
        self.difficulty = min(difficulty, len(TASKS))
        self.audio_tool = AudioTool()

        # Episode state
        self._clip_tokens: list[str] = []
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)
        if self._wm:
            # Ensure audio vocab is in WM
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            # Task vocabulary
            task_vocab = ["silence", "tone", "low", "high", "ascending",
                          "descending", "loud", "soft", "steady", "pattern",
                          "audio", "listen", "is", "this", "or"]
            for token in task_vocab:
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])

    def _on_reset(self):
        self.round_num = 0
        self.steps_this_round = 0
        self.streak = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_question()

    def _generate_question(self):
        """Generate a discrimination question with audio clip."""
        self.steps_this_round = 0

        # Pick a task based on difficulty
        available = TASKS[:self.difficulty]
        task = random.choice(available)

        # Pick which side is correct
        if random.random() < 0.5:
            category = random.choice(task["categories_a"])
            correct_label = task["label_a"]
            wrong_label = task["label_b"]
        else:
            category = random.choice(task["categories_b"])
            correct_label = task["label_b"]
            wrong_label = task["label_a"]

        # Generate the audio clip
        self._clip_tokens = _generate_clip(category, self.audio_tool, random)

        # Observe clip through WM
        if self._wm:
            self._wm.observe_tokens(self._clip_tokens, read_only=True)

        # Build answer options (5 choices, correct at random position)
        self._answer_correct_idx = random.randint(0, 4)

        # Build distractor pool from all task labels
        all_labels = set()
        for t in available:
            all_labels.add(t["label_a"])
            all_labels.add(t["label_b"])
        distractors = [l for l in all_labels
                       if l != correct_label and l != wrong_label]
        distractor_pool = [wrong_label] + distractors

        self._answer_options = []
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct_label)
            else:
                if distractor_pool:
                    self._answer_options.append(distractor_pool.pop(0))
                else:
                    self._answer_options.append(wrong_label)

        # Context: audio preview + question
        preview_len = min(8, len(self._clip_tokens))
        self.context_tokens = (["audio", "listen"] +
                               self._clip_tokens[:preview_len] +
                               task["question"])
        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

    def _is_control_available(self, token: str) -> bool:
        # No generate/review/absorb/skip for MC — just retrieve + optionState
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return answer options for content selection."""
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Score the answer selection."""
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]
        info["clip_len"] = len(self._clip_tokens)

        if correct:
            self.streak += 1
            self.correct_count += 1
            reward = 2.0 + 0.3 * min(self.streak, 10)
        else:
            self.streak = 0
            reward = -1.0

        self.round_num += 1

        if self.round_num < self.max_rounds:
            self._generate_question()
        else:
            self.submitted = True  # end episode

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["streak"] = self.streak
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        self.steps_this_round += 1
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02  # step penalty
        return obs, reward, done, info
