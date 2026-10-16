"""
Audio Listen — AN selects audio clips to listen to, tokenized into WM.

The AN is presented with a set of audio clips (as token previews) and
chooses which to listen to. The selected clip is observed through the WM.
After listening, the AN answers a simple discrimination question about
what it heard (e.g., "was this silence or tone?", "ascending or descending?").

This tests whether raw waveform tokens absorbed into the WM produce
useful signal for the AN to discriminate between audio patterns.

Episode structure:
  1. AN sees preview tokens from several audio clips
  2. AN selects a clip to listen to (observed through WM)
  3. AN answers a question about the clip's properties
  4. Reward for correct discrimination

Starts very simple (silence vs tone) and can scale to harder tasks.
"""

import random
import torch
from .base import Environment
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


class AudioListenEnv(Environment):
    """
    Audio listening and discrimination environment.

    The AN observes tokenized audio through the WM, then answers a
    binary discrimination question. Tests whether raw waveform tokens
    produce useful WM signal for the AN.

    Uses AudioTool internally — no external dependencies.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 5

    def __init__(self, difficulty: int = 1, rounds: int = 30):
        """
        Args:
            difficulty: 1-5, controls which discrimination tasks are used.
                1 = silence vs tone only
                5 = all tasks
            rounds: episodes per reset
        """
        self.difficulty = min(difficulty, len(TASKS))
        self.max_rounds = rounds
        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        self.audio_tool = AudioTool()
        self._wm = None

        # Episode state
        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self._clip_tokens: list[str] = []

    def set_tools(self, wm, textgen=None):
        """Set WM reference. TextGen not used but accepted for interface compat."""
        self._wm = wm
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

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_question()
        return torch.zeros(self.OBS_SIZE)

    def _generate_question(self):
        """Generate a discrimination question with audio clip."""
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

        # Context: question + audio preview (first few tokens)
        preview_len = min(8, len(self._clip_tokens))
        self.context_tokens = (["audio", "listen"] +
                               self._clip_tokens[:preview_len] +
                               task["question"])

        # Options: correct label + distractors
        self.correct_idx = random.randint(0, 4)
        self.options = []

        # Build distractor pool from all task labels
        all_labels = set()
        for t in available:
            all_labels.add(t["label_a"])
            all_labels.add(t["label_b"])
        distractors = [l for l in all_labels
                       if l != correct_label and l != wrong_label]
        # Always include the wrong answer from this task
        distractor_pool = [wrong_label] + distractors

        for i in range(5):
            if i == self.correct_idx:
                self.options.append(correct_label)
            else:
                if distractor_pool:
                    self.options.append(distractor_pool.pop(0))
                else:
                    self.options.append(wrong_label)

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens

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

        info = {
            "correct": correct,
            "accuracy": accuracy,
            "clip_len": len(self._clip_tokens),
        }

        if not done:
            self._generate_question()

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
