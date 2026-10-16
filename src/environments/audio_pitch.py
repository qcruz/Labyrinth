"""
Audio Pitch Match — Hear a tone, pick the matching one.

The agent observes audio tokens from a reference clip, then must
identify which of several candidate clips matches the reference.
Tests whether the AN can discriminate between audio patterns purely
from tokenized waveform data flowing through the WM.

Difficulty levels:
  1: Match exact clip (same tokens) vs silence/different type
  2: Match frequency band (low/mid/high) — clips differ but same range
  3: Match pattern type (steady vs sweep vs beep) across frequencies
  4: Match amplitude level (loud vs soft) regardless of frequency

Episode structure:
  1. Agent observes reference clip tokens through WM
  2. Agent sees previews of N candidate clips
  3. Agent selects the matching clip
  4. Reward for correct match
"""

import random
import torch
from .base import Environment
from ..tools.audio_tool import AudioTool


class AudioPitchEnv(Environment):
    """
    Pitch/pattern matching — identify the clip that matches a reference.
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

        self.context_tokens: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0

    def set_tools(self, wm, textgen=None):
        self._wm = wm
        if self._wm:
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            for t in ["match", "pitch", "audio", "same", "different"]:
                if t not in self._wm.vocab:
                    self._wm.observe_sequence([t])

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_question()
        return torch.zeros(self.OBS_SIZE)

    def _generate_question(self):
        at = self.audio_tool

        if self.difficulty <= 1:
            self._gen_exact_match(at)
        elif self.difficulty <= 2:
            self._gen_band_match(at)
        elif self.difficulty <= 3:
            self._gen_pattern_match(at)
        else:
            self._gen_amplitude_match(at)

    def _gen_exact_match(self, at: AudioTool):
        """D1: Match exact clip vs completely different types."""
        freq = random.choice([261.6, 330.0, 440.0, 523.3])
        ref_samples = at.generate_sine(freq, 0.4)
        ref_tokens = at.samples_to_tokens(ref_samples)

        # Correct: same frequency, slightly different duration
        match_samples = at.generate_sine(freq, random.uniform(0.35, 0.45))
        match_tokens = at.samples_to_tokens(match_samples)

        # Distractors: completely different types
        distractor_generators = [
            lambda: at.samples_to_tokens(at.generate_silence(0.4)),
            lambda: at.samples_to_tokens(at.generate_beep(880, 0.1, 0.1, 3)),
            lambda: at.samples_to_tokens(at.generate_sweep(200, 800, 0.5)),
            lambda: at.samples_to_tokens(
                at.generate_sine(random.choice([880.0, 1200.0]), 0.4)),
        ]
        random.shuffle(distractor_generators)

        self._build_options(ref_tokens, match_tokens, distractor_generators)

    def _gen_band_match(self, at: AudioTool):
        """D2: Match frequency band (low/mid/high)."""
        bands = {
            "low": (200, 350),
            "mid": (400, 600),
            "high": (800, 1200),
        }
        target_band = random.choice(list(bands.keys()))
        lo, hi = bands[target_band]

        ref_freq = random.uniform(lo, hi)
        ref_tokens = at.samples_to_tokens(at.generate_sine(ref_freq, 0.4))

        match_freq = random.uniform(lo, hi)
        match_tokens = at.samples_to_tokens(at.generate_sine(match_freq, 0.4))

        other_bands = [b for b in bands if b != target_band]
        distractor_generators = []
        for b in other_bands:
            blo, bhi = bands[b]
            f = random.uniform(blo, bhi)
            distractor_generators.append(
                lambda f=f: at.samples_to_tokens(at.generate_sine(f, 0.4)))
        # Add non-tone distractors
        distractor_generators.append(
            lambda: at.samples_to_tokens(at.generate_silence(0.4)))
        distractor_generators.append(
            lambda: at.samples_to_tokens(at.generate_beep(440, 0.1, 0.1, 3)))
        random.shuffle(distractor_generators)

        self._build_options(ref_tokens, match_tokens, distractor_generators)

    def _gen_pattern_match(self, at: AudioTool):
        """D3: Match pattern type regardless of frequency."""
        patterns = {
            "steady": lambda f: at.generate_sine(f, 0.4),
            "beep": lambda f: at.generate_beep(f, 0.1, 0.1, 3),
            "sweep": lambda f: at.generate_sweep(f, f * 2, 0.5),
        }
        target_type = random.choice(list(patterns.keys()))
        ref_freq = random.uniform(300, 600)
        ref_tokens = at.samples_to_tokens(patterns[target_type](ref_freq))

        match_freq = random.uniform(300, 600)
        match_tokens = at.samples_to_tokens(patterns[target_type](match_freq))

        other_types = [t for t in patterns if t != target_type]
        distractor_generators = []
        for t in other_types:
            f = random.uniform(300, 600)
            distractor_generators.append(
                lambda t=t, f=f: at.samples_to_tokens(patterns[t](f)))
        distractor_generators.append(
            lambda: at.samples_to_tokens(at.generate_silence(0.4)))
        distractor_generators.append(
            lambda: at.samples_to_tokens(at.generate_two_tone(330, 440, 0.4)))
        random.shuffle(distractor_generators)

        self._build_options(ref_tokens, match_tokens, distractor_generators)

    def _gen_amplitude_match(self, at: AudioTool):
        """D4: Match amplitude level (loud vs soft)."""
        is_loud = random.random() < 0.5
        amp = random.uniform(0.7, 0.95) if is_loud else random.uniform(0.1, 0.25)

        ref_freq = random.uniform(300, 600)
        ref_tokens = at.samples_to_tokens(
            at.generate_sine(ref_freq, 0.4, amplitude=amp))

        match_freq = random.uniform(300, 600)
        match_amp = random.uniform(0.7, 0.95) if is_loud else random.uniform(0.1, 0.25)
        match_tokens = at.samples_to_tokens(
            at.generate_sine(match_freq, 0.4, amplitude=match_amp))

        # Distractors: opposite amplitude
        opp_amp_lo = 0.1 if is_loud else 0.7
        opp_amp_hi = 0.25 if is_loud else 0.95
        distractor_generators = []
        for _ in range(3):
            f = random.uniform(300, 600)
            a = random.uniform(opp_amp_lo, opp_amp_hi)
            distractor_generators.append(
                lambda f=f, a=a: at.samples_to_tokens(
                    at.generate_sine(f, 0.4, amplitude=a)))
        distractor_generators.append(
            lambda: at.samples_to_tokens(at.generate_silence(0.4)))
        random.shuffle(distractor_generators)

        self._build_options(ref_tokens, match_tokens, distractor_generators)

    def _build_options(self, ref_tokens: list[str],
                       match_tokens: list[str],
                       distractor_generators: list):
        """Build context and options from reference and candidates."""
        # Observe reference through WM
        if self._wm:
            self._wm.observe_tokens(ref_tokens, read_only=True)

        # Context: "match pitch" + reference preview
        preview = ref_tokens[:min(8, len(ref_tokens))]
        self.context_tokens = ["match", "pitch"] + preview

        # Build 5 options as label tokens representing each candidate
        # Each option shows a short preview of the candidate clip
        n_distractors = min(4, len(distractor_generators))
        self.correct_idx = random.randint(0, n_distractors)

        self.options = []
        d_idx = 0
        for i in range(n_distractors + 1):
            if i == self.correct_idx:
                # Correct match — show preview
                prev = match_tokens[:min(3, len(match_tokens))]
                self.options.append(" ".join(prev))
            else:
                if d_idx < len(distractor_generators):
                    dtokens = distractor_generators[d_idx]()
                    prev = dtokens[:min(3, len(dtokens))]
                    self.options.append(" ".join(prev))
                    d_idx += 1

    def get_problem_tokens(self) -> list[str]:
        return self.context_tokens

    def get_option_tokens(self) -> list[list[str]]:
        return [opt.split() for opt in self.options]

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
        info = {
            "correct": correct,
            "accuracy": self.correct_count / max(self.total_count, 1),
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
