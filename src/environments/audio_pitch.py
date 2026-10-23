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

Episode structure (control-token workflow):
  1. Agent observes reference clip tokens through WM context
  2. retrieve (optional) — pull WM neighbors for audio signal
  3. optionState — present N candidate clips as content options
  4. submit — AN selects matching clip, scored
  5. Advance to next round or end episode
"""

import random
import torch
from .control_env import (
    ControlEnv, CTRL_GENERATE, CTRL_REVIEW, CTRL_ABSORB, CTRL_SKIP,
)
from ..tools.audio_tool import AudioTool


class AudioPitchEnv(ControlEnv):
    """
    Pitch/pattern matching — identify the clip that matches a reference.
    Uses control-token workflow: retrieve → optionState → submit.
    """

    def __init__(self, difficulty: int = 1, rounds: int = 20,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=rounds * max_steps_per_round)
        self.difficulty = min(max(difficulty, 1), 4)
        self.max_rounds = rounds
        self.max_steps_per_round = max_steps_per_round

        self.audio_tool = AudioTool()

        self.round = 0
        self.correct_count = 0
        self.total_count = 0

        # Per-round state
        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

    def set_tools(self, wm, textgen=None, an=None):
        super().set_tools(wm, textgen, an)
        if self._wm:
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            for t in ["match", "pitch", "audio", "same", "different"]:
                if t not in self._wm.vocab:
                    self._wm.observe_sequence([t])

    def _on_reset(self):
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_question()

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
        """Build context and answer options from reference and candidates."""
        # Observe reference through WM
        if self._wm:
            self._wm.observe_tokens(ref_tokens, read_only=True)

        # Context: "match pitch" + reference preview
        preview = ref_tokens[:min(8, len(ref_tokens))]
        self.context_tokens = ["match", "pitch"] + preview
        self.working_buffer = list(self.context_tokens)
        self.output_buffer = []

        # Build answer options (correct at random position among candidates)
        n_distractors = min(4, len(distractor_generators))
        self._answer_correct_idx = random.randint(0, n_distractors)

        self._answer_options = []
        d_idx = 0
        for i in range(n_distractors + 1):
            if i == self._answer_correct_idx:
                # Correct match — show preview
                prev = match_tokens[:min(3, len(match_tokens))]
                self._answer_options.append(" ".join(prev))
            else:
                if d_idx < len(distractor_generators):
                    dtokens = distractor_generators[d_idx]()
                    prev = dtokens[:min(3, len(dtokens))]
                    self._answer_options.append(" ".join(prev))
                    d_idx += 1

    # ── ControlEnv hooks ──

    def _is_control_available(self, token: str) -> bool:
        """Disable generate/review/absorb/skip — pure MC selection."""
        if token in (CTRL_GENERATE, CTRL_REVIEW, CTRL_ABSORB, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        """Return candidate clip previews and correct index."""
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Score the match selection."""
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

        self.round += 1

        if self.round < self.max_rounds:
            self._generate_question()
        else:
            self.submitted = True  # end episode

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
            reward += -0.02  # step penalty
        return obs, reward, done, info
