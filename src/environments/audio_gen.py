"""
Audio Generation — AN reproduces audio clips token-by-token.

TextFidelity pattern applied to audio: the AN observes a short audio
clip through the WM, then must reproduce it by selecting audio tokens
one at a time. Scored on exact token match against the original.

Tests whether the AN can internalize and reproduce waveform patterns
from WM signal alone — the purest test of audio understanding.

Episode structure:
  1. Audio clip generated and observed through WM
  2. AN calls <generate> to get candidate audio tokens
  3. AN writes tokens to build reproduction
  4. AN calls <submit> — scored on exact match

Requires WM via set_tools(). TextGen not used — candidates come from
the audio token vocabulary directly.
"""

import random
import torch
from .base import Environment
from ..tools.audio_tool import AudioTool, level_to_token


CTRL_SUBMIT = "<submit>"
CTRL_GENERATE = "<generate>"

STEP_PENALTY = -0.02
FORCED_SUBMIT_REWARD = -0.3
MAX_STEPS = 20


class AudioGenEnv(Environment):
    """
    Audio reproduction — AN rebuilds audio clips token by token.

    The AN sees a clip's tokens through the WM, then must reconstruct
    them via generate→write→submit. Uses the same scaffold reduction
    pattern as TextFidelity.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 10

    def __init__(self, clip_len: int = 10, max_steps: int = MAX_STEPS,
                 max_content_options: int = 8, auto_generate: bool = False,
                 difficulty: int = 1):
        """
        Args:
            clip_len: number of audio tokens to reproduce
            max_steps: safety net step limit
            max_content_options: max audio tokens shown per step
            auto_generate: if True, candidates always available (scaffold)
            difficulty: 1=simple patterns, 2=varied, 3=complex
        """
        self.clip_len = clip_len
        self.max_steps = max_steps
        self.max_content_options = max_content_options
        self.auto_generate = auto_generate
        self.difficulty = difficulty

        self.audio_tool = AudioTool()
        self._wm = None

        # Episode state
        self.target_tokens: list[str] = []
        self.context_tokens: list[str] = []
        self.output_buffer: list[str] = []
        self.options: list[str] = []
        self.correct_idx: int = 0
        self.step_count: int = 0
        self.generated: bool = False
        self._content_candidates: list[str] = []

    def set_tools(self, wm, textgen=None):
        self._wm = wm
        if self._wm:
            for token in self.audio_tool.get_vocab_tokens():
                if token not in self._wm.vocab:
                    self._wm.observe_sequence([token])
            for ct in [CTRL_SUBMIT, CTRL_GENERATE]:
                if ct not in self._wm.vocab:
                    self._wm.observe_sequence([ct])

    def reset(self) -> torch.Tensor:
        self.output_buffer = []
        self.step_count = 0
        self.generated = False
        self._content_candidates = []

        # Generate target audio clip
        clip_samples = self._generate_clip()
        full_tokens = self.audio_tool.samples_to_tokens(clip_samples)

        # Take clip_len tokens as the target
        if len(full_tokens) > self.clip_len:
            start = random.randint(0, len(full_tokens) - self.clip_len)
            self.target_tokens = full_tokens[start:start + self.clip_len]
        else:
            self.target_tokens = full_tokens

        # Context: "reproduce" marker + first few tokens as hint
        hint_len = max(2, self.clip_len // 3)
        self.context_tokens = (["audio", "reproduce"] +
                               self.target_tokens[:hint_len])

        # Observe full clip through WM
        if self._wm:
            self._wm.observe_tokens(self.target_tokens, read_only=True)

        self._refresh_options()
        return torch.zeros(self.OBS_SIZE)

    def _generate_clip(self) -> list[float]:
        """Generate an audio clip based on difficulty."""
        at = self.audio_tool

        if self.difficulty <= 1:
            # Simple: single tones, silence, basic patterns
            ctype = random.choice(["sine", "silence", "beep"])
            if ctype == "sine":
                freq = random.choice([261.6, 440.0, 523.3])
                return at.generate_sine(freq, 0.5)
            elif ctype == "silence":
                return at.generate_silence(0.4)
            else:
                return at.generate_beep(440.0, 0.1, 0.1, 3)

        elif self.difficulty <= 2:
            # Medium: sweeps, two-tone, varied frequencies
            ctype = random.choice(["sine", "beep", "sweep", "two_tone"])
            if ctype == "sine":
                freq = random.uniform(200, 800)
                return at.generate_sine(freq, random.uniform(0.3, 0.8))
            elif ctype == "beep":
                freq = random.uniform(300, 700)
                return at.generate_beep(freq, 0.1, 0.1, random.randint(2, 4))
            elif ctype == "sweep":
                return at.generate_sweep(200, 800, 0.6)
            else:
                return at.generate_two_tone(330, 440, 0.5)

        else:
            # Hard: mixed patterns, dynamic changes
            ctype = random.choice(["ascending", "loud_soft", "complex"])
            if ctype == "ascending":
                samples = []
                for f in [261.6, 329.6, 392.0, 523.3]:
                    samples.extend(at.generate_sine(f, 0.15))
                return samples
            elif ctype == "loud_soft":
                s1 = at.generate_sine(440, 0.3, 0.9)
                s2 = at.generate_sine(440, 0.3, 0.15)
                return s1 + s2
            else:
                s1 = at.generate_sine(330, 0.2)
                s2 = at.generate_silence(0.1)
                s3 = at.generate_sine(440, 0.2)
                return s1 + s2 + s3

    def _refresh_options(self):
        options = []

        if self.auto_generate and not self._content_candidates:
            self._populate_candidates()
            self.generated = True

        if self.generated and self._content_candidates:
            exclude = set(self.output_buffer[-3:]) | {CTRL_SUBMIT, CTRL_GENERATE}
            for t in self._content_candidates:
                if t not in exclude or t.startswith("a"):
                    # Allow audio tokens even if recently used (repetition is normal)
                    options.append(t)
                if len(options) >= self.max_content_options:
                    break

        if not self.auto_generate and not self.generated:
            options.append(CTRL_GENERATE)

        if len(self.output_buffer) >= 1:
            options.append(CTRL_SUBMIT)

        # Ensure some audio tokens are always available as fallback
        all_audio = self.audio_tool.get_vocab_tokens()
        for t in all_audio:
            if t not in options and len(options) < self.max_content_options + 4:
                options.append(t)

        self.options = options

        # Correct index: next target token
        best_idx, best_score = 0, -1.0
        next_idx = len(self.output_buffer)
        next_target = (self.target_tokens[next_idx]
                       if next_idx < len(self.target_tokens) else None)

        for i, opt in enumerate(self.options):
            if opt == next_target:
                best_idx = i
                best_score = 999.0
                break
            if (opt == CTRL_SUBMIT
                    and len(self.output_buffer) >= len(self.target_tokens)):
                score = 0.8
            elif opt == CTRL_GENERATE and not self.generated:
                score = 0.6
            else:
                score = 0.0
            if score > best_score:
                best_score = score
                best_idx = i

        self.correct_idx = best_idx

    def _populate_candidates(self):
        """Build candidate list from WM signal + audio vocabulary."""
        candidates = []

        # WM pivot candidates based on recent context
        context = list(self.context_tokens[-5:])
        if self.output_buffer:
            context = self.output_buffer[-5:]

        if self._wm:
            try:
                pivots = self._wm.find_pivot_candidates(context, k=12)
                for token, _ in pivots:
                    if (token.startswith("a") and token[1:].isdigit()
                            and token not in candidates):
                        candidates.append(token)
                    if len(candidates) >= 8:
                        break
            except Exception:
                pass

        # Always include the correct next token (for learning signal)
        next_idx = len(self.output_buffer)
        if next_idx < len(self.target_tokens):
            correct = self.target_tokens[next_idx]
            if correct not in candidates:
                candidates.insert(0, correct)

        # Fill with audio vocabulary
        all_audio = self.audio_tool.get_vocab_tokens()
        random.shuffle(all_audio)
        for t in all_audio:
            if t not in candidates:
                candidates.append(t)
            if len(candidates) >= 12:
                break

        self._content_candidates = candidates

    def get_problem_tokens(self) -> list[str]:
        parts = list(self.context_tokens)
        if self.output_buffer:
            parts.append("→")
            parts.extend(self.output_buffer[-4:])
        return parts

    def get_option_tokens(self) -> list[list[str]]:
        return [[opt] for opt in self.options]

    def get_context_tokens(self) -> list[str]:
        return self.get_problem_tokens()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        correct = (action == self.correct_idx)
        info = {"correct": correct, "step": self.step_count,
                "chosen": chosen, "num_options": len(self.options),
                "buffer_len": len(self.output_buffer)}

        self.step_count += 1
        reward = STEP_PENALTY
        done = False

        if chosen == CTRL_GENERATE:
            self._populate_candidates()
            self.generated = True
            info["action"] = "generate"
            self._refresh_options()

        elif chosen == CTRL_SUBMIT:
            reward = self._score(info)
            done = True

        else:
            self.output_buffer.append(chosen)
            info["action"] = "write"
            reward = 0.0

            if self.auto_generate:
                self._content_candidates = []
                self._refresh_options()
            else:
                self._refresh_options()

        if not done and self.step_count >= self.max_steps:
            self._score(info)
            info["action"] = "forced_submit"
            reward = FORCED_SUBMIT_REWARD
            done = True

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def _score(self, info: dict) -> float:
        predicted = self.output_buffer
        truth = self.target_tokens

        info["output"] = " ".join(predicted)
        info["target"] = " ".join(truth)

        if not predicted:
            info["exact_match"] = 0.0
            return 0.0

        n = min(len(predicted), len(truth))
        exact = sum(1 for i in range(n) if predicted[i] == truth[i])
        exact_rate = exact / max(len(truth), 1)

        # Proximity match: tokens within ±1 level count as partial
        close = 0
        for i in range(n):
            p_level = int(predicted[i][1:]) if predicted[i].startswith("a") else -99
            t_level = int(truth[i][1:]) if truth[i].startswith("a") else -99
            if abs(p_level - t_level) <= 1:
                close += 1
        close_rate = close / max(len(truth), 1)

        info["exact_match"] = exact_rate
        info["close_match"] = close_rate
        info["exact_count"] = exact

        reward = exact_rate * 0.7 + close_rate * 0.3

        len_ratio = len(predicted) / max(len(truth), 1)
        if len_ratio < 0.3:
            reward = 0.0
        elif len_ratio < 0.8:
            reward *= len_ratio

        return reward

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
