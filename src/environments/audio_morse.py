"""
Audio Morse Decode — Beep patterns encode letters, agent decodes.

Morse code is represented as audio tokens: short beeps (dit) and long
beeps (dah) separated by silence. The agent observes the tokenized
waveform through the WM and must identify which letter was encoded.

This bridges audio understanding and symbolic reasoning — the agent
must learn that specific temporal patterns of tone/silence map to
specific letters. A stepping stone toward speech recognition.

Difficulty levels:
  1: Single letters E, T, I, A, N, M (1-2 elements only)
  2: Full alphabet A-Z
  3: Numbers 0-9 + letters
  4: Short words (2-3 letter combinations)

Episode structure:
  1. Morse pattern generated as audio tokens via AudioTool
  2. Agent observes tokens through WM
  3. Agent selects the correct letter/number from options
  4. Reward for correct identification
"""

import random
import torch
from .base import Environment
from ..tools.audio_tool import AudioTool


# Morse code mapping
MORSE_CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".",
    "F": "..-.", "G": "--.", "H": "....", "I": "..", "J": ".---",
    "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-",
    "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--",
    "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--",
    "4": "....-", "5": ".....", "6": "-....", "7": "--...",
    "8": "---..", "9": "----.",
}

# Simple letters for difficulty 1 (1-2 morse elements)
SIMPLE_LETTERS = ["E", "T", "I", "A", "N", "M"]

# Frequency and timing for morse audio generation
MORSE_FREQ = 600.0  # Hz
DIT_DURATION = 0.08  # seconds
DAH_DURATION = 0.24  # 3x dit
ELEMENT_GAP = 0.08   # gap between dits/dahs within a letter
LETTER_GAP = 0.24    # gap between letters in a word


class AudioMorseEnv(Environment):
    """
    Morse code decoding from audio tokens.

    The agent hears beep patterns and identifies the encoded symbol.
    Bridges audio pattern recognition and symbolic understanding.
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
            for t in ["morse", "decode", "letter", "number"]:
                if t not in self._wm.vocab:
                    self._wm.observe_sequence([t])

    def reset(self) -> torch.Tensor:
        self.round = 0
        self.correct_count = 0
        self.total_count = 0
        self._generate_question()
        return torch.zeros(self.OBS_SIZE)

    def _morse_to_audio(self, morse_str: str) -> list[float]:
        """Convert a morse string (e.g., '.-') to audio samples."""
        at = self.audio_tool
        samples = []
        for i, element in enumerate(morse_str):
            if element == ".":
                samples.extend(at.generate_sine(MORSE_FREQ, DIT_DURATION))
            elif element == "-":
                samples.extend(at.generate_sine(MORSE_FREQ, DAH_DURATION))
            # Gap between elements (not after last)
            if i < len(morse_str) - 1:
                samples.extend(at.generate_silence(ELEMENT_GAP))
        return samples

    def _word_to_audio(self, word: str) -> list[float]:
        """Convert a word to morse audio (with letter gaps)."""
        at = self.audio_tool
        samples = []
        for i, letter in enumerate(word):
            if letter.upper() in MORSE_CODE:
                samples.extend(self._morse_to_audio(MORSE_CODE[letter.upper()]))
                if i < len(word) - 1:
                    samples.extend(at.generate_silence(LETTER_GAP))
        return samples

    def _get_candidate_pool(self) -> list[str]:
        """Get the pool of possible answers based on difficulty."""
        if self.difficulty <= 1:
            return list(SIMPLE_LETTERS)
        elif self.difficulty <= 2:
            return list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        elif self.difficulty <= 3:
            return list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        else:
            # Short words
            return ["GO", "NO", "OK", "HI", "AT", "IN", "ON", "UP",
                    "IT", "IS", "TO", "AN", "SO", "ME", "DO", "BE",
                    "SOS", "THE", "AND", "FOR", "ARE", "NOT", "CAT"]

    def _generate_question(self):
        pool = self._get_candidate_pool()
        target = random.choice(pool)

        # Generate morse audio
        if len(target) == 1:
            samples = self._morse_to_audio(MORSE_CODE[target])
        else:
            samples = self._word_to_audio(target)

        tokens = self.audio_tool.samples_to_tokens(samples)

        # Observe through WM
        if self._wm:
            self._wm.observe_tokens(tokens, read_only=True)

        # Context
        preview = tokens[:min(10, len(tokens))]
        self.context_tokens = ["morse", "decode"] + preview

        # Build options
        distractors = [c for c in pool if c != target]
        random.shuffle(distractors)
        self.correct_idx = random.randint(0, 4)

        self.options = []
        d_iter = iter(distractors)
        for i in range(5):
            if i == self.correct_idx:
                self.options.append(target)
            else:
                self.options.append(next(d_iter))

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
