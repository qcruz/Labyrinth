"""
Audio Tool — Generalized audio tokenization via raw waveform quantization.

Converts any audio waveform into discrete tokens using:
  1. Resample to low sample rate (8kHz default)
  2. Frame averaging (group samples into frames)
  3. Mu-law compression (perceptual dynamic range)
  4. Quantize to N discrete levels → tokens "a0", "a1", ..., "a15"

This is domain-agnostic: works for speech, music, noise, any audio.
Token sequences feed directly into the WM as co-occurrence patterns.

Start with very simple, short audio (sine waves, beeps) and scale up.
Higher-level features (pitch detection, spectral analysis) can be
layered on later if needed, but the base representation is raw waveform.

Synthesis: token sequences → audio (inverse quantization → waveform)
Analysis: audio → token sequences (quantization)
"""

import math
import os
import struct
import wave
from typing import Optional


# Default parameters — tuned for short, simple audio
DEFAULT_SAMPLE_RATE = 8000       # low rate keeps sequences short
DEFAULT_FRAME_SIZE = 100         # samples per frame → 80 frames/sec at 8kHz
DEFAULT_NUM_LEVELS = 16          # 4-bit quantization → tokens a0..a15
DEFAULT_MU = 255                 # mu-law compression parameter


def mu_law_encode(x: float, mu: int = DEFAULT_MU) -> float:
    """Mu-law compression: [-1, 1] → [-1, 1] with logarithmic scaling."""
    return math.copysign(math.log1p(mu * abs(x)) / math.log1p(mu), x)


def mu_law_decode(y: float, mu: int = DEFAULT_MU) -> float:
    """Inverse mu-law: [-1, 1] → [-1, 1]."""
    return math.copysign((math.pow(1 + mu, abs(y)) - 1) / mu, y)


def quantize(value: float, num_levels: int = DEFAULT_NUM_LEVELS) -> int:
    """Quantize a [-1, 1] value to integer bin [0, num_levels-1]."""
    # Map [-1, 1] to [0, num_levels-1]
    normalized = (value + 1.0) / 2.0  # [0, 1]
    level = int(normalized * (num_levels - 1) + 0.5)
    return max(0, min(num_levels - 1, level))


def dequantize(level: int, num_levels: int = DEFAULT_NUM_LEVELS) -> float:
    """Inverse quantize: bin → [-1, 1] value."""
    return (level / max(num_levels - 1, 1)) * 2.0 - 1.0


def level_to_token(level: int) -> str:
    """Convert quantization level to token string."""
    return f"a{level}"


def token_to_level(token: str) -> Optional[int]:
    """Parse an audio token back to its level. Returns None if not valid."""
    if token.startswith("a") and token[1:].isdigit():
        return int(token[1:])
    return None


class AudioTool:
    """
    Internal audio tool for the agent.

    Tokenizes raw audio waveforms into discrete tokens via mu-law
    quantization. Synthesizes audio from token sequences. Domain-agnostic:
    handles any audio input.
    """

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE,
                 frame_size: int = DEFAULT_FRAME_SIZE,
                 num_levels: int = DEFAULT_NUM_LEVELS,
                 mu: int = DEFAULT_MU):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.num_levels = num_levels
        self.mu = mu
        self.frames_per_second = sample_rate / frame_size

    def get_vocab_tokens(self) -> list[str]:
        """Return all possible audio tokens."""
        return [level_to_token(i) for i in range(self.num_levels)]

    # ── Analysis: audio → tokens ──

    def samples_to_tokens(self, samples: list[float]) -> list[str]:
        """Convert raw audio samples [-1, 1] to token sequence.

        Groups samples into frames, averages each frame, applies mu-law
        compression, quantizes to discrete level, returns token list.
        """
        tokens = []
        for i in range(0, len(samples), self.frame_size):
            frame = samples[i:i + self.frame_size]
            if not frame:
                break
            # Frame average (RMS would also work, but mean preserves sign)
            avg = sum(frame) / len(frame)
            compressed = mu_law_encode(avg, self.mu)
            level = quantize(compressed, self.num_levels)
            tokens.append(level_to_token(level))
        return tokens

    def wav_to_tokens(self, wav_path: str) -> list[str]:
        """Read a WAV file and convert to tokens.

        Handles resampling if the WAV sample rate differs from ours.
        """
        samples = self._read_wav(wav_path)
        return self.samples_to_tokens(samples)

    # ── Synthesis: tokens → audio ──

    def tokens_to_samples(self, tokens: list[str]) -> list[float]:
        """Convert token sequence back to audio samples.

        Each token maps to one frame of audio. Inverse quantize + mu-law
        decode, then expand to frame_size samples with interpolation.
        """
        samples = []
        prev_value = 0.0
        for token in tokens:
            level = token_to_level(token)
            if level is None:
                continue
            compressed = dequantize(level, self.num_levels)
            value = mu_law_decode(compressed, self.mu)
            # Linear interpolation from previous value for smoother output
            for s in range(self.frame_size):
                t = s / self.frame_size
                sample = prev_value * (1 - t) + value * t
                samples.append(sample)
            prev_value = value
        return samples

    def tokens_to_wav(self, tokens: list[str], output_path: str):
        """Convert tokens to audio and write WAV file."""
        samples = self.tokens_to_samples(tokens)
        self._write_wav(samples, output_path)

    # ── Audio generation (simple waveforms for training) ──

    def generate_sine(self, freq: float, duration: float,
                      amplitude: float = 0.8) -> list[float]:
        """Generate a pure sine wave."""
        n_samples = int(duration * self.sample_rate)
        return [amplitude * math.sin(2 * math.pi * freq * i / self.sample_rate)
                for i in range(n_samples)]

    def generate_silence(self, duration: float) -> list[float]:
        """Generate silence."""
        return [0.0] * int(duration * self.sample_rate)

    def generate_beep(self, freq: float, on_time: float, off_time: float,
                      repeats: int = 3, amplitude: float = 0.8) -> list[float]:
        """Generate repeating beep pattern."""
        samples = []
        for _ in range(repeats):
            samples.extend(self.generate_sine(freq, on_time, amplitude))
            samples.extend(self.generate_silence(off_time))
        return samples

    def generate_sweep(self, freq_start: float, freq_end: float,
                       duration: float, amplitude: float = 0.8) -> list[float]:
        """Generate a frequency sweep (chirp)."""
        n_samples = int(duration * self.sample_rate)
        samples = []
        for i in range(n_samples):
            t = i / self.sample_rate
            progress = t / duration
            freq = freq_start + (freq_end - freq_start) * progress
            samples.append(amplitude * math.sin(2 * math.pi * freq * t))
        return samples

    def generate_two_tone(self, freq1: float, freq2: float,
                          duration: float, amplitude: float = 0.6) -> list[float]:
        """Generate two simultaneous tones (interval/chord)."""
        n_samples = int(duration * self.sample_rate)
        return [amplitude * (math.sin(2 * math.pi * freq1 * i / self.sample_rate) +
                             math.sin(2 * math.pi * freq2 * i / self.sample_rate)) / 2
                for i in range(n_samples)]

    # ── Training corpus generation ──

    def generate_training_sequences(self, n_sequences: int = 200) -> list[list[str]]:
        """Generate diverse audio token sequences for WM training.

        Creates simple audio patterns, tokenizes them, returns as
        token sequences ready for WM observation or TextGen training.
        """
        import random
        rng = random.Random(11111)
        sequences = []

        # Common musical frequencies (Hz)
        freqs = [261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9, 523.3]
        # C4, D4, E4, F4, G4, A4, B4, C5

        for _ in range(n_sequences):
            stype = rng.choice([
                "sine", "beep", "sweep", "two_tone",
                "silence", "loud_soft", "ascending", "descending",
            ])

            if stype == "sine":
                freq = rng.choice(freqs)
                dur = rng.uniform(0.3, 1.0)
                amp = rng.uniform(0.3, 0.9)
                samples = self.generate_sine(freq, dur, amp)

            elif stype == "beep":
                freq = rng.choice(freqs)
                on = rng.uniform(0.1, 0.3)
                off = rng.uniform(0.05, 0.2)
                reps = rng.randint(2, 5)
                samples = self.generate_beep(freq, on, off, reps)

            elif stype == "sweep":
                f1 = rng.choice(freqs[:4])
                f2 = rng.choice(freqs[4:])
                if rng.random() > 0.5:
                    f1, f2 = f2, f1  # descending sweep
                dur = rng.uniform(0.5, 1.5)
                samples = self.generate_sweep(f1, f2, dur)

            elif stype == "two_tone":
                f1 = rng.choice(freqs)
                f2 = rng.choice([f for f in freqs if f != f1])
                dur = rng.uniform(0.3, 1.0)
                samples = self.generate_two_tone(f1, f2, dur)

            elif stype == "silence":
                dur = rng.uniform(0.2, 0.5)
                samples = self.generate_silence(dur)

            elif stype == "loud_soft":
                freq = rng.choice(freqs)
                s1 = self.generate_sine(freq, 0.3, 0.9)
                s2 = self.generate_sine(freq, 0.3, 0.2)
                samples = s1 + s2

            elif stype == "ascending":
                samples = []
                for f in freqs[:rng.randint(4, 8)]:
                    samples.extend(self.generate_sine(f, 0.15))

            elif stype == "descending":
                samples = []
                for f in reversed(freqs[:rng.randint(4, 8)]):
                    samples.extend(self.generate_sine(f, 0.15))

            else:
                continue

            tokens = self.samples_to_tokens(samples)
            if len(tokens) >= 5:
                sequences.append(tokens)

        return sequences

    # ── WAV I/O ──

    def _read_wav(self, path: str) -> list[float]:
        """Read WAV file to float samples [-1, 1]."""
        with wave.open(path, "r") as wf:
            n_channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        # Convert to float samples
        samples = []
        if samp_width == 2:
            for i in range(0, len(raw), 2 * n_channels):
                val = struct.unpack_from("<h", raw, i)[0]
                samples.append(val / 32768.0)
        elif samp_width == 1:
            for i in range(0, len(raw), n_channels):
                val = raw[i]
                samples.append((val - 128) / 128.0)
        else:
            # Fallback: treat as 16-bit
            for i in range(0, len(raw), 2 * n_channels):
                if i + 1 < len(raw):
                    val = struct.unpack_from("<h", raw, i)[0]
                    samples.append(val / 32768.0)

        # Resample if needed (simple decimation for now)
        wav_rate = wave.open(path, "r").getframerate()
        if wav_rate != self.sample_rate:
            ratio = wav_rate / self.sample_rate
            resampled = []
            i = 0.0
            while int(i) < len(samples):
                resampled.append(samples[int(i)])
                i += ratio
            samples = resampled

        return samples

    def _write_wav(self, samples: list[float], path: str):
        """Write float samples to 16-bit WAV file."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".",
                    exist_ok=True)
        with wave.open(path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            for s in samples:
                clamped = max(-1.0, min(1.0, s))
                wf.writeframes(struct.pack("<h", int(clamped * 32767)))
