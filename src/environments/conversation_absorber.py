"""
Conversation Absorber — Selective knowledge absorption from conversations.

Takes conversation text (from any source — open-source models, datasets,
human input), segments it, evaluates each segment's quality using the AN,
and selectively absorbs high-value segments into the WM.

The AN acts as a quality gate: only conversation patterns it rates as
valuable get written to the WM. Over time, this improves the model's
structural capabilities (grammar, concept organization, reasoning) as
the WM accumulates high-quality patterns that the AN references.

Flow:
  1. Receive conversation text (list of exchanges)
  2. Segment into candidate sequences
  3. AN evaluates each segment's quality via WM triangulation
  4. High-scoring segments get observe_sequence'd into the WM
  5. Low-scoring segments are discarded

This is NOT factual teaching — the WM already gets facts from
direct data sources. This is structural/behavioral learning from
observing how other models organize and present information.
"""

import torch
import torch.nn.functional as F
from collections import Counter


class ConversationAbsorber:
    """Selectively absorbs conversation patterns into a WM.

    Uses an AN trained on ResponseQualityEnv to evaluate conversation
    segments before absorption. Only high-quality segments are written
    to the WM.
    """

    def __init__(self, wm, an, quality_threshold: float = 0.6,
                 absorption_rate: float = 1.0):
        """
        Args:
            wm: TokenGraphWorldModel to absorb into
            an: Trained AN (from ResponseQualityEnv or similar)
            quality_threshold: minimum confidence to absorb (0-1)
            absorption_rate: probability of absorbing even high-quality
                segments (for stochastic exploration)
        """
        self.wm = wm
        self.an = an
        self.quality_threshold = quality_threshold
        self.absorption_rate = absorption_rate

        self.segments_seen = 0
        self.segments_absorbed = 0
        self.segments_rejected = 0
        self.quality_scores: list[float] = []

    def tokenize_conversation(self, text: str) -> list[list[str]]:
        """Split conversation text into segments (token sequences)."""
        segments = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            # Strip speaker labels if present
            if ":" in line[:20]:
                line = line.split(":", 1)[1].strip()
            tokens = []
            for word in line.split():
                clean = word.strip(".,!?;:'\"()[]")
                if clean:
                    # Basic plural normalization
                    if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
                        tokens.append(clean[:-1])
                    else:
                        tokens.append(clean)
            if len(tokens) >= 3:  # skip very short fragments
                segments.append(tokens)
        return segments

    def evaluate_segment(self, segment: list[str]) -> float:
        """Score a conversation segment's quality using the AN.

        Returns a quality score between 0 and 1.
        Higher = more valuable for absorption.
        """
        self.wm.reset_memory()

        # Use the segment's own tokens as context (like gap detection)
        # The WM will give higher signal for segments containing
        # tokens it recognizes and patterns it's seen before
        context = segment[:5]  # first few tokens as context
        self.wm.observe_tokens(segment, read_only=True)

        # Build 5 "options" from the segment to evaluate
        # Option 0: the full segment (what we're evaluating)
        # Options 1-4: degraded versions (shuffled, truncated, noise)
        import random
        options = [segment]

        # Shuffled version
        shuffled = list(segment)
        random.shuffle(shuffled)
        options.append(shuffled)

        # Truncated version
        options.append(segment[:max(2, len(segment) // 2)])

        # First + last tokens only
        if len(segment) > 2:
            options.append([segment[0], segment[-1]])
        else:
            options.append(segment)

        # Random noise
        noise_words = ["jump", "blue", "fast", "purple", "sing"]
        options.append(random.sample(noise_words, min(3, len(noise_words))))

        state = self.wm.get_compact_state_tensor(
            options, context_tokens=context)

        with torch.no_grad():
            logits, value = self.an(state)
            probs = F.softmax(logits, dim=-1)

        # Quality score: how strongly the AN prefers the original
        # segment (option 0) over degraded versions
        original_prob = probs[0].item()

        # Also consider the value estimate as a quality signal
        quality = original_prob

        return quality

    def absorb_conversation(self, text: str) -> dict:
        """Process a conversation and selectively absorb high-quality segments.

        Returns stats about what was absorbed vs rejected.
        """
        import random

        segments = self.tokenize_conversation(text)
        absorbed = []
        rejected = []

        for segment in segments:
            self.segments_seen += 1
            quality = self.evaluate_segment(segment)
            self.quality_scores.append(quality)

            if quality >= self.quality_threshold:
                # Stochastic absorption gate
                if random.random() < self.absorption_rate:
                    self.wm.observe_sequence(segment)
                    self.segments_absorbed += 1
                    absorbed.append({
                        "tokens": segment,
                        "quality": quality,
                    })
                else:
                    self.segments_rejected += 1
                    rejected.append({
                        "tokens": segment,
                        "quality": quality,
                        "reason": "stochastic_skip",
                    })
            else:
                self.segments_rejected += 1
                rejected.append({
                    "tokens": segment,
                    "quality": quality,
                    "reason": "below_threshold",
                })

        return {
            "total_segments": len(segments),
            "absorbed": len(absorbed),
            "rejected": len(rejected),
            "absorbed_segments": absorbed,
            "rejected_segments": rejected,
            "avg_quality": (sum(s["quality"] for s in absorbed) /
                           max(len(absorbed), 1)),
        }

    def get_stats(self) -> dict:
        """Return cumulative absorption stats."""
        return {
            "total_seen": self.segments_seen,
            "total_absorbed": self.segments_absorbed,
            "total_rejected": self.segments_rejected,
            "absorption_rate": (self.segments_absorbed /
                               max(self.segments_seen, 1)),
            "avg_quality": (sum(self.quality_scores) /
                           max(len(self.quality_scores), 1)),
        }
