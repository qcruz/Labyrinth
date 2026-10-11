"""
Focus Environment — AN learns to selectively reinforce text inputs.

Presents text segments one at a time. The AN has two actions:
  0 = skip (move to next segment)
  1 = focus (re-observe the segment, strengthening WM edges)

The AN pays a small cost for each focus action (to prevent reinforcing
everything indiscriminately). The reward comes from EXTERNAL evaluation —
the training loop measures whether focus decisions improve downstream
benchmark accuracy.

This environment does NOT assign reward itself. It returns 0 reward
for all actions. The calling code is responsible for providing reward
based on downstream task performance after a reading session.

The key observable: does the AN learn to focus on well-structured,
useful text and skip noise/garbage? And does this selective reinforcement
correlate with improved benchmark scores?

Usage:
    env = FocusEnv(segments)
    # AN reads through segments, choosing focus or skip
    # After reading session, evaluate on benchmarks
    # Score delta = signal for whether focus choices were good
"""

import torch
from .base import Environment


class FocusEnv(Environment):
    """
    Text reading environment with focus/skip actions.

    Each step presents a text segment. The AN chooses:
      0 = skip — move to next segment, no WM change
      1 = focus — re-observe segment in WM (strengthens edges)

    The WM must be passed in so focus actions can write to it.
    """

    OBS_SIZE = 32
    NUM_ACTIONS = 2  # skip, focus

    def __init__(self, segments: list[list[str]], wm,
                 focus_repeats: int = 3,
                 focus_cost: float = 0.05):
        """
        Args:
            segments: list of token sequences to read through
            wm: TokenGraphWorldModel to write to on focus
            focus_repeats: how many times to re-observe on focus
                (more repeats = stronger reinforcement)
            focus_cost: small negative reward per focus action
                (prevents reinforcing everything)
        """
        self.segments = segments
        self.wm = wm
        self.focus_repeats = focus_repeats
        self.focus_cost = focus_cost

        self.position = 0
        self.focus_count = 0
        self.skip_count = 0
        self.focused_segments: list[list[str]] = []
        self.skipped_segments: list[list[str]] = []

    def reset(self) -> torch.Tensor:
        self.position = 0
        self.focus_count = 0
        self.skip_count = 0
        self.focused_segments = []
        self.skipped_segments = []
        return torch.zeros(self.OBS_SIZE)

    def current_segment(self) -> list[str]:
        """Return the segment currently being presented."""
        if self.position < len(self.segments):
            return self.segments[self.position]
        return []

    def get_problem_tokens(self) -> list[str]:
        return self.current_segment()

    def get_option_tokens(self) -> list[list[str]]:
        """Options are the segment itself (for WM state building)."""
        seg = self.current_segment()
        # Present the segment as option 0, and empty/noise as others
        # so the WM can build a state tensor the AN can read
        options = [seg]
        # Pad to 5 options for compatibility with standard state tensor
        while len(options) < 5:
            options.append(["_pad"])
        return options

    def get_context_tokens(self) -> list[str]:
        """Use the segment's own tokens as context."""
        return self.current_segment()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        seg = self.current_segment()
        reward = 0.0

        if action == 1:  # focus
            # Re-observe the segment multiple times to strengthen edges
            for _ in range(self.focus_repeats):
                self.wm.observe_sequence(seg)
            self.focus_count += 1
            self.focused_segments.append(seg)
            reward = -self.focus_cost  # small cost
        else:  # skip
            self.skip_count += 1
            self.skipped_segments.append(seg)

        self.position += 1
        done = self.position >= len(self.segments)

        info = {
            "action": "focus" if action == 1 else "skip",
            "segment": seg,
            "focus_count": self.focus_count,
            "skip_count": self.skip_count,
            "position": self.position,
            "total_segments": len(self.segments),
        }

        return torch.zeros(self.OBS_SIZE), reward, done, info

    def get_stats(self) -> dict:
        """Return reading session stats."""
        total = self.focus_count + self.skip_count
        return {
            "total_read": total,
            "focused": self.focus_count,
            "skipped": self.skip_count,
            "focus_rate": self.focus_count / max(total, 1),
        }

    def obs_size(self) -> int:
        return self.OBS_SIZE

    def num_actions(self) -> int:
        return self.NUM_ACTIONS

    def render(self, screen=None) -> None:
        pass
