"""
Reading Wrapper — Interleaves text reading into task training.

Wraps any task environment and periodically presents text segments
instead of task problems. The AN uses its normal action space plus
one extra action (focus) to decide whether to reinforce the segment.

The unified AN both answers questions AND curates its own knowledge.
Task accuracy provides the reward signal for both capabilities.

Action space: [0..N-1] = task answers, [N] = focus (reinforce text)

When a text segment is presented:
  - Any task answer action (0..N-1) = skip the segment
  - Action N = focus (re-observe segment, strengthen WM edges)
  - Small cost per focus to prevent spamming

When a task problem is presented:
  - Actions 0..N-1 = normal answer selection
  - Action N = treated as abstain (small penalty)

The AN learns when to focus because focused segments that contain
useful patterns lead to better task accuracy on subsequent problems.
"""

import random
import torch
from .base import Environment


class ReadingWrapper(Environment):
    """
    Wraps a task env and interleaves text reading opportunities.

    The AN sees either a task problem or a text segment. It must
    learn to answer tasks AND decide which text to reinforce.
    """

    def __init__(self, base_env: Environment, wm,
                 segments: list[list[str]],
                 reading_frequency: float = 0.3,
                 focus_repeats: int = 3,
                 focus_cost: float = 0.1,
                 abstain_cost: float = 0.5):
        """
        Args:
            base_env: The task environment (e.g., FactsQAEnv)
            wm: TokenGraphWorldModel
            segments: Text segments available for reading
            reading_frequency: Probability of presenting a text segment
                instead of a task problem (0-1)
            focus_repeats: Times to re-observe on focus action
            focus_cost: Small penalty for focus action
            abstain_cost: Penalty for using focus action during a task problem
        """
        self.base_env = base_env
        self.wm = wm
        self.segments = segments
        self.reading_frequency = reading_frequency
        self.focus_repeats = focus_repeats
        self.focus_cost = focus_cost
        self.abstain_cost = abstain_cost

        self.base_actions = base_env.num_actions()
        self.focus_action = self.base_actions  # last action = focus

        # State tracking
        self.is_reading = False  # True when presenting text, False for task
        self.current_segment: list[str] = []
        self.focus_count = 0
        self.skip_count = 0
        self.task_count = 0
        self.focused_segments: list[list[str]] = []

    def reset(self) -> torch.Tensor:
        self.focus_count = 0
        self.skip_count = 0
        self.task_count = 0
        self.focused_segments = []
        obs = self.base_env.reset()
        self._decide_next()
        return obs

    def _decide_next(self):
        """Decide whether the next step is a reading or task step."""
        if self.segments and random.random() < self.reading_frequency:
            self.is_reading = True
            self.current_segment = random.choice(self.segments)
        else:
            self.is_reading = False
            self.current_segment = []

    def get_problem_tokens(self) -> list[str]:
        if self.is_reading:
            return self.current_segment
        return self.base_env.get_problem_tokens()

    def get_option_tokens(self) -> list[list[str]]:
        if self.is_reading:
            # Present segment as the single meaningful option
            options = [self.current_segment]
            while len(options) < self.base_actions:
                options.append(["_pad"])
            return options
        return self.base_env.get_option_tokens()

    def get_context_tokens(self) -> list[str]:
        if self.is_reading:
            return self.current_segment
        return self.base_env.get_context_tokens()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        if self.is_reading:
            return self._step_reading(action)
        else:
            return self._step_task(action)

    def _step_reading(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle a reading step."""
        if action == self.focus_action:
            # Focus: reinforce this segment
            for _ in range(self.focus_repeats):
                self.wm.observe_sequence(self.current_segment)
            self.focus_count += 1
            self.focused_segments.append(self.current_segment)
            reward = -self.focus_cost
            info = {
                "phase": "reading",
                "action": "focus",
                "segment": self.current_segment,
                "focus_count": self.focus_count,
            }
        else:
            # Any answer action during reading = skip
            self.skip_count += 1
            reward = 0.0
            info = {
                "phase": "reading",
                "action": "skip",
                "segment": self.current_segment,
                "skip_count": self.skip_count,
            }

        self._decide_next()
        # Reading steps don't count toward episode completion
        # Return the base env's obs (unchanged)
        return torch.zeros(self.base_env.obs_size()), reward, False, info

    def _step_task(self, action: int) -> tuple[torch.Tensor, float, bool, info]:
        """Handle a task step."""
        if action == self.focus_action:
            # Focus action during task = abstain (penalty)
            # Still advance the task to prevent stalling
            obs, reward, done, info = self.base_env.step(
                random.randint(0, self.base_actions - 1))
            reward = -self.abstain_cost
            info["abstained"] = True
        else:
            obs, reward, done, info = self.base_env.step(action)

        self.task_count += 1
        info["phase"] = "task"
        info["focus_count"] = self.focus_count
        info["task_count"] = self.task_count

        if not done:
            self._decide_next()

        return obs, reward, done, info

    def get_stats(self) -> dict:
        total_reading = self.focus_count + self.skip_count
        return {
            "task_steps": self.task_count,
            "reading_steps": total_reading,
            "focused": self.focus_count,
            "skipped": self.skip_count,
            "focus_rate": self.focus_count / max(total_reading, 1),
        }

    def obs_size(self) -> int:
        return self.base_env.obs_size()

    def num_actions(self) -> int:
        return self.base_actions + 1  # task actions + focus

    def render(self, screen=None) -> None:
        self.base_env.render(screen)
