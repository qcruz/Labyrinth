"""
Reading Wrapper — Unified focus mechanism for knowledge curation.

Wraps any task environment and gives the AN one extra action: focus.
Focus calls observe_sequence() on the WM, reinforcing whatever content
is currently presented. The AN learns WHEN to focus through reward signal.

Three sources of focusable content:
  1. Reading segments — text from a pool (teaching data, articles, etc.)
  2. Answer reflection — the agent's own answer (context + chosen option)
     presented after each task step for optional reinforcement
  3. Task problems — the agent can abstain by focusing during a task

When reflect_on_answers=True, after each task answer the agent sees its
own answer as a segment and decides whether to commit it to the WM.
This subsumes write-back: correct answers get reinforced when the agent
learns to focus on them, wrong answers get skipped. The discrimination
ability emerges from training, not from a separate mechanism.

Action space: [0..N-1] = task answers, [N] = focus (reinforce content)
"""

import random
import torch
from .base import Environment


class ReadingWrapper(Environment):
    """
    Wraps a task env with a unified focus mechanism.

    The AN sees task problems, reading segments, and (optionally) its own
    answers. It must learn to answer tasks AND decide what to reinforce.
    Focus on correct answers = self-directed knowledge improvement.
    """

    def __init__(self, base_env: Environment, wm,
                 segments: list[list[str]] | None = None,
                 reading_frequency: float = 0.3,
                 focus_repeats: int = 3,
                 focus_cost: float = 0.1,
                 abstain_cost: float = 0.5,
                 reflect_on_answers: bool = False):
        """
        Args:
            base_env: The task environment
            wm: TokenGraphWorldModel
            segments: Text segments available for reading (optional)
            reading_frequency: Probability of presenting a text segment
                instead of a task problem (0-1). Only used if segments provided.
            focus_repeats: Times to re-observe on focus action
            focus_cost: Small penalty for focus action
            abstain_cost: Penalty for using focus action during a task problem
            reflect_on_answers: If True, after each task answer, present the
                agent's answer (context + chosen option) as a focusable segment.
                This is the unified focus + write-back mechanism.
        """
        self.base_env = base_env
        self.wm = wm
        self.segments = segments or []
        self.reading_frequency = reading_frequency if self.segments else 0.0
        self.focus_repeats = focus_repeats
        self.focus_cost = focus_cost
        self.abstain_cost = abstain_cost
        self.reflect_on_answers = reflect_on_answers

        self.base_actions = base_env.num_actions()
        self.focus_action = self.base_actions  # last action = focus

        # State tracking
        self.is_reading = False  # True when presenting text, False for task
        self.current_segment: list[str] = []
        self.focus_count = 0
        self.skip_count = 0
        self.task_count = 0
        self.focused_segments: list[list[str]] = []

        # Answer reflection tracking
        self._pending_reflection: list[str] | None = None
        self._is_reflection = False  # True when current segment is an answer
        self.reflection_focus_count = 0
        self.reflection_skip_count = 0

    def reset(self) -> torch.Tensor:
        self.focus_count = 0
        self.skip_count = 0
        self.task_count = 0
        self.focused_segments = []
        self._pending_reflection = None
        self._is_reflection = False
        self.reflection_focus_count = 0
        self.reflection_skip_count = 0
        obs = self.base_env.reset()
        self._decide_next()
        return obs

    def _decide_next(self):
        """Decide whether the next step is a reading, reflection, or task step."""
        # Pending reflection takes priority (always follows a task answer)
        if self._pending_reflection is not None:
            self.is_reading = True
            self._is_reflection = True
            self.current_segment = self._pending_reflection
            self._pending_reflection = None
            return

        self._is_reflection = False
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
        """Handle a reading step (text segment or answer reflection)."""
        if action == self.focus_action:
            # Focus: reinforce this segment in the WM
            for _ in range(self.focus_repeats):
                self.wm.observe_sequence(self.current_segment)
            self.focus_count += 1
            self.focused_segments.append(self.current_segment)
            if self._is_reflection:
                self.reflection_focus_count += 1
            reward = -self.focus_cost
            info = {
                "phase": "reflection" if self._is_reflection else "reading",
                "action": "focus",
                "segment": self.current_segment,
                "focus_count": self.focus_count,
            }
        else:
            # Any answer action during reading = skip
            self.skip_count += 1
            if self._is_reflection:
                self.reflection_skip_count += 1
            reward = 0.0
            info = {
                "phase": "reflection" if self._is_reflection else "reading",
                "action": "skip",
                "segment": self.current_segment,
                "skip_count": self.skip_count,
            }

        self._decide_next()
        # Reading/reflection steps don't count toward episode completion
        return torch.zeros(self.base_env.obs_size()), reward, False, info

    def _step_task(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """Handle a task step."""
        # Capture context + options BEFORE step (step may generate new problem)
        if self.reflect_on_answers and action != self.focus_action:
            context = self.base_env.get_context_tokens()
            options = self.base_env.get_option_tokens()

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
            # Queue answer reflection if enabled
            if self.reflect_on_answers and action != self.focus_action:
                if action < len(options):
                    self._pending_reflection = context + options[action]
            self._decide_next()

        return obs, reward, done, info

    def get_stats(self) -> dict:
        total_reading = self.focus_count + self.skip_count
        total_reflection = self.reflection_focus_count + self.reflection_skip_count
        return {
            "task_steps": self.task_count,
            "reading_steps": total_reading,
            "focused": self.focus_count,
            "skipped": self.skip_count,
            "focus_rate": self.focus_count / max(total_reading, 1),
            "reflection_focused": self.reflection_focus_count,
            "reflection_skipped": self.reflection_skip_count,
            "reflection_focus_rate": self.reflection_focus_count / max(total_reflection, 1),
        }

    def obs_size(self) -> int:
        return self.base_env.obs_size()

    def num_actions(self) -> int:
        return self.base_actions + 1  # task actions + focus

    def render(self, screen=None) -> None:
        self.base_env.render(screen)
