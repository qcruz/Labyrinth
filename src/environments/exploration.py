"""
Exploration — Train the AN to seek and try novel actions.

The AN is rewarded for action diversity: trying each available control
token at least once gives a large bonus. Repetition gives a small penalty.
This creates an intrinsic novelty-seeking bias that persists across all
domains — when new control tokens appear, the AN naturally tries them.

This is a FOUNDATIONAL training environment. It should run from the
earliest training phase to establish exploration behavior before
task-specific learning begins.

Score = coverage: fraction of available controls used at least once.
"""

import random
import torch
from .control_env import (
    ControlEnv, ALL_CONTROL_TOKENS,
    CTRL_SUBMIT, CTRL_GENERATE, CTRL_REVIEW,
    CTRL_OPTION_STATE,
)


class ExplorationEnv(ControlEnv):
    """
    Exploration training via control token diversity reward.

    Each episode: N steps with varying context. The AN picks control
    tokens. First use of each unique control = +1.0 bonus.
    Repeated use = -0.1. Episode ends at max_steps.

    All enabled controls are available without prerequisite gates
    (no think-before-optionState requirement). Submit does not end
    the episode. Generate works without TextGen.
    """

    def __init__(self, max_steps: int = 20):
        super().__init__(max_steps=max_steps)
        self._used_controls: set[str] = set()
        self._available_at_start: int = 0
        self._dummy_options = ["alpha", "beta", "gamma", "delta", "epsilon"]
        self._dummy_correct: int = 0

    def _is_control_available(self, token: str) -> bool:
        """All enabled controls are available — no prerequisite gates."""
        return True

    def _on_reset(self):
        self._used_controls = set()
        self._available_at_start = len(self._available_controls())
        self._new_context()

    def _new_context(self):
        """Generate a random context stimulus from WM vocab."""
        if self._wm and self._wm.vocab:
            vocab_tokens = [t for t in self._wm.vocab
                           if len(t) > 1 and t not in ALL_CONTROL_TOKENS
                           and not t.startswith("<")]
            if vocab_tokens:
                sample = random.sample(vocab_tokens, min(5, len(vocab_tokens)))
                self.context_tokens = sample
                self.working_buffer = list(sample)
                return
        self.context_tokens = ["explore", "try", "new", "actions"]
        self.working_buffer = list(self.context_tokens)

    # ── Override control actions for safe exploration ──

    def _do_generate(self, info: dict) -> float:
        """Generate works even without TextGen — fills buffer with context."""
        if self._textgen and hasattr(self._textgen, 'generate') and self._textgen._trained:
            return super()._do_generate(info)
        self.output_buffer = list(self.context_tokens[:5])
        info["generated"] = self.output_buffer
        return 0.0

    def _get_content_options(self) -> tuple[list[str], int]:
        """Provide dummy content options for optionState exploration."""
        self._dummy_correct = random.randint(0, len(self._dummy_options) - 1)
        return list(self._dummy_options), self._dummy_correct

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        """Dummy content selection — small reward for correct pick."""
        correct = (idx == self._dummy_correct)
        info["correct"] = correct
        return 0.5 if correct else -0.2

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        chosen = self.options[action] if action < len(self.options) else self.options[0]
        is_control = chosen in ALL_CONTROL_TOKENS

        # Intercept submit — handle entirely here to avoid ending the episode
        if chosen == CTRL_SUBMIT:
            self.step_count += 1
            info = {"control": chosen, "step": self.step_count,
                    "explore_submit": True, "confidence": self._get_confidence()}
            reward = 0.0
            if chosen not in self._used_controls:
                reward += 1.0
                self._used_controls.add(chosen)
                info["novel_action"] = True
            else:
                reward += -0.1
                info["novel_action"] = False
            self._new_context()
            self._refresh_options()
            done = self.step_count >= self.max_steps
            if done:
                self._on_done(info)
            return torch.zeros(self.OBS_SIZE), reward, done, info

        # All other actions go through base class
        obs, reward, done, info = super().step(action)

        # Novelty bonus for control token actions (not content selection)
        if is_control:
            if chosen not in self._used_controls:
                reward += 1.0
                self._used_controls.add(chosen)
                info["novel_action"] = True
            else:
                reward += -0.1
                info["novel_action"] = False

        # New context each step to keep stimuli varied
        if not done:
            self._new_context()
            self._refresh_options()

        return obs, reward, done, info

    def _on_done(self, info):
        coverage = len(self._used_controls) / max(self._available_at_start, 1)
        info["coverage"] = coverage
        info["unique_actions"] = len(self._used_controls)
        info["score"] = coverage
        info["accuracy"] = coverage
