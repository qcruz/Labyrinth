"""
Self-Teaching — AN→WM write capabilities.

Two modes:

1. SelfTeachingWrapper: Extends action space with deliberation actions.
   Actions 0..N-1 = answer, N..2N-1 = deliberate (write hypothesis to WM).
   Requires more training budget due to doubled action space.

2. WriteBackWrapper: Zero-architecture-change approach. After each answer,
   the AN's chosen answer gets written back to the WM as a teaching sequence.
   Correct answers reinforce knowledge. Wrong answers add noise. The AN
   doesn't know its answers are being written — the benefit (or harm)
   emerges over the episode.
"""

import torch
from .base import Environment


class WriteBackWrapper(Environment):
    """
    Transparent write-back: AN answers are written to WM as teaching sequences.

    No action space change. After each answer step, writes [context + chosen_option]
    to the WM. Over an episode, correct answers reinforce the WM and improve
    subsequent answers. Wrong answers add noise.

    This tests the simplest form of AN→WM write: does feeding the AN's own
    outputs back into its knowledge store improve performance?
    """

    def __init__(self, base_env: Environment, wm,
                 write_on_correct_only: bool = False,
                 delay_until: int = 0,
                 confidence_threshold: float = 0.0,
                 write_weight: float = 0.1):
        self.base_env = base_env
        self.wm = wm
        self.write_on_correct_only = write_on_correct_only
        self.delay_until = delay_until  # don't write until this many problems seen
        self.confidence_threshold = confidence_threshold  # min softmax peak to write
        self.write_weight = write_weight  # weight multiplier for write-back edges
        self._last_confidence = 1.0  # set by training loop before step()
        self.writes_made = 0
        self.writes_skipped = 0  # skipped due to low confidence
        self.total_problems = 0
        self._global_problems = 0  # persists across resets for delay tracking

    def set_confidence(self, confidence: float):
        """Set the AN's softmax peak confidence for the current action."""
        self._last_confidence = confidence

    def reset(self) -> torch.Tensor:
        self.writes_made = 0
        self.writes_skipped = 0
        self.total_problems = 0
        return self.base_env.reset()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        # Get context and option BEFORE step (step may generate new problem)
        context = self.base_env.get_context_tokens()
        options = self.base_env.get_option_tokens()

        obs, reward, done, info = self.base_env.step(action)
        self.total_problems += 1
        self._global_problems += 1

        # Write back: context + chosen option → WM
        should_write = True
        if self._global_problems < self.delay_until:
            should_write = False
        if self.write_on_correct_only and not info.get("correct", False):
            should_write = False
        if self._last_confidence < self.confidence_threshold:
            should_write = False

        if should_write and action < len(options):
            hypothesis = context + options[action]
            self.wm.observe_sequence(hypothesis, weight_multiplier=self.write_weight)
            self.writes_made += 1
        elif action < len(options):
            self.writes_skipped += 1

        self._last_confidence = 1.0  # reset after use
        info["writes_made"] = self.writes_made
        info["writes_skipped"] = self.writes_skipped
        return obs, reward, done, info

    def get_problem_tokens(self) -> list[str]:
        return self.base_env.get_problem_tokens()

    def get_option_tokens(self) -> list[list[str]]:
        return self.base_env.get_option_tokens()

    def get_context_tokens(self) -> list[str]:
        return self.base_env.get_context_tokens()

    def obs_size(self) -> int:
        return self.base_env.obs_size()

    def num_actions(self) -> int:
        return self.base_env.num_actions()

    def render(self, screen=None) -> None:
        self.base_env.render(screen)


class SelfTeachingWrapper(Environment):
    """
    Wraps any token-based environment with deliberation actions.

    Extended action space: [answer_0..answer_N, deliberate_0..deliberate_N]
    """

    def __init__(self, base_env: Environment, wm,
                 max_deliberations: int = 3,
                 deliberation_cost: float = 0.1,
                 write_weight: float = 0.1):
        self.base_env = base_env
        self.wm = wm
        self.max_deliberations = max_deliberations
        self.deliberation_cost = deliberation_cost
        self.write_weight = write_weight
        self.eval_mode = False  # set True during evaluation

        self.base_actions = base_env.num_actions()
        self.deliberations_used = 0
        self.deliberation_history: list[int] = []

        # Track per-episode stats
        self.total_deliberations = 0
        self.total_problems = 0

    def reset(self) -> torch.Tensor:
        self.deliberations_used = 0
        self.deliberation_history = []
        return self.base_env.reset()

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        n = self.base_actions

        if action < n:
            # Answer action — pass through to base env
            obs, reward, done, info = self.base_env.step(action)

            # Track stats
            info["deliberations"] = self.deliberations_used
            info["deliberation_history"] = list(self.deliberation_history)
            self.total_problems += 1
            self.total_deliberations += self.deliberations_used

            # Reset deliberation state for next problem
            self.deliberations_used = 0
            self.deliberation_history = []

            return obs, reward, done, info

        else:
            # Deliberation action — write hypothesis to WM
            option_idx = action - n

            if self.deliberations_used >= self.max_deliberations:
                # Over budget — force random answer, small penalty
                obs, reward, done, info = self.base_env.step(option_idx)
                info["deliberations"] = self.deliberations_used
                info["forced_answer"] = True
                self.total_problems += 1
                self.total_deliberations += self.deliberations_used
                self.deliberations_used = 0
                self.deliberation_history = []
                return obs, reward - self.deliberation_cost, done, info

            # Write hypothesis: context + selected option
            # During eval, still write — this IS the capability being tested
            context = self.base_env.get_context_tokens()
            options = self.base_env.get_option_tokens()
            if option_idx < len(options):
                hypothesis = context + options[option_idx]
                self.wm.observe_sequence(hypothesis, weight_multiplier=self.write_weight)
                # Re-activate so get_compact_state_tensor reflects the write
                token_ids = [self.wm.vocab[t] for t in hypothesis
                             if t in self.wm.vocab]
                self.wm.activate(token_ids)

            self.deliberations_used += 1
            self.deliberation_history.append(option_idx)

            # Return intermediate step — not done, small negative reward
            obs = torch.zeros(self.base_env.obs_size())
            info = {
                "phase": "deliberation",
                "deliberations": self.deliberations_used,
                "hypothesis_option": option_idx,
            }
            return obs, -self.deliberation_cost, False, info

    def get_problem_tokens(self) -> list[str]:
        return self.base_env.get_problem_tokens()

    def get_option_tokens(self) -> list[list[str]]:
        return self.base_env.get_option_tokens()

    def get_context_tokens(self) -> list[str]:
        return self.base_env.get_context_tokens()

    def obs_size(self) -> int:
        return self.base_env.obs_size()

    def num_actions(self) -> int:
        return self.base_actions * 2  # answer + deliberate

    def render(self, screen=None) -> None:
        self.base_env.render(screen)

    def avg_deliberations(self) -> float:
        """Average deliberations per problem."""
        if self.total_problems == 0:
            return 0.0
        return self.total_deliberations / self.total_problems
