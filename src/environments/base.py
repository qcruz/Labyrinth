"""
Base environment interface. All training environments implement this.
"""

from abc import ABC, abstractmethod
import torch


class Environment(ABC):
    """Common interface for all continual learner environments."""

    @abstractmethod
    def reset(self) -> torch.Tensor:
        """Reset the environment and return initial observation tensor."""
        ...

    @abstractmethod
    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        """
        Take an action.
        Returns: (observation, reward, done, info)
        """
        ...

    @abstractmethod
    def obs_size(self) -> int:
        """Size of the observation vector."""
        ...

    @abstractmethod
    def num_actions(self) -> int:
        """Number of discrete actions available."""
        ...

    def get_context_tokens(self) -> list[str]:
        """Return the context tokens for WM triangulation (no trailing markers).
        Default: problem tokens minus the last token (the marker).
        Override in subclasses where more tokens should be stripped."""
        return self.get_problem_tokens()[:-1]

    def get_multi_hop_contexts(self) -> list[list[str]] | None:
        """Return context token lists for multi-hop reasoning.

        Returns None for single-hop environments (default).
        For multi-hop envs, returns a list where:
          - [0]: positional context for hop 0 (standard triangulation)
          - [1]: filter tokens for hop 1 (combined with pivot from hop 0)
          - [2]: filter tokens for hop 2 (combined with pivot from hop 1)
          - ...
        """
        return None

    @abstractmethod
    def render(self, screen=None) -> None:
        """Render the current state (pygame surface or matplotlib)."""
        ...
