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

    @abstractmethod
    def render(self, screen=None) -> None:
        """Render the current state (pygame surface or matplotlib)."""
        ...
