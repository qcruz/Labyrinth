"""
Action Network — Actor-Critic with shared backbone.

Shared trunk reads the world model tensor, then splits into:
  - Policy head: action logits (actor)
  - Value head: scalar state value estimate (critic)

The value head provides a learned baseline that dramatically reduces
variance in policy gradient updates compared to raw REINFORCE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionNetwork(nn.Module):
    """
    Actor-Critic network: world_model_state → (action_logits, state_value).

    Input: flattened world model tensor (fixed size)
    Output: action logits + scalar value estimate
    """

    def __init__(self, input_size: int, num_actions: int, hidden_size: int = 128,
                 component_splits: list[int] | None = None):
        super().__init__()
        self.num_actions = num_actions

        # component_splits accepted for API compat but not used in forward pass
        self.component_splits = component_splits

        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Policy head (actor)
        self.policy_head = nn.Linear(hidden_size, num_actions)

        # Value head (critic)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, world_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        features = self.backbone(world_state)
        logits = self.policy_head(features)
        value = self.value_head(features)
        return logits, value.squeeze(-1)

    def select_action(self, world_state: torch.Tensor, epsilon: float = 0.1) -> int:
        """Epsilon-greedy action selection (uses policy head only)."""
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.num_actions, (1,)).item()
        with torch.no_grad():
            logits, _ = self.forward(world_state)
            return logits.argmax().item()
