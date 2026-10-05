"""
Action Network — Actor-Critic with component attention.

The compact state tensor has distinct semantic components:
  - Plain embedding mean (node_dim)
  - Activation-weighted embedding mean (node_dim)
  - Graph metadata (4 dims)
  - Relevance/triangulation scores (num_options dims)

The AN learns attention weights over these components so it can focus
on the most informative signal for the current context. For example,
when triangulation gives a clean signal, the AN can upweight relevance
scores and downweight noisy embeddings.

Shared trunk reads the attended state, then splits into:
  - Policy head: action logits (actor)
  - Value head: scalar state value estimate (critic)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionNetwork(nn.Module):
    """
    Actor-Critic network with component attention.

    Input: flattened world model tensor (fixed size)
    Output: action logits + scalar value estimate

    The component_splits parameter defines the semantic boundaries
    in the state tensor. The AN learns to attend across these components.
    """

    def __init__(self, input_size: int, num_actions: int, hidden_size: int = 128,
                 component_splits: list[int] | None = None):
        super().__init__()
        self.num_actions = num_actions
        self.input_size = input_size

        # Define component boundaries
        # Default: treat the whole input as one component (backwards compatible)
        if component_splits is not None:
            self.component_splits = component_splits
        else:
            self.component_splits = [input_size]

        num_components = len(self.component_splits)
        self.num_components = num_components

        # Project each component to a common dimension for attention
        component_dim = hidden_size // 2
        self.component_dim = component_dim

        self.component_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(split_size, component_dim),
                nn.ReLU(),
            )
            for split_size in self.component_splits
        ])

        # Attention: learn what to focus on given what we see
        # Query comes from a summary of all components
        self.attn_query = nn.Linear(component_dim, component_dim)
        self.attn_key = nn.Linear(component_dim, component_dim)
        self.attn_scale = component_dim ** 0.5

        # Backbone operates on attended representation
        attended_size = component_dim * num_components
        self.backbone = nn.Sequential(
            nn.Linear(attended_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Policy head (actor)
        self.policy_head = nn.Linear(hidden_size, num_actions)

        # Value head (critic)
        self.value_head = nn.Linear(hidden_size, 1)

    def _split_and_attend(self, world_state: torch.Tensor) -> torch.Tensor:
        """Split state into components, apply attention, return attended repr."""
        # Handle batched or single input
        if world_state.dim() == 1:
            world_state = world_state.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False

        batch_size = world_state.shape[0]

        # Split into components
        components = torch.split(world_state, self.component_splits, dim=-1)

        # Project each component to common dim: (batch, num_components, component_dim)
        projected = torch.stack([
            proj(comp) for proj, comp in zip(self.component_projectors, components)
        ], dim=1)

        # Compute attention weights
        # Query: mean of all components (what context are we in?)
        query = self.attn_query(projected.mean(dim=1, keepdim=True))  # (batch, 1, dim)
        keys = self.attn_key(projected)  # (batch, num_components, dim)

        attn_scores = torch.bmm(query, keys.transpose(1, 2)) / self.attn_scale  # (batch, 1, num_comp)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch, 1, num_comp)

        # Apply attention: scale each component by its weight
        attended = projected * attn_weights.transpose(1, 2)  # (batch, num_comp, dim)

        # Flatten attended components
        result = attended.reshape(batch_size, -1)

        if squeeze:
            result = result.squeeze(0)

        return result

    def forward(self, world_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        attended = self._split_and_attend(world_state)
        features = self.backbone(attended)
        logits = self.policy_head(features)
        value = self.value_head(features)
        return logits, value.squeeze(-1)

    def get_attention_weights(self, world_state: torch.Tensor) -> torch.Tensor:
        """Return the component attention weights for inspection."""
        if world_state.dim() == 1:
            world_state = world_state.unsqueeze(0)

        components = torch.split(world_state, self.component_splits, dim=-1)
        projected = torch.stack([
            proj(comp) for proj, comp in zip(self.component_projectors, components)
        ], dim=1)

        query = self.attn_query(projected.mean(dim=1, keepdim=True))
        keys = self.attn_key(projected)
        attn_scores = torch.bmm(query, keys.transpose(1, 2)) / self.attn_scale
        return F.softmax(attn_scores, dim=-1).squeeze(0).squeeze(0)

    def select_action(self, world_state: torch.Tensor, epsilon: float = 0.1) -> int:
        """Epsilon-greedy action selection (uses policy head only)."""
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.num_actions, (1,)).item()
        with torch.no_grad():
            logits, _ = self.forward(world_state)
            return logits.argmax().item()
