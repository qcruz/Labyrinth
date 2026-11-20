"""
World Model v0 — Fixed-format knowledge store for continual learning.

The world model maintains internal knowledge structures that get updated
with observations, but always exposes a fixed-size tensor interface
that the action network can train on.

Internal components:
- Concept slots: fixed number of learned concept embeddings
- Relation matrix: pairwise relations between concepts
- Working memory: recent observation buffer
- Verbal context: text/label embedding slots
"""

import torch
import torch.nn as nn
import numpy as np


class WorldModel(nn.Module):
    """
    World model that accumulates knowledge and exposes a fixed tensor interface.

    The output tensor shape is always:
        (num_concept_slots * concept_dim) + (num_concept_slots^2) + (memory_len * obs_dim)
    This is flattened into a single vector that the action network reads.
    """

    def __init__(
        self,
        num_concept_slots: int = 16,
        concept_dim: int = 32,
        memory_len: int = 8,
        obs_dim: int = 16,
    ):
        super().__init__()
        self.num_concept_slots = num_concept_slots
        self.concept_dim = concept_dim
        self.memory_len = memory_len
        self.obs_dim = obs_dim

        # Concept registry — learned embeddings representing discovered concepts
        self.concepts = nn.Parameter(torch.randn(num_concept_slots, concept_dim) * 0.01)

        # Relation matrix — pairwise strengths between concepts
        self.relations = nn.Parameter(torch.zeros(num_concept_slots, num_concept_slots))

        # Working memory — circular buffer of recent observations
        self.register_buffer(
            "working_memory", torch.zeros(memory_len, obs_dim)
        )
        self.register_buffer(
            "memory_pointer", torch.tensor(0, dtype=torch.long)
        )

        # Self-attention over concept slots — lets action network focus on relevant concepts
        self.concept_attention = nn.MultiheadAttention(
            embed_dim=concept_dim, num_heads=1, batch_first=True
        )

        # Buffer for storing last attention weights (for diagnostics/visualization)
        self.register_buffer(
            "attention_weights", torch.zeros(num_concept_slots, num_concept_slots)
        )

        # Observation encoder — maps raw observations into concept-space updates
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, concept_dim),
        )

        # Concept update gate — controls how much new observations change concepts
        self.update_gate = nn.Sequential(
            nn.Linear(concept_dim * 2, num_concept_slots),
            nn.Sigmoid(),
        )

    def output_size(self) -> int:
        """Size of the fixed-format tensor exposed to the action network."""
        concepts_flat = self.num_concept_slots * self.concept_dim
        relations_flat = self.num_concept_slots ** 2
        memory_flat = self.memory_len * self.obs_dim
        return concepts_flat + relations_flat + memory_flat

    def get_state_tensor(self) -> torch.Tensor:
        """
        Produce the fixed-format tensor that the action network reads.
        This shape never changes, even as internal knowledge evolves.
        """
        with torch.no_grad():
            # Run self-attention over concept slots (transforms for output, does NOT modify stored params)
            concepts_input = self.concepts.unsqueeze(0)  # (1, num_slots, concept_dim)
            attended, attn_weights = self.concept_attention(
                concepts_input, concepts_input, concepts_input
            )
            attended = attended.squeeze(0)  # (num_slots, concept_dim)

            # Store attention weights for diagnostics
            self.attention_weights.copy_(attn_weights.squeeze(0))

            concepts_flat = attended.flatten()
            relations_flat = torch.sigmoid(self.relations).flatten()
            memory_flat = self.working_memory.flatten()
            return torch.cat([concepts_flat, relations_flat, memory_flat])

    def observe(self, observation: torch.Tensor) -> None:
        """
        Incorporate a new observation into the world model.
        Updates working memory and nudges concept slots.
        """
        # Ensure observation is the right shape
        if observation.dim() == 1:
            obs = observation.unsqueeze(0)
        else:
            obs = observation

        # Store in working memory (circular buffer)
        ptr = self.memory_pointer.item()
        self.working_memory[ptr] = obs[0, :self.obs_dim]
        self.memory_pointer = (self.memory_pointer + 1) % self.memory_len

        # Encode observation into concept space
        encoded = self.obs_encoder(obs[0, :self.obs_dim])

        # Compute update gates — which concept slots should absorb this info
        mean_concept = self.concepts.mean(dim=0)
        gate_input = torch.cat([encoded, mean_concept])
        gates = self.update_gate(gate_input)  # (num_concept_slots,)

        # Soft-update concept slots (detached from action net gradient)
        with torch.no_grad():
            for i in range(self.num_concept_slots):
                self.concepts.data[i] += gates[i] * 0.01 * (encoded - self.concepts.data[i])

    def reset_memory(self) -> None:
        """Clear working memory (between episodes, not between tasks)."""
        self.working_memory.zero_()
        self.memory_pointer.zero_()

    def concept_specialization_loss(self) -> torch.Tensor:
        """
        Orthogonality penalty encouraging concept slots to encode different things.
        Returns a differentiable scalar: mean of squared off-diagonal cosine similarities.
        """
        # Normalize concepts to unit length
        norms = self.concepts.norm(dim=1, keepdim=True).clamp(min=1e-8)
        normed = self.concepts / norms

        # Pairwise cosine similarity matrix
        sim_matrix = normed @ normed.t()  # (num_slots, num_slots)

        # Mask out diagonal, compute mean of squared off-diagonal elements
        mask = ~torch.eye(self.num_concept_slots, dtype=torch.bool, device=sim_matrix.device)
        off_diag = sim_matrix[mask]
        return (off_diag ** 2).mean()

    def get_diagnostics(self) -> dict:
        """Return metrics about world model state for logging."""
        # Average cosine similarity between concept slots (lower = more specialized)
        with torch.no_grad():
            norms = self.concepts.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
            normed = self.concepts.data / norms
            sim_matrix = normed @ normed.t()
            mask = ~torch.eye(self.num_concept_slots, dtype=torch.bool, device=sim_matrix.device)
            concept_sim = sim_matrix[mask].mean().item()

        return {
            "concept_norm_mean": self.concepts.data.norm(dim=1).mean().item(),
            "concept_norm_std": self.concepts.data.norm(dim=1).std().item(),
            "relation_density": (torch.sigmoid(self.relations) > 0.5).float().mean().item(),
            "memory_utilization": (self.working_memory.abs().sum(dim=1) > 0).float().mean().item(),
            "concept_similarity": concept_sim,
        }
