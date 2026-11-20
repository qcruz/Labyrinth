"""
World Model v1 — Self-organizing graph knowledge store.

A graph of concept nodes connected by weighted edges. The graph is NOT trained
via backpropagation — it self-organizes through Hebbian learning and competitive
node allocation in response to observations.

The action network is the only component with a loss function. It learns to
READ from this evolving knowledge structure.

Architecture:
    Input Observation
        ↓
    Input Encoder (small MLP, maps obs → node_dim content vector)
        ↓
    Activation: find top-K most similar nodes
        ↓
    Hebbian Update: strengthen edges between co-activated nodes
    Content Update: nudge activated nodes toward input
    Competitive Allocation: recycle dead nodes for novel inputs
    Decay: recency and edge strength decay over time
        ↓
    State Tensor: flatten node content + metadata + edges → action network

Each node tracks:
    content     — 32d embedding of what this concept represents
    recency     — exponential decay since last activation (1.0 = just fired)
    stability   — how settled this node is (low variance in recent updates)
    fire_count  — total times this node has been activated
    activation  — current firing level (similarity to latest input)

Each edge tracks:
    strength    — Hebbian weight (co-activation history)
    recency     — when this edge last strengthened
    cofire      — total co-activation count

Update rules (no backprop):
    Hebbian:     edge[i,j] += lr * activation[i] * activation[j]
    Content:     node[i] += gate * (input - node[i])  where gate ∝ similarity
    Competitive: if max_similarity < threshold, recycle least-used node
    Decay:       recency *= decay_rate, edge_strength *= edge_decay
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphWorldModel(nn.Module):
    """
    Self-organizing graph world model.

    Only the input encoder has trainable parameters. Everything else
    is updated via Hebbian rules during observe().
    """

    def __init__(
        self,
        num_nodes: int = 32,
        node_dim: int = 32,
        obs_dim: int = 16,
        top_k: int = 6,
        hebbian_lr: float = 0.05,
        content_lr: float = 0.02,
        decay_rate: float = 0.995,
        edge_decay: float = 0.999,
        novelty_threshold: float = 0.3,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_dim = node_dim
        self.obs_dim = obs_dim
        self.top_k = top_k
        self.hebbian_lr = hebbian_lr
        self.content_lr = content_lr
        self.decay_rate = decay_rate
        self.edge_decay = edge_decay
        self.novelty_threshold = novelty_threshold

        # ── Input encoder (only trainable component) ──
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim),
        )

        # ── Node state (NOT nn.Parameters — self-organizing) ──
        # Initialize with small random vectors so nodes start differentiated
        self.register_buffer("node_content", torch.randn(num_nodes, node_dim) * 0.1)
        self.register_buffer("node_recency", torch.zeros(num_nodes))
        self.register_buffer("node_stability", torch.ones(num_nodes))  # 1.0 = maximally stable
        self.register_buffer("node_fire_count", torch.zeros(num_nodes))
        self.register_buffer("node_activation", torch.zeros(num_nodes))

        # Running mean of update magnitudes (for stability tracking)
        self.register_buffer("_update_ema", torch.zeros(num_nodes))

        # ── Edge state ──
        self.register_buffer("edge_strength", torch.zeros(num_nodes, num_nodes))
        self.register_buffer("edge_recency", torch.zeros(num_nodes, num_nodes))
        self.register_buffer("edge_cofire", torch.zeros(num_nodes, num_nodes))

        # ── Bookkeeping ──
        self.register_buffer("step_counter", torch.tensor(0, dtype=torch.long))
        self.register_buffer("total_observations", torch.tensor(0, dtype=torch.long))

    def output_size(self) -> int:
        """Size of the state tensor exposed to the action network."""
        content = self.num_nodes * self.node_dim       # what each concept encodes
        metadata = self.num_nodes * 4                  # recency, stability, fire_count_norm, activation
        edges = self.num_nodes * self.num_nodes        # edge strengths
        return content + metadata + edges

    def get_state_tensor(self) -> torch.Tensor:
        """
        Flatten the full graph state into a fixed-size vector.
        The action network reads this to decide what to do.
        """
        with torch.no_grad():
            # Normalize fire counts to [0, 1]
            max_fires = self.node_fire_count.max().clamp(min=1.0)
            fire_norm = self.node_fire_count / max_fires

            # Normalize edge strengths to [0, 1] via sigmoid
            edge_norm = torch.sigmoid(self.edge_strength)

            return torch.cat([
                self.node_content.flatten(),          # num_nodes * node_dim
                self.node_recency,                    # num_nodes
                self.node_stability,                  # num_nodes
                fire_norm,                            # num_nodes
                self.node_activation,                 # num_nodes
                edge_norm.flatten(),                  # num_nodes^2
            ])

    def observe(self, observation: torch.Tensor) -> None:
        """
        Incorporate a new observation into the graph.
        All updates are Hebbian / competitive — no backprop.
        """
        if observation.dim() > 1:
            observation = observation.squeeze(0)
        obs = observation[:self.obs_dim]

        self.step_counter += 1
        self.total_observations += 1

        # ── 1. Encode input ──
        with torch.no_grad():
            encoded = self.encoder(obs)
            # L2 normalize for cosine similarity
            encoded_norm = F.normalize(encoded.unsqueeze(0), dim=1).squeeze(0)

        # ── 2. Compute similarity to all nodes ──
        node_norms = F.normalize(self.node_content, dim=1)
        similarities = (node_norms @ encoded_norm)  # cosine similarity, (num_nodes,)

        # Store activations
        self.node_activation = similarities.clamp(min=0)

        # ── 3. Select top-K activated nodes ──
        k = min(self.top_k, self.num_nodes)
        top_vals, top_idx = similarities.topk(k)

        # ── 4. Content update: nudge activated nodes toward input ──
        for rank, i in enumerate(top_idx):
            i = i.item()
            sim = top_vals[rank].item()

            # Gate: higher similarity = smaller update (already close)
            # Lower similarity in top-K = larger update (needs to learn)
            gate = self.content_lr * max(0.1, 1.0 - sim)

            delta = encoded - self.node_content[i]
            self.node_content[i] += gate * delta

            # Track update magnitude for stability
            update_mag = delta.norm().item() * gate
            alpha = 0.1
            self._update_ema[i] = alpha * update_mag + (1 - alpha) * self._update_ema[i]
            self.node_stability[i] = 1.0 / (1.0 + self._update_ema[i] * 10)

            # Update metadata
            self.node_recency[i] = 1.0
            self.node_fire_count[i] += 1

        # ── 5. Hebbian edge update: co-activated nodes wire together ──
        for ri, i in enumerate(top_idx):
            for rj, j in enumerate(top_idx):
                i_val, j_val = i.item(), j.item()
                if i_val != j_val:
                    # Strength grows with co-activation
                    delta_edge = self.hebbian_lr * top_vals[ri].item() * top_vals[rj].item()
                    self.edge_strength[i_val, j_val] += delta_edge
                    self.edge_recency[i_val, j_val] = 1.0
                    self.edge_cofire[i_val, j_val] += 1

        # ── 6. Competitive allocation: recycle dead nodes for novel inputs ──
        best_sim = similarities.max().item()
        if best_sim < self.novelty_threshold:
            # This input is very different from anything we know
            # Find the least-used node and repurpose it
            # Prefer nodes with low fire count AND low recency
            recycle_score = self.node_fire_count + self.node_recency * 100
            victim = recycle_score.argmin().item()

            self.node_content[victim] = encoded.clone()
            self.node_recency[victim] = 1.0
            self.node_stability[victim] = 0.0  # brand new, unstable
            self.node_fire_count[victim] = 1
            self._update_ema[victim] = 0.5

            # Clear victim's edges
            self.edge_strength[victim, :] = 0
            self.edge_strength[:, victim] = 0
            self.edge_recency[victim, :] = 0
            self.edge_recency[:, victim] = 0
            self.edge_cofire[victim, :] = 0
            self.edge_cofire[:, victim] = 0

        # ── 7. Global decay ──
        self.node_recency *= self.decay_rate
        self.edge_recency *= self.decay_rate
        self.edge_strength *= self.edge_decay

        # Clamp edge strengths to prevent runaway
        self.edge_strength.clamp_(-5.0, 5.0)

    def reset_memory(self) -> None:
        """
        Soft reset between episodes.
        Clears transient state (activations, recency) but preserves
        learned concepts and edges. Knowledge persists across episodes.
        """
        self.node_recency.zero_()
        self.node_activation.zero_()
        self.edge_recency.zero_()
        self.step_counter.zero_()

    def hard_reset(self) -> None:
        """Full reset — wipe all learned knowledge. Use between experiments."""
        self.node_content.normal_(0, 0.1)
        self.node_recency.zero_()
        self.node_stability.fill_(1.0)
        self.node_fire_count.zero_()
        self.node_activation.zero_()
        self._update_ema.zero_()
        self.edge_strength.zero_()
        self.edge_recency.zero_()
        self.edge_cofire.zero_()
        self.step_counter.zero_()
        self.total_observations.zero_()

    def get_diagnostics(self) -> dict:
        """Return metrics about world model state for logging."""
        with torch.no_grad():
            # Concept similarity (lower = more specialized)
            norms = F.normalize(self.node_content, dim=1)
            sim_matrix = norms @ norms.t()
            mask = ~torch.eye(self.num_nodes, dtype=torch.bool, device=sim_matrix.device)
            concept_sim = sim_matrix[mask].mean().item()

            # Active nodes (fired at least once)
            active_nodes = (self.node_fire_count > 0).sum().item()

            # Edge density (fraction of edges with meaningful strength)
            edge_active = (self.edge_strength.abs() > 0.01).float()
            # Exclude diagonal
            edge_active.fill_diagonal_(0)
            max_edges = self.num_nodes * (self.num_nodes - 1)
            edge_density = edge_active.sum().item() / max_edges

            # Average stability
            avg_stability = self.node_stability.mean().item()

            # Node utilization spread (are all nodes being used equally?)
            if self.node_fire_count.sum() > 0:
                fire_dist = self.node_fire_count / self.node_fire_count.sum()
                utilization_entropy = -(fire_dist * (fire_dist + 1e-10).log()).sum().item()
                max_entropy = math.log(self.num_nodes)
                utilization_spread = utilization_entropy / max_entropy  # 1.0 = perfectly spread
            else:
                utilization_spread = 0.0

        return {
            "concept_norm_mean": self.node_content.norm(dim=1).mean().item(),
            "concept_norm_std": self.node_content.norm(dim=1).std().item(),
            "concept_similarity": concept_sim,
            "relation_density": edge_density,
            "memory_utilization": active_nodes / self.num_nodes,
            "active_nodes": active_nodes,
            "avg_stability": avg_stability,
            "utilization_spread": utilization_spread,
            "total_observations": self.total_observations.item(),
            "edge_strength_mean": self.edge_strength.abs().mean().item(),
        }

    def concept_specialization_loss(self) -> torch.Tensor:
        """
        Not used for training (no backprop), but provided for API compatibility.
        Returns zero tensor.
        """
        return torch.tensor(0.0)
