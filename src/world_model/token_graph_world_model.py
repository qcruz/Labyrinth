"""
World Model v2 — Token Graph.

An unbounded co-occurrence graph over discrete tokens. Every unique token
ever observed gets a permanent node. The only things that change over time
are edge weights between nodes and node metadata.

This is NOT a neural network — it is a pure data structure. There are no
trainable parameters. The action network learns to read from this structure.

Architecture:
    Token Sequence
        ↓
    observe_sequence(): create/strengthen nodes and edges
        ↓
    get_state_tensor(): activate input nodes, spread activation N hops,
                        collect top-K relevant nodes, flatten to fixed tensor
        ↓
    Action Network reads the fixed-size tensor

Node metadata:
    embedding   — fixed-dim vector derived from co-occurrence context
    frequency   — total times this token was observed
    recency     — decayed timestamp of last observation
    stability   — how much edge weights have changed recently

Edge metadata:
    weight      — co-occurrence strength (closer tokens = stronger)
    distance    — running average of positional distance in sequences
    count       — total co-occurrence count
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


class TokenGraphWorldModel(nn.Module):
    """
    Token co-occurrence graph world model.

    No trainable parameters. Pure data structure that grows with observations.
    Exposes a fixed-size tensor to the action network via subgraph activation.
    """

    def __init__(
        self,
        node_dim: int = 32,
        max_window_nodes: int = 64,
        context_window: int = 5,
        hops: int = 2,
        top_k_neighbors: int = 8,
        decay_rate: float = 0.999,
        edge_decay: float = 0.9999,
        obs_dim: int = 16,  # kept for API compat but not used directly
    ):
        super().__init__()
        self.node_dim = node_dim
        self.max_window_nodes = max_window_nodes  # K: fixed output window size
        self.context_window = context_window      # how far apart tokens connect
        self.hops = hops                          # spread activation depth
        self.top_k_neighbors = top_k_neighbors    # neighbors per hop
        self.decay_rate = decay_rate
        self.edge_decay = edge_decay
        self.obs_dim = obs_dim

        # ── Token vocabulary (grows unbounded) ──
        self.vocab: dict[str, int] = {}
        self.reverse_vocab: dict[int, str] = {}
        self.next_id: int = 0

        # ── Node data (lists, indexed by node_id) ──
        self._node_embedding: list[torch.Tensor] = []
        self._node_frequency: list[float] = []
        self._node_recency: list[float] = []
        self._node_stability: list[float] = []
        self._edge_weight_ema: list[float] = []  # for stability tracking

        # ── Edge data (sparse) ──
        # (node_i, node_j) → {weight, avg_distance, count}
        self._edges: dict[tuple[int, int], dict] = {}
        # Adjacency list for fast neighbor lookup: node_id → set of neighbor node_ids
        self._neighbors: dict[int, set[int]] = defaultdict(set)

        # ── Current activation state (set by activate()) ──
        self._activated_ids: list[int] = []
        self._activation_scores: dict[int, float] = {}

        # ── Sequence inverted index ──
        # token_id → set of sequence IDs that contained this token
        self._token_sequences: dict[int, set[int]] = defaultdict(set)
        # (token_id, position) → set of sequence IDs where token was at that position
        self._token_pos_sequences: dict[tuple[int, int], set[int]] = defaultdict(set)
        self._sequence_counter: int = 0

        # ── Bookkeeping ──
        self._timestamp: int = 0
        self._total_tokens_observed: int = 0

    def _get_or_create(self, token: str) -> int:
        """Get existing node ID or create a new one for this token."""
        if token in self.vocab:
            return self.vocab[token]

        node_id = self.next_id
        self.next_id += 1
        self.vocab[token] = node_id
        self.reverse_vocab[node_id] = token

        # Initialize node
        # Embedding starts random — will be refined by context over time
        self._node_embedding.append(torch.randn(self.node_dim) * 0.1)
        self._node_frequency.append(0.0)
        self._node_recency.append(0.0)
        self._node_stability.append(0.5)
        self._edge_weight_ema.append(0.0)

        return node_id

    def observe_sequence(self, tokens: list[str]) -> None:
        """
        Feed a sequence of tokens. Build/strengthen nodes and edges.
        This is the primary learning mechanism — no backprop needed.
        """
        self._timestamp += 1
        self._sequence_counter += 1
        seq_id = self._sequence_counter
        token_ids = []

        for i, token in enumerate(tokens):
            node_id = self._get_or_create(token)
            self._node_frequency[node_id] += 1
            self._node_recency[node_id] = 1.0
            self._total_tokens_observed += 1
            self._token_sequences[node_id].add(seq_id)
            self._token_pos_sequences[(node_id, i)].add(seq_id)
            token_ids.append(node_id)

            # Connect to nearby tokens in the sequence
            start = max(0, i - self.context_window)
            end = min(len(tokens), i + self.context_window + 1)

            for j in range(start, end):
                if i == j:
                    continue
                other_id = self._get_or_create(tokens[j])
                distance = abs(i - j)
                weight = 1.0 / distance  # closer = stronger

                edge_key = (node_id, other_id)
                if edge_key in self._edges:
                    edge = self._edges[edge_key]
                    old_count = edge["count"]
                    edge["avg_distance"] = (edge["avg_distance"] * old_count + distance) / (old_count + 1)
                    edge["weight"] += weight
                    edge["count"] += 1
                else:
                    self._edges[edge_key] = {
                        "weight": weight,
                        "avg_distance": float(distance),
                        "count": 1,
                    }
                    self._neighbors[node_id].add(other_id)
                    self._neighbors[other_id].add(node_id)

        # Update embeddings based on co-occurrence context
        self._update_embeddings(token_ids)

        # Global decay
        self._apply_decay()

    def _update_embeddings(self, token_ids: list[int]) -> None:
        """
        Update node embeddings based on their neighbors' embeddings.
        Tokens appearing in similar contexts should develop similar embeddings.
        Uses neighbor index for O(neighbors) instead of O(all_edges).
        """
        lr = 0.01
        for node_id in set(token_ids):
            neighbors = self._neighbors.get(node_id, set())
            if not neighbors:
                continue

            neighbor_sum = torch.zeros(self.node_dim)
            total_weight = 0.0

            for nb_id in neighbors:
                # Check both edge directions
                w = 0.0
                e1 = self._edges.get((node_id, nb_id))
                if e1:
                    w += e1["weight"]
                e2 = self._edges.get((nb_id, node_id))
                if e2:
                    w += e2["weight"]
                if w > 0:
                    neighbor_sum += self._node_embedding[nb_id] * w
                    total_weight += w

            if total_weight > 0:
                context_mean = neighbor_sum / total_weight
                delta = context_mean - self._node_embedding[node_id]
                old_mag = self._edge_weight_ema[node_id]
                new_mag = delta.norm().item()
                self._edge_weight_ema[node_id] = 0.1 * new_mag + 0.9 * old_mag
                self._node_stability[node_id] = 1.0 / (1.0 + self._edge_weight_ema[node_id] * 10)

                self._node_embedding[node_id] += lr * delta

    def _apply_decay(self) -> None:
        """Apply recency decay to nodes and edges."""
        for i in range(len(self._node_recency)):
            self._node_recency[i] *= self.decay_rate

        keys_to_prune = []
        for key, edge in self._edges.items():
            edge["weight"] *= self.edge_decay
            if edge["weight"] < 1e-6 and edge["count"] < 3:
                keys_to_prune.append(key)

        for key in keys_to_prune:
            del self._edges[key]
            src, dst = key
            # Only remove from neighbor index if no edge exists in either direction
            if (dst, src) not in self._edges:
                self._neighbors.get(src, set()).discard(dst)
                self._neighbors.get(dst, set()).discard(src)

    def activate(self, token_ids: list[int]) -> None:
        """
        Activate nodes for the given token IDs and spread activation.
        Populates self._activated_ids with the top-K most relevant nodes.
        """
        self._activation_scores = {}

        # Seed activation from input tokens
        for tid in token_ids:
            if tid < len(self._node_frequency):
                self._activation_scores[tid] = 1.0

        # Spread activation N hops
        for hop in range(self.hops):
            new_scores: dict[int, float] = {}
            decay_per_hop = 0.5  # activation weakens each hop

            # Confidence-based hop depth: high-frequency nodes spread less
            for node_id, score in list(self._activation_scores.items()):
                freq = self._node_frequency[node_id] if node_id < len(self._node_frequency) else 0
                # High-confidence nodes: fewer effective hops needed
                confidence = min(freq / 100.0, 1.0)
                hop_strength = score * decay_per_hop * (1.0 - 0.5 * confidence)

                # Find neighbors
                neighbors = self._get_top_neighbors(node_id)
                for neighbor_id, edge_weight in neighbors:
                    activation = hop_strength * min(edge_weight, 5.0) / 5.0
                    if neighbor_id in new_scores:
                        new_scores[neighbor_id] = max(new_scores[neighbor_id], activation)
                    else:
                        new_scores[neighbor_id] = activation

            # Merge new activations (take max, don't accumulate)
            for nid, nscore in new_scores.items():
                if nid in self._activation_scores:
                    self._activation_scores[nid] = max(self._activation_scores[nid], nscore)
                else:
                    self._activation_scores[nid] = nscore

        # Select top-K activated nodes
        sorted_nodes = sorted(self._activation_scores.items(), key=lambda x: -x[1])
        self._activated_ids = [nid for nid, _ in sorted_nodes[:self.max_window_nodes]]

    def _get_top_neighbors(self, node_id: int) -> list[tuple[int, float]]:
        """Get top-K neighbors by edge weight."""
        nb_ids = self._neighbors.get(node_id, set())
        neighbors: list[tuple[int, float]] = []

        for nb_id in nb_ids:
            w = 0.0
            e1 = self._edges.get((node_id, nb_id))
            if e1:
                w += e1["weight"]
            e2 = self._edges.get((nb_id, node_id))
            if e2:
                w += e2["weight"]
            if w > 0:
                neighbors.append((nb_id, w))

        neighbors.sort(key=lambda x: -x[1])
        return neighbors[:self.top_k_neighbors]

    def output_size(self) -> int:
        """Size of the fixed-format tensor exposed to the action network."""
        # Per activated node: embedding + frequency + recency + stability + activation_score
        per_node = self.node_dim + 4
        # Pairwise edge weights between activated nodes
        pairwise = self.max_window_nodes * self.max_window_nodes
        return self.max_window_nodes * per_node + pairwise

    def get_state_tensor(self) -> torch.Tensor:
        """
        Flatten the activated subgraph into a fixed-size tensor.
        Always returns the same size regardless of total graph size.
        """
        K = self.max_window_nodes
        per_node = self.node_dim + 4

        # Initialize output tensor
        node_data = torch.zeros(K * per_node)
        edge_data = torch.zeros(K * K)

        # Fill in activated nodes
        for slot_idx, node_id in enumerate(self._activated_ids):
            if slot_idx >= K:
                break

            offset = slot_idx * per_node

            # Embedding
            node_data[offset:offset + self.node_dim] = self._node_embedding[node_id]

            # Metadata (normalized)
            max_freq = max(max(self._node_frequency) if self._node_frequency else 1.0, 1.0)
            node_data[offset + self.node_dim] = self._node_frequency[node_id] / max_freq
            node_data[offset + self.node_dim + 1] = self._node_recency[node_id]
            node_data[offset + self.node_dim + 2] = self._node_stability[node_id]
            node_data[offset + self.node_dim + 3] = self._activation_scores.get(node_id, 0.0)

        # Fill in pairwise edge weights between activated nodes
        for i, nid_i in enumerate(self._activated_ids[:K]):
            for j, nid_j in enumerate(self._activated_ids[:K]):
                if i == j:
                    continue
                edge_key = (nid_i, nid_j)
                if edge_key in self._edges:
                    # Normalize edge weight
                    raw = self._edges[edge_key]["weight"]
                    edge_data[i * K + j] = min(raw / 5.0, 1.0)

        return torch.cat([node_data, edge_data])

    def query_token_relevance(self, query_tokens: list[str],
                              context_tokens: list[str] | None = None) -> list[float]:
        """
        For each query token, compute how strongly it connects to
        the context tokens using PMI-like normalization.

        This is the triangulation signal: tokens that specifically co-occur
        with ALL context tokens score higher than tokens that just happen
        to be common.

        Args:
            query_tokens: tokens to score (e.g., answer options)
            context_tokens: input tokens to compare against. If None,
                           uses the seed tokens from last activate() call.

        Returns a score per query token (higher = more relevant).
        """
        # Use seed tokens (input tokens with activation score 1.0)
        if context_tokens is not None:
            seed_ids = [self.vocab[t] for t in context_tokens if t in self.vocab]
        else:
            seed_ids = [nid for nid, score in self._activation_scores.items()
                        if score >= 1.0]

        if not seed_ids:
            return [0.0] * len(query_tokens)

        # Positional intersection: find sequences where each context token
        # appears at the SAME position it has in the query pattern.
        context_seqs: set[int] | None = None
        context_positions = len(seed_ids)  # how many positions the context occupies

        for pos, seed_id in enumerate(seed_ids):
            pos_seqs = self._token_pos_sequences.get((seed_id, pos), set())
            if context_seqs is None:
                context_seqs = set(pos_seqs)
            else:
                context_seqs &= pos_seqs

        if not context_seqs:
            # Fallback to unpositioned intersection
            for seed_id in seed_ids:
                all_seqs = self._token_sequences.get(seed_id, set())
                if context_seqs is None:
                    context_seqs = set(all_seqs)
                else:
                    context_seqs &= all_seqs

        if not context_seqs:
            return [0.0] * len(query_tokens)

        # For each query token, check how often it appears in matching
        # sequences at a NON-CONTEXT position. This naturally handles the
        # "input token as answer" case: if "3" appears as operand (pos 0 or 2),
        # we only count sequences where "3" ALSO appears at a different
        # position (e.g., pos 4 as the result). If it only appears at context
        # positions, its score reflects that weaker signal.
        scores = []
        for token in query_tokens:
            if token not in self.vocab:
                scores.append(0.0)
                continue

            token_id = self.vocab[token]

            # Count sequences where this token appears at any position
            # OUTSIDE the context positions
            non_context_count = 0
            any_count = 0
            for seq_id in context_seqs:
                # Check all positions beyond context
                found_outside = False
                found_anywhere = False
                for pos in range(context_positions + 2):  # check a few positions beyond context
                    if (token_id, pos) in self._token_pos_sequences:
                        if seq_id in self._token_pos_sequences[(token_id, pos)]:
                            found_anywhere = True
                            if pos >= context_positions:
                                found_outside = True
                if found_outside:
                    non_context_count += 1
                if found_anywhere:
                    any_count += 1

            # Primary signal: appears at non-context positions (e.g., as the result)
            # Secondary signal: appears anywhere (weaker, for tokens at context positions)
            precision_outside = non_context_count / len(context_seqs)
            precision_any = any_count / len(context_seqs)

            # Blend: strong weight on non-context appearance, weak on any appearance
            # This means "3" as both operand and answer gets a moderate score,
            # while "10" as only the answer gets a strong score
            score = 0.8 * precision_outside + 0.2 * precision_any

            scores.append(score)
        return scores

    def find_pivot_candidates(self, context_tokens: list[str],
                              k: int = 5) -> list[tuple[str, float]]:
        """
        Find the top-K tokens most associated with the context, using the
        WM's own graph structure. These are candidate intermediate values
        for multi-hop reasoning.

        Works by finding sequences matching the context positions, then
        counting which non-context tokens appear most often in those
        sequences. Domain-agnostic: works for math results, related facts,
        next words, etc.
        """
        seed_ids = [self.vocab[t] for t in context_tokens if t in self.vocab]
        if not seed_ids:
            return []

        # Positional intersection for context
        context_seqs: set[int] | None = None
        for pos, seed_id in enumerate(seed_ids):
            pos_seqs = self._token_pos_sequences.get((seed_id, pos), set())
            if context_seqs is None:
                context_seqs = set(pos_seqs)
            else:
                context_seqs &= pos_seqs

        if not context_seqs:
            return []

        # Count tokens at non-context positions in matching sequences
        context_positions = len(seed_ids)
        context_id_set = set(seed_ids)
        token_counts: dict[int, int] = defaultdict(int)

        # Use activated nodes as candidate pool (efficient — avoids full vocab scan)
        candidate_ids = set(self._activated_ids[:k * 6])
        # Also add neighbors of seed nodes for broader coverage
        for sid in seed_ids:
            for nb_id in list(self._neighbors.get(sid, set()))[:10]:
                candidate_ids.add(nb_id)

        for token_id in candidate_ids:
            if token_id in context_id_set:
                continue
            for pos in range(context_positions, context_positions + 5):
                pos_key = (token_id, pos)
                if pos_key in self._token_pos_sequences:
                    overlap = len(self._token_pos_sequences[pos_key] & context_seqs)
                    if overlap > 0:
                        token_counts[token_id] += overlap

        if not token_counts:
            return []

        # Normalize and sort
        max_count = max(token_counts.values())
        scored = [
            (self.reverse_vocab.get(tid, ""), count / max_count)
            for tid, count in token_counts.items()
            if tid in self.reverse_vocab
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def query_with_pivot(self, filter_tokens: list[str],
                         option_tokens: list[list[str]]) -> list[float]:
        """
        Score options against sequences containing ALL filter tokens
        (unpositioned intersection). Used for multi-hop reasoning where
        positional context doesn't apply.

        Args:
            filter_tokens: tokens that must ALL appear in matching sequences
                          (e.g., [operator, known_operand, pivot_value])
            option_tokens: answer options to score

        Returns a score per option (higher = more relevant).
        """
        # Build unpositioned intersection of all filter tokens
        filter_seqs: set[int] | None = None
        for token in filter_tokens:
            if token not in self.vocab:
                return [0.0] * len(option_tokens)
            token_id = self.vocab[token]
            seqs = self._token_sequences.get(token_id, set())
            if filter_seqs is None:
                filter_seqs = set(seqs)
            else:
                filter_seqs &= seqs

        if not filter_seqs:
            return [0.0] * len(option_tokens)

        # Score each option by how often it appears in matching sequences
        scores = []
        for opt_toks in option_tokens:
            if not opt_toks:
                scores.append(0.0)
                continue
            token = opt_toks[0]
            if token not in self.vocab:
                scores.append(0.0)
                continue

            token_id = self.vocab[token]
            token_seqs = self._token_sequences.get(token_id, set())
            match_count = len(filter_seqs & token_seqs)
            scores.append(match_count / len(filter_seqs))

        return scores

    def get_multi_hop_compact_state_tensor(
        self,
        option_tokens: list[list[str]],
        hop_contexts: list[list[str]],
        max_hops: int = 2,
    ) -> torch.Tensor:
        """
        Multi-hop state tensor: standard compact state + relevance at each hop.

        Hop 0: standard positional triangulation (same as get_compact_state_tensor).
        Hop 1+: unpositioned query with filter = hop_context[i] + pivot_from_previous.
        The pivot is automatically selected as the highest-scoring option from the
        previous hop.

        Returns:
            plain_mean (node_dim) + weighted_mean (node_dim) + meta (4)
            + hop_0_relevance (num_options)
            + hop_1_relevance (num_options)
            + ...
            + hop_meta (2: num_hops, pivot_confidence)
        """
        K = min(len(self._activated_ids), 16)

        # Standard embedding components
        if K > 0:
            top_ids = self._activated_ids[:K]
            embs = torch.stack([self._node_embedding[nid] for nid in top_ids])
            act_weights = torch.tensor(
                [self._activation_scores.get(nid, 0.0) for nid in top_ids]
            )
            act_weights = act_weights / (act_weights.sum() + 1e-8)
            weighted_mean = (embs * act_weights.unsqueeze(1)).sum(dim=0)
            plain_mean = embs.mean(dim=0)
            freqs = [self._node_frequency[nid] for nid in top_ids]
            stabs = [self._node_stability[nid] for nid in top_ids]
            max_freq = max(
                max(self._node_frequency) if self._node_frequency else 1.0, 1.0
            )
            meta = torch.tensor([
                float(K) / self.max_window_nodes,
                sum(freqs) / (len(freqs) * max_freq),
                sum(stabs) / len(stabs),
                len(self._edges) / max(len(self._node_embedding) ** 2, 1),
            ])
        else:
            weighted_mean = torch.zeros(self.node_dim)
            plain_mean = torch.zeros(self.node_dim)
            meta = torch.zeros(4)

        parts = [plain_mean, weighted_mean, meta]
        num_options = len(option_tokens)

        # Hop 0: standard positional triangulation
        hop0_context = hop_contexts[0] if hop_contexts else None
        if hop0_context:
            flat_options = [t[0] for t in option_tokens if t]
            hop0_scores = self.query_token_relevance(
                flat_options, context_tokens=hop0_context
            )
            hop0_tensor = torch.tensor(hop0_scores, dtype=torch.float32)
            if hop0_tensor.max() > 0:
                hop0_tensor = hop0_tensor / (hop0_tensor.max() + 1e-8)
        else:
            hop0_tensor = torch.zeros(num_options)
        parts.append(hop0_tensor)

        # Find pivot from WM's own knowledge (not limited to answer options)
        hop0_context = hop_contexts[0] if hop_contexts else None
        pivot_candidates = self.find_pivot_candidates(
            hop0_context, k=5
        ) if hop0_context else []
        pivot_token = pivot_candidates[0][0] if pivot_candidates else ""
        pivot_confidence = pivot_candidates[0][1] if pivot_candidates else 0.0

        # Hop 1+: unpositioned filter queries with WM-derived pivot
        for hop in range(1, max_hops):
            if hop < len(hop_contexts) and hop_contexts[hop] and pivot_token:
                filter_tokens = hop_contexts[hop] + [pivot_token]
                hop_scores = self.query_with_pivot(filter_tokens, option_tokens)
                hop_tensor = torch.tensor(hop_scores, dtype=torch.float32)
                if hop_tensor.max() > 0:
                    hop_tensor = hop_tensor / (hop_tensor.max() + 1e-8)

                # Update pivot for deeper hops
                if hop_tensor.max() > 0:
                    next_candidates = self.find_pivot_candidates(
                        hop_contexts[hop] + [pivot_token], k=3
                    )
                    if next_candidates:
                        pivot_token = next_candidates[0][0]
                        pivot_confidence = next_candidates[0][1]
            else:
                hop_tensor = torch.zeros(num_options)
            parts.append(hop_tensor)

        # Hop metadata
        parts.append(torch.tensor([
            float(len(hop_contexts)) / max_hops,
            pivot_confidence,
        ]))

        return torch.cat(parts)

    def multi_hop_compact_output_size(self, num_options: int = 5,
                                       max_hops: int = 2) -> int:
        """Size of the multi-hop compact state tensor."""
        return self.node_dim * 2 + 4 + num_options * max_hops + 2

    def multi_hop_compact_component_splits(self, num_options: int = 5,
                                            max_hops: int = 2) -> list[int]:
        """Semantic component sizes for multi-hop compact state tensor."""
        return ([self.node_dim, self.node_dim, 4]
                + [num_options] * max_hops
                + [2])

    def get_compact_state_tensor(self, option_tokens: list[list[str]] | None = None,
                                   context_tokens: list[str] | None = None) -> torch.Tensor:
        """
        Compact state: activated subgraph summary + option relevance scores.
        Much smaller than get_state_tensor() — designed for easy learning.

        Returns:
          - Top-K node embeddings aggregated (node_dim)
          - Top-K activation-weighted embedding mean (node_dim)
          - Graph metadata (4 dims: num_active, avg_freq, avg_stability, density)
          - Option relevance scores (5 dims if options provided, else 0)
        """
        K = min(len(self._activated_ids), 16)  # top 16 activated nodes

        # Activation-weighted embedding mean
        if K > 0:
            top_ids = self._activated_ids[:K]
            embs = torch.stack([self._node_embedding[nid] for nid in top_ids])
            act_weights = torch.tensor([self._activation_scores.get(nid, 0.0) for nid in top_ids])
            act_weights = act_weights / (act_weights.sum() + 1e-8)

            weighted_mean = (embs * act_weights.unsqueeze(1)).sum(dim=0)
            plain_mean = embs.mean(dim=0)

            # Metadata
            freqs = [self._node_frequency[nid] for nid in top_ids]
            stabs = [self._node_stability[nid] for nid in top_ids]
            max_freq = max(max(self._node_frequency) if self._node_frequency else 1.0, 1.0)
            meta = torch.tensor([
                float(K) / self.max_window_nodes,
                sum(freqs) / (len(freqs) * max_freq),
                sum(stabs) / len(stabs),
                len(self._edges) / max(len(self._node_embedding) ** 2, 1),
            ])
        else:
            weighted_mean = torch.zeros(self.node_dim)
            plain_mean = torch.zeros(self.node_dim)
            meta = torch.zeros(4)

        parts = [plain_mean, weighted_mean, meta]

        # Option relevance scores (the triangulation signal)
        if option_tokens is not None:
            relevance = []
            for opt_toks in option_tokens:
                scores = self.query_token_relevance(opt_toks, context_tokens=context_tokens)
                relevance.append(max(scores) if scores else 0.0)
            # Normalize relevance scores
            rel_tensor = torch.tensor(relevance, dtype=torch.float32)
            if rel_tensor.max() > 0:
                rel_tensor = rel_tensor / (rel_tensor.max() + 1e-8)
            parts.append(rel_tensor)

        return torch.cat(parts)

    def compact_output_size(self, num_options: int = 5) -> int:
        """Size of the compact state tensor."""
        return self.node_dim * 2 + 4 + num_options

    def compact_component_splits(self, num_options: int = 5) -> list[int]:
        """Return the semantic component sizes for the compact state tensor.
        Used by ActionNetwork's component attention."""
        return [self.node_dim, self.node_dim, 4, num_options]

    # ── Environment-compatible API ──
    # These methods match the WorldModel/GraphWorldModel interface
    # so the trainer and dashboard can use this model interchangeably.

    def observe(self, observation: torch.Tensor) -> None:
        """
        Convert a tensor observation into tokens and observe them.
        For environments that produce tensor observations, we discretize.
        """
        if observation.dim() > 1:
            observation = observation.squeeze(0)

        # Tokenize the observation: each dimension becomes a token
        # representing its binned value
        tokens = []
        for i, val in enumerate(observation.tolist()):
            # Bin continuous values into discrete tokens
            binned = round(val * 10) / 10  # 0.1 resolution
            token = f"d{i}:{binned:.1f}"
            tokens.append(token)

        self.observe_sequence(tokens)

        # Activate subgraph around the observed tokens
        token_ids = [self.vocab[t] for t in tokens if t in self.vocab]
        self.activate(token_ids)

    def observe_tokens(self, tokens: list[str], read_only: bool = False) -> None:
        """
        Observe a token sequence and activate the relevant subgraph.
        Preferred interface for token-native environments.

        Args:
            tokens: Token sequence to observe.
            read_only: If True, skip graph growth (observe_sequence) and
                       only activate existing nodes. Use during evaluation
                       when the WM is already pre-taught.
        """
        if not read_only:
            self.observe_sequence(tokens)
        token_ids = [self.vocab[t] for t in tokens if t in self.vocab]
        self.activate(token_ids)

    def reset_memory(self) -> None:
        """
        Soft reset between episodes.
        Clears activation state but preserves the graph.
        """
        self._activated_ids = []
        self._activation_scores = {}

    def hard_reset(self) -> None:
        """Full reset — wipe all learned knowledge."""
        self.vocab.clear()
        self.reverse_vocab.clear()
        self.next_id = 0
        self._node_embedding.clear()
        self._node_frequency.clear()
        self._node_recency.clear()
        self._node_stability.clear()
        self._edge_weight_ema.clear()
        self._edges.clear()
        self._neighbors.clear()
        self._token_sequences.clear()
        self._token_pos_sequences.clear()
        self._sequence_counter = 0
        self._activated_ids = []
        self._activation_scores = {}
        self._timestamp = 0
        self._total_tokens_observed = 0

    def concept_specialization_loss(self) -> torch.Tensor:
        """No trainable params — returns zero for API compat."""
        return torch.tensor(0.0)

    def get_diagnostics(self) -> dict:
        """Return metrics about world model state for logging."""
        num_nodes = len(self._node_embedding)
        num_edges = len(self._edges)

        if num_nodes == 0:
            return {
                "concept_norm_mean": 0.0,
                "concept_norm_std": 0.0,
                "concept_similarity": 0.0,
                "relation_density": 0.0,
                "memory_utilization": 0.0,
                "total_nodes": 0,
                "total_edges": 0,
                "total_tokens_observed": 0,
                "avg_frequency": 0.0,
                "avg_stability": 0.0,
                "activated_nodes": 0,
            }

        # Embedding norms
        norms = torch.stack([e.norm() for e in self._node_embedding])

        # Concept similarity (sample if too many nodes)
        if num_nodes <= 100:
            embs = torch.stack(self._node_embedding)
            normed = F.normalize(embs, dim=1)
            sim_matrix = normed @ normed.t()
            mask = ~torch.eye(num_nodes, dtype=torch.bool)
            concept_sim = sim_matrix[mask].mean().item() if mask.sum() > 0 else 0.0
        else:
            # Sample 100 nodes for similarity computation
            import random
            sample_ids = random.sample(range(num_nodes), 100)
            embs = torch.stack([self._node_embedding[i] for i in sample_ids])
            normed = F.normalize(embs, dim=1)
            sim_matrix = normed @ normed.t()
            mask = ~torch.eye(100, dtype=torch.bool)
            concept_sim = sim_matrix[mask].mean().item()

        # Edge density (vs theoretical max)
        max_edges = num_nodes * (num_nodes - 1)
        edge_density = num_edges / max(max_edges, 1)

        avg_freq = sum(self._node_frequency) / max(num_nodes, 1)
        avg_stab = sum(self._node_stability) / max(num_nodes, 1)

        return {
            "concept_norm_mean": norms.mean().item(),
            "concept_norm_std": norms.std().item() if num_nodes > 1 else 0.0,
            "concept_similarity": concept_sim,
            "relation_density": edge_density,
            "memory_utilization": len(self._activated_ids) / max(self.max_window_nodes, 1),
            "total_nodes": num_nodes,
            "total_edges": num_edges,
            "total_tokens_observed": self._total_tokens_observed,
            "avg_frequency": avg_freq,
            "avg_stability": avg_stab,
            "activated_nodes": len(self._activated_ids),
        }

    def pre_teach(self, sequences: list[list[str]], verbose: bool = False) -> None:
        """
        Feed many token sequences to build up the graph without any action net.
        This is step 1 of the experimental protocol.
        """
        for i, seq in enumerate(sequences):
            self.observe_sequence(seq)
            if verbose and (i + 1) % 1000 == 0:
                print(f"  Pre-taught {i + 1}/{len(sequences)} sequences "
                      f"({len(self.vocab)} unique tokens, {len(self._edges)} edges)")

        if verbose:
            print(f"  Pre-teaching complete: {len(self.vocab)} tokens, "
                  f"{len(self._edges)} edges, "
                  f"{self._total_tokens_observed} total observations")

    def state_dict(self) -> dict:
        """Serialize the full graph state."""
        # Serialize sequence indices
        token_seqs = {str(k): list(v) for k, v in self._token_sequences.items()}
        token_pos_seqs = {f"{k[0]},{k[1]}": list(v) for k, v in self._token_pos_sequences.items()}

        return {
            "vocab": dict(self.vocab),
            "reverse_vocab": dict(self.reverse_vocab),
            "next_id": self.next_id,
            "node_embedding": [e.clone() for e in self._node_embedding],
            "node_frequency": list(self._node_frequency),
            "node_recency": list(self._node_recency),
            "node_stability": list(self._node_stability),
            "edge_weight_ema": list(self._edge_weight_ema),
            "edges": {f"{k[0]},{k[1]}": v for k, v in self._edges.items()},
            "token_sequences": token_seqs,
            "token_pos_sequences": token_pos_seqs,
            "sequence_counter": self._sequence_counter,
            "timestamp": self._timestamp,
            "total_tokens_observed": self._total_tokens_observed,
        }

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        """Deserialize graph state."""
        self.vocab = state["vocab"]
        self.reverse_vocab = {int(k): v for k, v in state.get("reverse_vocab", {}).items()}
        if not self.reverse_vocab:
            self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        self.next_id = state["next_id"]
        self._node_embedding = [e.clone() for e in state["node_embedding"]]
        self._node_frequency = list(state["node_frequency"])
        self._node_recency = list(state["node_recency"])
        self._node_stability = list(state["node_stability"])
        self._edge_weight_ema = list(state.get("edge_weight_ema", [0.0] * len(self._node_frequency)))
        self._edges = {}
        for k, v in state["edges"].items():
            parts = k.split(",")
            self._edges[(int(parts[0]), int(parts[1]))] = v
        # Sequence indices
        self._token_sequences = defaultdict(set)
        for k, v in state.get("token_sequences", {}).items():
            self._token_sequences[int(k)] = set(v)
        self._token_pos_sequences = defaultdict(set)
        for k, v in state.get("token_pos_sequences", {}).items():
            parts = k.split(",")
            self._token_pos_sequences[(int(parts[0]), int(parts[1]))] = set(v)
        self._sequence_counter = state.get("sequence_counter", 0)
        self._timestamp = state.get("timestamp", 0)
        self._total_tokens_observed = state.get("total_tokens_observed", 0)
        self._activated_ids = []
        self._activation_scores = {}
