"""
World Model v2 — Token Graph.

A co-occurrence graph over discrete tokens. Optional sleepstate pruning
compacts live nodes, so node IDs are local to a graph maintenance interval.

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
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

# Edge field indices — edges stored as lists [weight, avg_distance, count, recency,
#   connection_strength, threshold, edge_activation]
_E_W = 0  # weight (co-occurrence strength, decays over time)
_E_D = 1  # avg_distance (average positional distance in sequences)
_E_C = 2  # count (total co-occurrence count)
_E_R = 3  # recency (decayed timestamp of last observation)
_E_CS = 4  # connection_strength — running total of co-activation events
_E_TH = 5  # threshold — running average of activation level difference between nodes
_E_EA = 6  # edge_activation — the edge's own activation level (decays like nodes)

# Edge split policy — strict to prevent edge ballooning
_SPLIT_MIN_COUNT = 50       # edge must have this many co-occurrences before splitting
_SPLIT_THRESHOLD_MULT = 3.0  # new act_diff must be > 3× existing threshold
_SPLIT_MIN_ABS_DIFF = 0.3   # AND > this absolute difference
_SPLIT_MAX_PER_PAIR = 2     # max split edges per node pair (total = 1 primary + 2 splits)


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
        edge_recency_decay: float = 0.99,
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
        self.edge_recency_decay = edge_recency_decay  # faster decay for episodic signal
        self.obs_dim = obs_dim
        self._decay_batch_interval = 100  # apply decay every N sequences
        self._sequences_since_decay = 0   # counter for batch decay

        # ── Token vocabulary (grows unbounded) ──
        self._growth_snapshots = []
        self.vocab: dict[str, int] = {}
        self.reverse_vocab: dict[int, str] = {}
        self.next_id: int = 0

        # ── Node data (lists, indexed by node_id) ──
        self._node_embedding: list[torch.Tensor] = []
        self._node_frequency: list[float] = []
        self._node_recency: list[float] = []
        self._node_stability: list[float] = []
        self._edge_weight_ema: list[float] = []  # for stability tracking
        # Incremental embedding sums for O(1) embedding updates per node.
        # _nb_embedding_sum[i] = sum(neighbor_embedding[j] * bidirectional_weight(i,j))
        # _nb_total_weight[i] = sum(bidirectional_weight(i,j)) for all neighbors j
        self._nb_embedding_sum: list[torch.Tensor] = []
        self._nb_total_weight: list[float] = []

        # ── Edge data (sparse) ──
        # (node_i, node_j) → [weight, avg_distance, count, recency,
        #                      connection_strength, threshold, edge_activation]
        # Stored as lists (not dicts) for faster field access.
        # Use _E_W/_E_D/_E_C/_E_R/_E_CS/_E_TH/_E_EA constants for indexing.
        self._edges: dict[tuple[int, int], list] = {}
        # Split edges: parallel edges between the same node pair, capturing
        # distinct co-occurrence contexts. Keyed same as _edges, value is a
        # list of edge lists (max 2 splits per pair).
        self._split_edges: dict[tuple[int, int], list[list]] = {}
        # Adjacency list for fast neighbor lookup: node_id → set of neighbor node_ids
        self._neighbors: dict[int, set[int]] = defaultdict(set)

        # ── Current activation state (set by activate()) ──
        self._activated_ids: list[int] = []
        self._activation_scores: dict[int, float] = {}
        self._activation_cache_key: tuple[int, ...] | None = None

        # ── Context activation state (WM-State Scoring, Phase 1) ──
        # Separate from _activation_scores — tracks continuous context absorption.
        # Maps node_id → activation level (0.0 = dormant, 1.0 = just activated).
        # Decays with long-tail per token arrival so temporal order is encoded.
        self._ctx_activation: dict[int, float] = {}
        self._ctx_activation_decay: float = 0.9  # per-token decay; 0.9 gives clear recency gradient over 4-token context
        self._ctx_activation_count: dict[int, int] = {}  # times activated in context
        self._ctx_emb_centroid: torch.Tensor | None = None
        self._ctx_emb_dirty: bool = True
        # EMA for activation confidence normalization
        self._act_conf_ema: float = 0.0
        self._act_conf_ema_var: float = 1e-4  # running variance
        self._act_conf_ema_count: int = 0

        # ── Sequence inverted index ──
        # token_id → set of sequence IDs that contained this token
        self._token_sequences: dict[int, set[int]] = defaultdict(set)
        # (token_id, position) → set of sequence IDs where token was at that position
        self._token_pos_sequences: dict[tuple[int, int], set[int]] = defaultdict(set)
        self._by_position = None
        self._sequence_counter: int = 0

        # ── Session (ephemeral sequences) ──

        # ── Compound tokens (created by sleepstate_recompose) ──
        self._compound_tokens: set[str] = set()
        self.input_mode = "bands"
        self.round_tests = False
        self.sparse_reward = False
        self.byte_shutter = None

        # ── Control tokens ──
        self.internal_observations = {}
        self._control_tokens: set[str] = set()
        # Fixed IDs in the penultimate channel. Preserve existing assignments across runs.
        self._control_token_ids: dict[str, float] = {
            "«retrieve»": 0.1,
            "«generate»": 0.2,
            "«review»": 0.3,
            "«submit»": 0.4,
            "«absorb»": 0.5,
            "«skip»": 0.6,
            "«optionState»": 0.7,
            "«query_direct»": 0.8,
            "«query_compare»": 0.9,
            "«query_sequence»": 1.0,
            "«decompose»": 0.15,
            "«rephrase»": 0.25,
            "«evaluate»": 0.35,
            "«focus»": 0.45,
            "«suppress»": 0.55,
            "«boost»": 0.65,
            "«dampen»": 0.75,
            "«prune»": 0.85,
            "«scatter»": 0.95,
            # Fill unused values without renumbering the original controls.
            "«sharpen»": 0.025,
            "«normalize»": 0.075,
            "«gate»": 0.125,
            "«isolate»": 0.175,
            "«writeText»": 0.225,
            "«appendText»": 0.275,
            "«clearText»": 0.325,
            "«readActivation»": 0.375,
            "«query_edge»": 0.425,
            "«amplify»": 0.475,
            "«contrast»": 0.525,
            "«sweep»": 0.575,
            "«refine»": 0.625,
            "«probe»": 0.675,
            "«converge»": 0.725,
            "«writeTop»": 0.775,
            "«readFiltered»": 0.825,
            "«absorbSelective»": 0.875,
            "«absorbWeak»": 0.925,
            "«query_rank»": 0.975,
            "«writePivot»": 0.012,
            "«writeSequence»": 0.062,
            "«generateConstrained»": 0.112,
            "«rewind»": 0.162,
            "«sampleBuffer»": 0.212,
            "«equilibrate»": 0.262,
            "«spread»": 0.312,
            "«bridge»": 0.362,
            "«cluster»": 0.412,
            "«sortByEdge»": 0.462,
            "«consensus»": 0.512,
            "«histogram»": 0.562,
            "«runPython»": 0.612,
            "«query_forward»": 0.662,
            "«query_backward»": 0.712,
            "«imageState»": 0.762,
            "«imageRow»": 0.812,
            "«imageGen»": 0.862,
            "«audioState»": 0.912,
            "«audioSlice»": 0.962,
            "«audioGen»": 0.018,
            "«webState»": 0.068,
            "«webNext»": 0.118,
            "«recallSuffix»": 0.168,
            "«suppressContext»": 0.218,
            "«joinText»": 0.268,
            "«joinTop»": 0.318,
            "«prependText»": 0.368,
            "«backspace»": 0.418,
            "«upperText»": 0.468,
            "«lowerText»": 0.518,
            "«capitalizeText»": 0.568,
            "«space»": 0.618,
            "«lineBreak»": 0.668,
            "«createFile»": 0.718,
            "«runFile»": 0.768,
        }

        # ── Channel overrides (Phase 2: AN-directed retrieval) ──
        # Channels listed in _disabled_channels are zeroed in compact state
        # unless an override value exists in _channel_overrides.
        # Query tokens compute channel values on demand and store them here.
        self._disabled_channels: set[int] = set()       # channel indices to skip
        self._channel_overrides: dict[int, list[float]] = {}  # idx → per-option values
        self._channel_attenuation: float = 1.0  # 0.0–1.0 scale on pre-computed channels

        # ── Bookkeeping ──
        self._timestamp: int = 0
        self._total_tokens_observed: int = 0
        self._max_seq_pos: int = 0  # cached max position in _token_pos_sequences

        self.node_limit = self.edge_limit = self.split_count = 0
        self.pack_nodes = {}
        self.pack_links = {}

    def edge_full(self):
        full = bool(self.edge_limit and len(self._edges) + self.split_count >= self.edge_limit)
        if full and hasattr(self, 'pack_counts'):
            self.pack_counts['blocked_link_attempts'] += 1
        return full

    def _get_or_create(self, token: str) -> int | None:
        """Get existing node ID or create a new one for this token."""
        if token in self.vocab:
            return self.vocab[token]

        if self.node_limit and len(self.vocab) >= self.node_limit:
            if hasattr(self, 'pack_counts'):
                self.pack_counts['blocked_node_attempts'] += 1
            return None
        node_id = self.next_id
        if self.byte_shutter:
            self.byte_shutter.counts["created"] += 1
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
        # Incremental embedding sums — running weighted sum of neighbor embeddings
        # and total edge weight. _update_embeddings uses these instead of iterating
        # all neighbors, making it O(seq_len) instead of O(total_neighbors).
        self._nb_embedding_sum.append(torch.zeros(self.node_dim))
        self._nb_total_weight.append(0.0)

        return node_id

    def enable_shutter(self, counts=None):
        from .shutter import Shutter
        self.byte_shutter = Shutter(self, counts)

    def register_prompt_tokens(self, tokens):
        """Allow unseen input to activate without teaching answers or associations."""
        for token in tokens:
            self._get_or_create(token)

    def register_control_tokens(self, tokens: list[str]) -> None:
        """Register control tokens for ctrl_id channel injection.

        Control tokens use «delimited» unique IDs that don't collide with
        corpus vocabulary. Their WM signals reflect actual usage patterns
        and context-dependent relationships — no zeroing needed.
        """
        tokens = list(tokens)
        required = set(tokens)
        if self.byte_shutter:
            required.update(self.byte_shutter.alphabet)
        missing = len(required.difference(self.vocab))
        if missing and self.node_limit and len(self.vocab) + missing > self.node_limit:
            from .capacity import trim
            trim(self, self.node_limit, required, reserve=missing)
            if self.byte_shutter:
                self.byte_shutter.refresh(self)
        if self.byte_shutter and not self.byte_shutter.alphabet.issubset(self.vocab):
            self.register_prompt_tokens(sorted(self.byte_shutter.alphabet))
        # Allocate missing nodes even during inference. Registration itself
        # must not teach associations or increment observation counts.
        for token in tokens:
            if self._get_or_create(token) is None:
                raise ValueError("Reserve capacity for control tokens before training")
            self._control_tokens.add(token)

    def disable_channel(self, channel_idx: int) -> None:
        """Disable a pre-computed channel. It will be zero unless overridden."""
        self._disabled_channels.add(channel_idx)

    def enable_channel(self, channel_idx: int) -> None:
        """Re-enable a pre-computed channel."""
        self._disabled_channels.discard(channel_idx)

    def set_channel_override(self, channel_idx: int, values: list[float]) -> None:
        """Set per-option override values for a channel (from query token)."""
        self._channel_overrides[channel_idx] = values

    def clear_channel_overrides(self) -> None:
        """Clear all query-computed channel overrides (call at episode reset)."""
        self._channel_overrides.clear()

    def set_channel_attenuation(self, factor: float) -> None:
        """Scale pre-computed channels by factor (0.0–1.0).

        Query token overrides bypass attenuation — they always produce
        full-strength signals. Use this for gradual curriculum: start at
        1.0 (full channels), reduce over training so query tokens become
        the dominant signal source.
        """
        self._channel_attenuation = max(0.0, min(1.0, factor))

    def observe_sequence(self, tokens: list[str],
                         weight_multiplier: float = 1.0,
                         bulk: bool = False,
                         edge_sample_rate: float = 1.0,
                         index_sequence: bool = True) -> None:
        """
        Feed a sequence of tokens. Build/strengthen nodes and edges.
        This is the primary learning mechanism — no backprop needed.

        Args:
            tokens: Token sequence to observe.
            weight_multiplier: Scaling factor for edge weights (default 1.0).
                Use < 1.0 for write-back observations so they influence
                but don't overpower existing learned edges.
            bulk: If True, skip embedding updates and decay (fast mode for
                bulk loading). Call finalize_bulk() after all bulk sequences.
            edge_sample_rate: Fraction of new edges to create (0.0-1.0).
                Existing edges are always strengthened. Only new edge creation
                is skipped probabilistically. Default 1.0 (create all).
        """
        self._timestamp += 1
        self._sequence_counter += 1
        seq_id = self._sequence_counter
        token_ids = []

        for i, token in enumerate(tokens):
            node_id = self._get_or_create(token)
            if node_id is None:
                continue
            self._node_frequency[node_id] += 1
            self._node_recency[node_id] = 1.0
            self._total_tokens_observed += 1
            if index_sequence:
                self._token_sequences[node_id].add(seq_id)
                posting = self._token_pos_sequences[(node_id, i)]
                posting.add(seq_id)
                if self._by_position is not None:
                    self._by_position[i][node_id] = posting
                if i > getattr(self, '_max_seq_pos', 0):
                    self._max_seq_pos = i
            token_ids.append(node_id)

            # Connect to nearby tokens in the sequence
            start = max(0, i - self.context_window)
            end = min(len(tokens), i + self.context_window + 1)

            for j in range(start, end):
                if i == j:
                    continue
                other_id = self._get_or_create(tokens[j])
                if other_id is None:
                    continue
                distance = abs(i - j)
                weight = (1.0 / distance) * weight_multiplier

                edge_key = (node_id, other_id)
                if edge_key in self._edges:
                    # Always strengthen existing edges
                    edge = self._edges[edge_key]
                    old_count = edge[_E_C]
                    edge[_E_D] = (edge[_E_D] * old_count + distance) / (old_count + 1)
                    edge[_E_W] += weight
                    edge[_E_C] += 1
                    edge[_E_R] = 1.0
                    # Rich edge metadata: co-activation tracking
                    if len(edge) > _E_CS:
                        act_a = self._ctx_activation.get(node_id, 0.0)
                        act_b = self._ctx_activation.get(other_id, 0.0)
                        act_diff = abs(act_a - act_b)

                        # Edge split check: if this co-occurrence is in a very
                        # different activation context than the edge's history,
                        # branch into a split edge instead of averaging in.
                        old_th = edge[_E_TH]
                        should_split = (
                            old_count >= _SPLIT_MIN_COUNT
                            and old_th > 0.01  # edge has meaningful threshold history
                            and act_diff > old_th * _SPLIT_THRESHOLD_MULT
                            and act_diff > _SPLIT_MIN_ABS_DIFF
                        )

                        if should_split:
                            self._try_split_edge(edge_key, weight, distance, act_diff)
                        else:
                            # Normal update: strengthen primary edge
                            edge[_E_CS] += 1.0
                            edge[_E_TH] = (old_th * old_count + act_diff) / (old_count + 1)
                            edge[_E_EA] = 1.0
                    self._nb_embedding_sum[node_id] += self._node_embedding[other_id] * weight
                    self._nb_total_weight[node_id] += weight
                    self._nb_embedding_sum[other_id] += self._node_embedding[node_id] * weight
                    self._nb_total_weight[other_id] += weight
                elif edge_sample_rate >= 1.0 or random.random() < edge_sample_rate:
                    # New edge — skip probabilistically if sparse
                    # [weight, distance, count, recency, conn_strength, threshold, edge_activation]
                    if self.edge_full():
                        continue
                    self._edges[edge_key] = [weight, float(distance), 1, 1.0, 1.0, 0.0, 1.0]
                    self._neighbors[node_id].add(other_id)
                    self._neighbors[other_id].add(node_id)
                    self._nb_embedding_sum[node_id] += self._node_embedding[other_id] * weight
                    self._nb_total_weight[node_id] += weight
                    self._nb_embedding_sum[other_id] += self._node_embedding[node_id] * weight
                    self._nb_total_weight[other_id] += weight

        if bulk:
            return

        # Update embeddings based on co-occurrence context
        self._update_embeddings(token_ids)

        # Batch decay — apply every N sequences instead of every sequence
        self._sequences_since_decay += 1
        if self._sequences_since_decay >= self._decay_batch_interval:
            self._apply_decay(self._sequences_since_decay)
            self._sequences_since_decay = 0

    def _rebuild_incremental_sums(self) -> None:
        """Rebuild _nb_embedding_sum and _nb_total_weight from edges.

        Called after bulk loading, deserialization, or when sums may have
        drifted too far from ground truth.
        """
        n_nodes = len(self._node_embedding)
        self._nb_embedding_sum = [torch.zeros(self.node_dim) for _ in range(n_nodes)]
        self._nb_total_weight = [0.0] * n_nodes

        for (src, dst), edge in self._edges.items():
            w = edge[0]  # _E_W
            if w > 0 and src < n_nodes and dst < n_nodes:
                self._nb_embedding_sum[src] += self._node_embedding[dst] * w
                self._nb_total_weight[src] += w
                self._nb_embedding_sum[dst] += self._node_embedding[src] * w
                self._nb_total_weight[dst] += w

    def finalize_bulk(self, embedding_passes: int = 5) -> None:
        """Run embedding convergence after bulk loading.

        Iterates all nodes, updating each embedding based on its neighbors.
        Multiple passes allow embeddings to propagate through the graph.
        Then rebuilds incremental sums from final embeddings.
        """
        lr = 0.01
        n_nodes = len(self._node_embedding)
        for p in range(embedding_passes):
            updated = 0
            for node_id in range(n_nodes):
                neighbors = self._neighbors.get(node_id, set())
                if not neighbors:
                    continue

                neighbor_sum = torch.zeros(self.node_dim)
                total_weight = 0.0

                for nb_id in neighbors:
                    w = 0.0
                    e1 = self._edges.get((node_id, nb_id))
                    if e1:
                        w += e1[0]
                    e2 = self._edges.get((nb_id, node_id))
                    if e2:
                        w += e2[0]
                    if w > 0:
                        neighbor_sum += self._node_embedding[nb_id] * w
                        total_weight += w

                if total_weight > 0:
                    context_mean = neighbor_sum / total_weight
                    delta = context_mean - self._node_embedding[node_id]
                    self._node_embedding[node_id] += lr * delta
                    updated += 1

        # Rebuild incremental sums from converged embeddings
        self._rebuild_incremental_sums()

    def _update_embeddings(self, token_ids: list[int]) -> None:
        """
        Update node embeddings using incremental neighbor sums.
        O(unique_tokens) instead of O(total_neighbors) — uses pre-maintained
        _nb_embedding_sum and _nb_total_weight instead of iterating all neighbors.
        """
        lr = 0.01
        for node_id in set(token_ids):
            total_weight = self._nb_total_weight[node_id]
            if total_weight <= 0:
                continue

            context_mean = self._nb_embedding_sum[node_id] / total_weight
            delta = context_mean - self._node_embedding[node_id]
            old_mag = self._edge_weight_ema[node_id]
            new_mag = delta.norm().item()
            self._edge_weight_ema[node_id] = 0.1 * new_mag + 0.9 * old_mag
            self._node_stability[node_id] = 1.0 / (1.0 + self._edge_weight_ema[node_id] * 10)

            old_embedding = self._node_embedding[node_id].clone()
            self._node_embedding[node_id] += lr * delta

            # Update neighbor sums for nodes that point TO this node.
            # When this node's embedding changes, all neighbors' running sums
            # need adjustment. But we only update the nodes in THIS sequence
            # to keep it O(seq_len²) worst case, not O(total_neighbors).
            # The drift is small (lr=0.01) and self-corrects over observations.
            embedding_delta = self._node_embedding[node_id] - old_embedding
            for other_id in set(token_ids):
                if other_id == node_id:
                    continue
                # Only update if they're actually neighbors
                w = 0.0
                e1 = self._edges.get((other_id, node_id))
                if e1:
                    w += e1[0]
                e2 = self._edges.get((node_id, other_id))
                if e2:
                    w += e2[0]
                if w > 0:
                    self._nb_embedding_sum[other_id] += embedding_delta * w

    def _apply_decay(self, n_steps: int = 1) -> None:
        """Apply recency decay to nodes and edges.

        Args:
            n_steps: Number of sequence steps to decay for (batch decay).
                     Equivalent to calling single-step decay n_steps times.
        """
        node_factor = self.decay_rate ** n_steps
        for i in range(len(self._node_recency)):
            self._node_recency[i] *= node_factor

        edge_factor = self.edge_decay ** n_steps
        recency_factor = self.edge_recency_decay ** n_steps

        # Decay incremental embedding sums proportionally to edge weight decay
        for i in range(len(self._nb_total_weight)):
            self._nb_total_weight[i] *= edge_factor
            self._nb_embedding_sum[i] *= edge_factor

        keys_to_prune = []
        for key, edge in self._edges.items():
            edge[0] *= edge_factor
            edge[3] = edge[3] * recency_factor
            # Decay edge_activation (same rate as node recency — long-tail exponential)
            if len(edge) > _E_EA:
                edge[_E_EA] *= node_factor
            if edge[0] < 1e-6 and edge[2] < 3:
                keys_to_prune.append(key)

        for key in keys_to_prune:
            del self._edges[key]
            self.pack_links.pop(key, None)
            src, dst = key
            # Also remove any split edges for this key
            self._split_edges.pop(key, None)
            # Only remove from neighbor index if no edge exists in either direction
            if (dst, src) not in self._edges:
                self._neighbors.get(src, set()).discard(dst)
                self._neighbors.get(dst, set()).discard(src)
                # Remove pruned edge contribution from incremental sums
                # (approximate — edge was already decayed to near-zero)

        # Decay split edges and prune dead ones
        split_keys_to_prune = []
        for key, splits in self._split_edges.items():
            surviving = []
            for se in splits:
                se[_E_W] *= edge_factor
                se[_E_R] *= recency_factor
                if len(se) > _E_EA:
                    se[_E_EA] *= node_factor
                # Prune weak split edges (more aggressive — count < 5)
                if se[_E_W] >= 1e-6 or se[_E_C] >= 5:
                    surviving.append(se)
            if surviving:
                self._split_edges[key] = surviving
            else:
                split_keys_to_prune.append(key)
        for key in split_keys_to_prune:
            del self._split_edges[key]
        self.split_count = sum(map(len, self._split_edges.values()))

    def sleepstate_consolidate(self, max_new_edges: int = 1000,
                               discount: float = 0.3,
                               min_edge_weight: float = 0.5,
                               max_neighbors_sample: int = 50) -> dict:
        """Transitive edge creation — consolidate multi-hop paths into direct edges.

        For paths A→B→C where both A-B and B-C have edges, create a weak
        direct A-C edge with discounted properties. This pre-computes what
        multihop/pivot channels would discover at query time.

        Args:
            max_new_edges: Maximum number of new edges to create per call.
            discount: Weight discount for transitive edges (0-1).
            min_edge_weight: Only consider source edges above this weight.
            max_neighbors_sample: Sample this many neighbors per pivot node
                to limit computation.

        Returns:
            Dict with stats: new_edges_created, pivots_examined, edges_strengthened.
        """
        import random
        new_created = 0
        strengthened = 0
        pivots_examined = 0

        # Give repeatedly packed pivots priority, preserving random tie breaks.
        node_ids = list(range(len(self._node_embedding)))
        random.shuffle(node_ids)
        if self.pack_nodes:
            node_ids.sort(key=lambda i: self.pack_nodes.get(i, 0), reverse=True)

        for pivot_id in node_ids:
            if new_created >= max_new_edges:
                break

            neighbors = self._neighbors.get(pivot_id, set())
            if len(neighbors) < 2:
                continue

            pivots_examined += 1

            # Sample neighbors if too many
            nb_list = list(neighbors)
            if len(nb_list) > max_neighbors_sample:
                nb_list = random.sample(nb_list, max_neighbors_sample)

            # Find strong edges to this pivot
            strong_neighbors = []
            for nb_id in nb_list:
                w = 0.0
                e1 = self._edges.get((pivot_id, nb_id))
                if e1:
                    w += e1[0]
                e2 = self._edges.get((nb_id, pivot_id))
                if e2:
                    w += e2[0]
                if w >= min_edge_weight:
                    strong_neighbors.append((nb_id, w))

            # Create transitive edges between pairs of strong neighbors
            for i in range(len(strong_neighbors)):
                if new_created >= max_new_edges:
                    break
                a_id, a_w = strong_neighbors[i]
                for j in range(i + 1, len(strong_neighbors)):
                    if new_created >= max_new_edges:
                        break
                    c_id, c_w = strong_neighbors[j]

                    # Skip if direct edge already exists and is strong
                    existing = self._edges.get((a_id, c_id))
                    existing_rev = self._edges.get((c_id, a_id))
                    existing_w = 0.0
                    if existing:
                        existing_w += existing[0]
                    if existing_rev:
                        existing_w += existing_rev[0]

                    # Transitive weight: min of the two path weights × discount
                    trans_weight = min(a_w, c_w) * discount
                    # Transitive distance: sum of component average distances
                    e_ap = self._edges.get((a_id, pivot_id)) or self._edges.get((pivot_id, a_id))
                    e_pc = self._edges.get((pivot_id, c_id)) or self._edges.get((c_id, pivot_id))
                    trans_dist = (e_ap[1] if e_ap else 3.0) + \
                                 (e_pc[1] if e_pc else 3.0)

                    if existing_w >= trans_weight:
                        continue  # existing edge is already stronger

                    edge_key = (a_id, c_id)
                    if edge_key in self._edges:
                        # Strengthen existing edge
                        edge = self._edges[edge_key]
                        old_count = edge[2]
                        edge[0] += trans_weight * 0.5  # partial boost
                        edge[1] = (edge[1] * old_count + trans_dist) / (old_count + 1)
                        edge[2] += 1
                        # Update incremental sums
                        boost = trans_weight * 0.5
                        self._nb_embedding_sum[a_id] += self._node_embedding[c_id] * boost
                        self._nb_total_weight[a_id] += boost
                        self._nb_embedding_sum[c_id] += self._node_embedding[a_id] * boost
                        self._nb_total_weight[c_id] += boost
                        strengthened += 1
                    else:
                        # Create new transitive edge
                        if self.edge_full():
                            continue
                        self._edges[edge_key] = [trans_weight, trans_dist, 1, 0.5, 1.0, 0.0, 0.5]
                        self._neighbors[a_id].add(c_id)
                        self._neighbors[c_id].add(a_id)
                        # Update incremental sums
                        self._nb_embedding_sum[a_id] += self._node_embedding[c_id] * trans_weight
                        self._nb_total_weight[a_id] += trans_weight
                        self._nb_embedding_sum[c_id] += self._node_embedding[a_id] * trans_weight
                        self._nb_total_weight[c_id] += trans_weight
                        new_created += 1

        return {
            "new_edges_created": new_created,
            "edges_strengthened": strengthened,
            "pivots_examined": pivots_examined,
        }

    def sleepstate_decompose(self, max_decompositions: int = 200,
                              discount: float = 0.2, min_token_len: int = 4,
                              split_chance: float = 0.3,
                              verbose: bool = False) -> dict:
        """Sub-token discovery — randomly split tokens into components.

        During sleepstate, sample tokens and split at a random position,
        creating sub-token nodes with transferred edges. All tokens are
        treated the same — no special handling for any format.

        Sub-tokens that appear across multiple parent tokens accumulate
        connections naturally. Useless ones get trimmed by forgetting.
        Over time this discovers shared morphology (prefixes, suffixes,
        roots) and bridges between tokens that share sub-patterns.

        For example: "freezing" split at pos 5 → "freez" + "ing".
        If "running" later splits → "runn" + "ing", then "ing" accumulates
        neighbors from both parents, becoming a useful pivot node.

        Args:
            max_decompositions: Max new nodes+edges to create per pass.
            discount: Weight discount for transferred edges (0-1).
            min_token_len: Only decompose tokens with len >= this.
            split_chance: Probability each eligible token gets split this pass.
            verbose: Print decomposition details.

        Returns:
            Dict with stats.
        """
        import random as _random

        created_nodes = 0
        created_edges = 0
        tokens_decomposed = 0

        # Gather candidate tokens (skip control tokens and short ones)
        candidates = []
        for token, nid in list(self.vocab.items()):
            if token in self._control_tokens:
                continue
            if len(token) < min_token_len:
                continue
            candidates.append((token, nid))

        _random.shuffle(candidates)

        for token, parent_id in candidates:
            if created_nodes + created_edges >= max_decompositions:
                break

            # Probabilistic — only split a fraction per pass
            if _random.random() > split_chance:
                continue

            # Pick a random split point (at least 2 chars on each side)
            split_pos = _random.randint(2, len(token) - 2)
            parts = [token[:split_pos], token[split_pos:]]

            # Get parent's edges
            parent_neighbors = self._neighbors.get(parent_id, set())
            if not parent_neighbors:
                continue

            parent_edges = []
            for nb_id in parent_neighbors:
                e = self._edges.get((parent_id, nb_id))
                if e:
                    parent_edges.append((nb_id, e[0], e[1], e[2], e[3]))
                e_rev = self._edges.get((nb_id, parent_id))
                if e_rev:
                    parent_edges.append((nb_id, e_rev[0], e_rev[1], e_rev[2], e_rev[3]))

            if not parent_edges:
                continue

            tokens_decomposed += 1

            for part in parts:
                if created_nodes + created_edges >= max_decompositions:
                    break

                is_new = part not in self.vocab
                part_id = self._get_or_create(part)
                if part_id is None:
                    continue
                if is_new:
                    created_nodes += 1
                    # Seed embedding from parent (blend with random init)
                    self._node_embedding[part_id] = (
                        self._node_embedding[parent_id].clone() * 0.5
                        + self._node_embedding[part_id] * 0.5
                    )
                    if verbose:
                        print(f"    Decompose '{token}' → new node '{part}'")

                # Transfer discounted edges from parent to component
                for nb_id, w, dist, count, recency in parent_edges:
                    if nb_id == part_id:
                        continue
                    if created_nodes + created_edges >= max_decompositions:
                        break

                    edge_key = (part_id, nb_id)
                    trans_weight = w * discount

                    if edge_key in self._edges:
                        # Strengthen existing edge
                        edge = self._edges[edge_key]
                        edge[0] += trans_weight * 0.3
                        boost = trans_weight * 0.3
                        self._nb_embedding_sum[part_id] += self._node_embedding[nb_id] * boost
                        self._nb_total_weight[part_id] += boost
                        self._nb_embedding_sum[nb_id] += self._node_embedding[part_id] * boost
                        self._nb_total_weight[nb_id] += boost
                    else:
                        # Create new edge
                        if self.edge_full():
                            continue
                        self._edges[edge_key] = [trans_weight, dist, 1, recency * 0.5]
                        self._neighbors.setdefault(part_id, set()).add(nb_id)
                        self._neighbors.setdefault(nb_id, set()).add(part_id)
                        self._nb_embedding_sum[part_id] += self._node_embedding[nb_id] * trans_weight
                        self._nb_total_weight[part_id] += trans_weight
                        self._nb_embedding_sum[nb_id] += self._node_embedding[part_id] * trans_weight
                        self._nb_total_weight[nb_id] += trans_weight
                        created_edges += 1

        return {
            "decompose_tokens_split": tokens_decomposed,
            "decompose_nodes_created": created_nodes,
            "decompose_edges_created": created_edges,
        }

    def sleepstate_recompose(self, max_compositions: int = 200,
                              discount: float = 0.3, min_cooccurrence: int = 5,
                              max_compound_len: int = 3,
                              top_k: int = 20,
                              verbose: bool = False) -> dict:
        """Compound node creation — join frequently co-occurring sequential tokens.

        The inverse of decompose. Finds token pairs/triples that appear
        together frequently in observed sequences (high edge count + low avg
        distance ≈ 1.0), creates a compound node joining them, and transfers
        edges from both parents at a discount.

        For example: tokens "5", "+", "3" frequently co-occur at distance 1.
        Creates compound node "5+3". Then if "8" has high affinity to all
        three parents, "5+3" inherits edges to "8" — giving the scoring MLP
        a direct WM signal path from math expressions to their answers.

        Over time, compound nodes accumulate their own edges from future
        observations (if the compound token appears in sequences). Useless
        compounds get trimmed by forgetting.

        Args:
            max_compositions: Max new nodes+edges to create per pass.
            discount: Weight discount for transferred edges (0-1).
            min_cooccurrence: Minimum edge count to consider a pair frequent.
            max_compound_len: Max tokens in a compound (2 or 3).
            top_k: Only process the top-K most eligible candidates per pass.
            verbose: Print composition details.

        Returns:
            Dict with stats.
        """
        import random as _random

        created_nodes = 0
        created_edges = 0
        compounds_made = 0

        # Find frequent adjacent pairs: edges with count >= threshold
        # and avg_distance close to 1.0 (truly adjacent tokens)
        candidates = []
        for (id_a, id_b), edge in self._edges.items():
            if edge[_E_C] < min_cooccurrence:
                continue
            if edge[_E_D] > 1.5:  # avg distance must be ~1 (adjacent)
                continue
            tok_a = self.reverse_vocab.get(id_a)
            tok_b = self.reverse_vocab.get(id_b)
            if not tok_a or not tok_b:
                continue
            # Skip control tokens and very long tokens
            if tok_a in self._control_tokens or tok_b in self._control_tokens:
                continue
            if len(tok_a) > 20 or len(tok_b) > 20:
                continue
            # Skip if compound already exists
            compound = tok_a + tok_b
            if compound in self.vocab:
                continue
            # Score = count * recency — recency-weighted eligibility
            score = edge[_E_C] * max(edge[_E_R], 0.01)
            candidates.append((tok_a, tok_b, id_a, id_b, edge[_E_C], edge[_E_W], score))

        # Sort by recency-weighted score (strongest + freshest first), take top-K
        candidates.sort(key=lambda x: x[6], reverse=True)
        candidates = candidates[:top_k]

        for tok_a, tok_b, id_a, id_b, count, weight, _score in candidates:
            if created_nodes + created_edges >= max_compositions:
                break

            compound = tok_a + tok_b
            if compound in self.vocab:
                continue  # may have been created during this pass

            # Create compound node
            compound_id = self._get_or_create(compound)
            if compound_id is None:
                continue
            created_nodes += 1
            compounds_made += 1
            self._compound_tokens.add(compound)

            # Blend embeddings from both parents
            self._node_embedding[compound_id] = (
                self._node_embedding[id_a] * 0.5
                + self._node_embedding[id_b] * 0.5
            )

            # Transfer edges: union of both parents' neighbors
            parent_ids = {id_a, id_b, compound_id}
            transferred = set()

            for parent_id in [id_a, id_b]:
                parent_nbs = self._neighbors.get(parent_id, set())
                for nb_id in parent_nbs:
                    if nb_id in parent_ids or nb_id in transferred:
                        continue
                    if created_nodes + created_edges >= max_compositions:
                        break

                    e = self._edges.get((parent_id, nb_id))
                    if not e:
                        e = self._edges.get((nb_id, parent_id))
                    if not e or e[_E_W] < 0.01:
                        continue

                    trans_weight = e[_E_W] * discount
                    edge_key = (compound_id, nb_id)

                    if edge_key in self._edges:
                        # Strengthen (other parent may have already added)
                        self._edges[edge_key][_E_W] += trans_weight * 0.5
                    else:
                        if self.edge_full():
                            continue
                        self._edges[edge_key] = [
                            trans_weight, e[_E_D], 1, e[_E_R] * 0.5
                        ]
                        self._neighbors.setdefault(compound_id, set()).add(nb_id)
                        self._neighbors.setdefault(nb_id, set()).add(compound_id)
                        created_edges += 1

                    # Update embedding sums
                    self._nb_embedding_sum[compound_id] += (
                        self._node_embedding[nb_id] * trans_weight)
                    self._nb_total_weight[compound_id] += trans_weight
                    self._nb_embedding_sum[nb_id] += (
                        self._node_embedding[compound_id] * trans_weight)
                    self._nb_total_weight[nb_id] += trans_weight

                    transferred.add(nb_id)

            # Also create direct edge between compound and both parents
            for parent_id in [id_a, id_b]:
                edge_key = (compound_id, parent_id)
                if edge_key not in self._edges:
                    pw = weight * discount
                    if self.edge_full():
                        continue
                    self._edges[edge_key] = [pw, 0.5, count, 1.0]
                    self._neighbors.setdefault(compound_id, set()).add(parent_id)
                    self._neighbors.setdefault(parent_id, set()).add(compound_id)
                    self._nb_embedding_sum[compound_id] += (
                        self._node_embedding[parent_id] * pw)
                    self._nb_total_weight[compound_id] += pw
                    self._nb_embedding_sum[parent_id] += (
                        self._node_embedding[compound_id] * pw)
                    self._nb_total_weight[parent_id] += pw
                    created_edges += 1

            if verbose:
                print(f"    Recompose: '{tok_a}' + '{tok_b}' → '{compound}' "
                      f"(cooc={count}, edges={len(transferred)})")

            # Try extending to triple if max_compound_len >= 3
            if max_compound_len >= 3 and created_nodes + created_edges < max_compositions:
                # Look for a third token adjacent to tok_b
                nbs_b = self._neighbors.get(id_b, set())
                best_third = None
                best_count = 0
                for nb_id in nbs_b:
                    if nb_id in parent_ids:
                        continue
                    e = self._edges.get((id_b, nb_id))
                    if not e:
                        e = self._edges.get((nb_id, id_b))
                    if not e:
                        continue
                    if e[_E_C] >= min_cooccurrence and e[_E_D] <= 1.5:
                        tok_c = self.reverse_vocab.get(nb_id)
                        if tok_c and tok_c not in self._control_tokens and len(tok_c) <= 20:
                            triple = compound + tok_c
                            if triple not in self.vocab and e[_E_C] > best_count:
                                best_third = (tok_c, nb_id, e[_E_C])
                                best_count = e[_E_C]

                if best_third:
                    tok_c, id_c, c_count = best_third
                    triple = compound + tok_c
                    if triple not in self.vocab:
                        triple_id = self._get_or_create(triple)
                        if triple_id is None:
                            continue
                        created_nodes += 1
                        compounds_made += 1
                        self._compound_tokens.add(triple)

                        # Blend all three parent embeddings
                        self._node_embedding[triple_id] = (
                            self._node_embedding[id_a] * 0.33
                            + self._node_embedding[id_b] * 0.34
                            + self._node_embedding[id_c] * 0.33
                        )

                        # Connect triple to compound and all parents
                        for pid in [compound_id, id_a, id_b, id_c]:
                            ek = (triple_id, pid)
                            if ek not in self._edges:
                                pw = min(weight, c_count) * discount * 0.5
                                if self.edge_full():
                                    continue
                                self._edges[ek] = [pw, 0.5, 1, 1.0]
                                self._neighbors.setdefault(triple_id, set()).add(pid)
                                self._neighbors.setdefault(pid, set()).add(triple_id)
                                self._nb_embedding_sum[triple_id] += (
                                    self._node_embedding[pid] * pw)
                                self._nb_total_weight[triple_id] += pw
                                self._nb_embedding_sum[pid] += (
                                    self._node_embedding[triple_id] * pw)
                                self._nb_total_weight[pid] += pw
                                created_edges += 1

                        if verbose:
                            print(f"    Recompose triple: '{compound}' + '{tok_c}' "
                                  f"→ '{triple}'")

        return {
            "recompose_compounds_created": compounds_made,
            "recompose_nodes_created": created_nodes,
            "recompose_edges_created": created_edges,
            "recompose_candidates_found": len(candidates),
        }

    def sleepstate(self, consolidate: bool = True, forget: bool = True,
                   decompose: bool = True, recompose: bool = True,
                   forget_chance: float = 0.3, verbose: bool = False,
                   node_limit=None, edge_limit=None) -> dict:
        """Sweep inactivity, rank under pressure, then consolidate within remaining space.

        None keeps the current ceiling. Zero explicitly disables it. The optional
        inactivity sweep never disables admission bounds or capacity ranking.
        """
        import random
        stats = {}
        from .capacity import trim, pressure
        if node_limit is not None:
            self.node_limit = node_limit
        if edge_limit is not None:
            self.edge_limit = edge_limit
        protected = self.byte_shutter.alphabet if self.byte_shutter else ()
        self.split_count = sum(map(len, self._split_edges.values()))
        load = max(pressure(len(self.vocab), self.node_limit),
                   pressure(len(self._edges) + self.split_count, self.edge_limit))
        if forget and random.random() < forget_chance:
            stats.update(self.sleepstate_forget(verbose=verbose, pressure=load))
        stats.update(trim(self, self.node_limit, protected, self.edge_limit))
        stats["edges_removed"] = stats.get("edges_removed", 0) + stats["capacity_edges_removed"]
        # Surviving exposure counters have already been remapped by compact().
        for counts in (self.pack_nodes, self.pack_links):
            for key in list(counts):
                counts[key] *= .5
                if counts[key] < .5:
                    del counts[key]
        if self.byte_shutter:
            self.byte_shutter.refresh(self)
        if consolidate:
            stats.update(self.sleepstate_consolidate(max_new_edges=int(1000 * (1 - .75 * load))))
        if recompose:
            if self.byte_shutter:
                stats.update(self.byte_shutter.consolidate(self, load))
            else:
                stats.update(self.sleepstate_recompose(verbose=verbose))
        if decompose and not self.byte_shutter:
            stats.update(self.sleepstate_decompose(verbose=verbose))
        if self.byte_shutter:
            self.byte_shutter.refresh(self)
        stats["compound_tokens"] = len(self._compound_tokens)
        return stats

    def sleepstate_forget(self, verbose: bool = False, pressure=0.) -> dict:
        """One inactivity sweep. Only the explicit ceiling may rank by capacity."""
        from .capacity import compact

        threshold = .08 + .12 * pressure
        def stale(edge):
            return (edge[_E_W] < threshold and edge[_E_R] < threshold and edge[_E_C] < 3
                    and (len(edge) <= _E_CS or edge[_E_CS] < 3)
                    and (len(edge) <= _E_EA or edge[_E_EA] < threshold))

        # A primary edge holds its parallel links. Keep it if any is still useful.
        drop = {key for key, edge in self._edges.items()
                if not self.pack_links.get(key) and stale(edge) and all(stale(e) for e in self._split_edges.get(key, ()))}
        protected = self._control_tokens | set(self._control_token_ids)
        if self.byte_shutter:
            protected |= self.byte_shutter.alphabet
        active = set(self._activated_ids) | set(self._ctx_activation)
        # Registration alone starts with zero recency. It is not evidence of age.
        orphans = {i for token, i in self.vocab.items()
                   if token not in protected and i not in active and not self.pack_nodes.get(i)
                   and self._node_recency[i] < threshold and self._node_frequency[i] < 3
                   and (self._node_frequency[i] > 0 or self._node_recency[i] > 0)}
        for key in self._edges:
            if key not in drop:
                orphans.difference_update(key)

        # Reclaim slots left by earlier tombstone-based checkpoints. Remapping
        # preserves surviving labels, posting lists and both directions of links.
        holes = self.next_id - len(self.vocab)
        if drop or orphans or holes:
            compact(self, set(self.vocab.values()) - orphans, drop)
            if self.byte_shutter:
                self.byte_shutter.refresh(self)
        if verbose:
            print(f"    Inactivity sweep removed {len(drop)} edges and {len(orphans)} orphan nodes")
        return dict(edges_removed=len(drop), nodes_tombstoned=len(orphans),
                    slots_reclaimed=holes, n_passes=1)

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

    def _idf_weight(self, node_a: int, node_b: int, raw_weight: float) -> float:
        """Apply BM25-style TF-IDF normalization to edge weight.

        Sublinear TF: log(1 + raw_weight) dampens high-weight edges.
        IDF: divides by sqrt(freq_a * freq_b) to downweight stop words.
        """
        import math
        freq_a = self._node_frequency[node_a] if node_a < len(self._node_frequency) else 1.0
        freq_b = self._node_frequency[node_b] if node_b < len(self._node_frequency) else 1.0
        denominator = (freq_a * freq_b) ** 0.5
        if denominator < 1.0:
            denominator = 1.0
        return math.log(1.0 + raw_weight) / denominator

    def _get_raw_edge_weight(self, node_a: int, node_b: int) -> float:
        """Get raw bidirectional edge weight between two nodes."""
        w = 0.0
        e1 = self._edges.get((node_a, node_b))
        if e1:
            w += e1[0]
        e2 = self._edges.get((node_b, node_a))
        if e2:
            w += e2[0]
        return w

    def get_edge_metadata(self, node_a: int, node_b: int) -> dict | None:
        """Get rich edge metadata between two nodes.

        Returns dict with: weight, distance, count, recency,
        connection_strength, threshold, edge_activation, splits.
        Returns None if no edge exists.
        """
        key = (node_a, node_b)
        edge = self._edges.get(key) or self._edges.get((node_b, node_a))
        if not edge:
            return None
        if not self._edges.get(key):
            key = (node_b, node_a)
        result = {
            "weight": edge[_E_W],
            "distance": edge[_E_D],
            "count": edge[_E_C],
            "recency": edge[_E_R],
        }
        if len(edge) > _E_EA:
            result["connection_strength"] = edge[_E_CS]
            result["threshold"] = edge[_E_TH]
            result["edge_activation"] = edge[_E_EA]
        # Include split edges if any
        splits = self._split_edges.get(key, [])
        if splits:
            result["splits"] = [{
                "weight": s[_E_W], "distance": s[_E_D], "count": s[_E_C],
                "recency": s[_E_R],
                "connection_strength": s[_E_CS] if len(s) > _E_CS else 0,
                "threshold": s[_E_TH] if len(s) > _E_TH else 0,
                "edge_activation": s[_E_EA] if len(s) > _E_EA else 0,
            } for s in splits]
        return result

    def _try_split_edge(self, edge_key: tuple[int, int],
                        weight: float, distance: float,
                        act_diff: float) -> bool:
        """Attempt to create a split edge for a distinct co-occurrence context.

        Checks if a matching split edge already exists (reinforces it),
        or if the split limit allows a new one. Returns True if split happened.
        """
        splits = self._split_edges.get(edge_key, [])

        # Check existing splits — reinforce if one is close to this act_diff
        for se in splits:
            if len(se) > _E_TH:
                se_th = se[_E_TH]
                # If within 2× of an existing split's threshold, reinforce it
                if se_th > 0.01 and abs(act_diff - se_th) < se_th * 2.0:
                    old_c = se[_E_C]
                    se[_E_D] = (se[_E_D] * old_c + distance) / (old_c + 1)
                    se[_E_W] += weight
                    se[_E_C] += 1
                    se[_E_R] = 1.0
                    se[_E_CS] += 1.0
                    se[_E_TH] = (se[_E_TH] * old_c + act_diff) / (old_c + 1)
                    se[_E_EA] = 1.0
                    return True

        # No matching split — create new if under limit
        if self.edge_full() or len(splits) >= _SPLIT_MAX_PER_PAIR:
            # At limit — reinforce the primary edge instead
            edge = list(self._edges[edge_key])
            edge[_E_CS] += 1.0
            edge[_E_EA] = 1.0
            self._edges[edge_key] = edge
            return False

        # Create new split edge — starts weak
        new_split = [weight * 0.5, float(distance), 1, 1.0,
                     1.0, act_diff, 1.0]
        self.split_count += 1
        splits.append(new_split)
        self._split_edges[edge_key] = splits
        return True

    # Sparse neighbor sampling parameters
    _nb_thin_threshold: int = 50    # evaluate all neighbors up to this count
    _nb_thin_scale: float = 50.0    # expected additional samples from remainder

    def _get_top_neighbors(self, node_id: int,
                           full: bool = False) -> list[tuple[int, float]]:
        """Get top-K neighbors by IDF-normalized edge weight.

        For high-degree nodes (>threshold neighbors), evaluates the first
        `threshold` neighbors fully, then randomly samples from the remainder.
        Sample size is scale * (1 - exp(-remainder/scale)), approximating
        the old probabilistic thinning but without iterating the full set.

        Args:
            full: If True, evaluate all neighbors (no sampling).
        """
        import math as _math
        import random as _random

        nb_ids = self._neighbors.get(node_id, set())
        n_neighbors = len(nb_ids)
        neighbors: list[tuple[int, float]] = []

        # Small neighbor sets: evaluate all
        if full or n_neighbors <= self._nb_thin_threshold:
            for nb_id in nb_ids:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))
        else:
            threshold = self._nb_thin_threshold
            scale = self._nb_thin_scale
            nb_list = list(nb_ids)
            remainder = n_neighbors - threshold

            # First `threshold` neighbors: evaluate all
            for nb_id in nb_list[:threshold]:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))

            # Remainder: random sample (no iteration over full set)
            n_sample = int(scale * (1.0 - _math.exp(-remainder / scale)))
            n_sample = max(n_sample, 10)
            if remainder > n_sample:
                sampled = _random.sample(nb_list[threshold:], n_sample)
            else:
                sampled = nb_list[threshold:]
            for nb_id in sampled:
                raw_w = self._get_raw_edge_weight(node_id, nb_id)
                if raw_w > 0:
                    w = self._idf_weight(node_id, nb_id, raw_w)
                    neighbors.append((nb_id, w))

        neighbors.sort(key=lambda x: -x[1])
        return neighbors[:self.top_k_neighbors]


    def _positional_intersect(self, context_tokens: list[str] | None
                              ) -> tuple[list[int], set[int] | None, int]:
        """Shared logic: resolve context tokens and find matching sequences.

        Tries three strategies in order:
          1. Full positional match (all tokens at positions 0,1,2,...)
          2. Suffix matching: try progressively shorter suffixes of the
             context, each remapped to start at position 0. This handles
             format mismatch — e.g., "France has_capital Paris :: Germany
             has_capital" fails full match, but suffix "Germany has_capital"
             matches at positions 0,1 like the taught format.
          3. Unpositioned fallback (all tokens anywhere in same sequence)

        Returns (seed_ids, context_seqs, context_positions).
        seed_ids are the token IDs actually used for matching (may be a
        suffix of the original context).
        """
        # Filter query placeholders that represent unknowns, not content
        _query_placeholders = {"?", "??", "???", "_", "__", "___"}
        if context_tokens is not None:
            all_ids = [self.vocab[t] for t in context_tokens
                       if t in self.vocab and t not in _query_placeholders]
        else:
            all_ids = [nid for nid, score in self._activation_scores.items()
                       if score >= 1.0]

        if not all_ids:
            return all_ids, None, 0

        # Strategy 1: Full positional match
        context_seqs = self._try_positional_match(all_ids)
        if context_seqs:
            return all_ids, context_seqs, len(all_ids)

        # Strategy 2: Suffix matching — try shorter suffixes starting at pos 0
        # Try progressively shorter suffixes down to length 1
        if len(all_ids) > 1:
            for suffix_start in range(1, len(all_ids)):
                suffix_ids = all_ids[suffix_start:]
                suffix_seqs = self._try_positional_match(suffix_ids)
                if suffix_seqs:
                    return suffix_ids, suffix_seqs, len(suffix_ids)

        # Strategy 3: Unpositioned fallback
        context_seqs = None
        for seed_id in all_ids:
            all_seqs = self._token_sequences.get(seed_id, set())
            if context_seqs is None:
                context_seqs = set(all_seqs)
            else:
                context_seqs &= all_seqs

        return all_ids, context_seqs, len(all_ids)

    def _try_positional_match(self, token_ids: list[int]) -> set[int] | None:
        """Try positional intersection for token_ids at positions 0,1,...
        Returns matching sequence set or None if empty."""
        result: set[int] | None = None
        for pos, token_id in enumerate(token_ids):
            pos_seqs = self._token_pos_sequences.get((token_id, pos), set())
            if result is None:
                result = set(pos_seqs)
            else:
                result &= pos_seqs
            if not result:
                return None
        return result if result else None

    def _score_token_in_seqs(self, token: str, context_seqs: set[int],
                              context_positions: int
                              ) -> tuple[int, int]:
        """Count how many context_seqs contain token outside/anywhere.
        Returns (non_context_count, any_count)."""
        if token not in self.vocab:
            return 0, 0

        token_id = self.vocab[token]
        non_context_count = 0
        any_count = 0
        for seq_id in context_seqs:
            found_outside = False
            found_anywhere = False
            for pos in range(context_positions + 2):
                if (token_id, pos) in self._token_pos_sequences:
                    if seq_id in self._token_pos_sequences[(token_id, pos)]:
                        found_anywhere = True
                        if pos >= context_positions:
                            found_outside = True
            if found_outside:
                non_context_count += 1
            if found_anywhere:
                any_count += 1

        return non_context_count, any_count

    def query_token_relevance(self, query_tokens: list[str],
                              context_tokens: list[str] | None = None) -> list[float]:
        """
        For each query token, compute how strongly it connects to
        the context tokens. Returns blended score (0.8*outside + 0.2*any).
        """
        seed_ids, context_seqs, context_positions = self._positional_intersect(
            context_tokens)

        if not seed_ids or not context_seqs:
            return [0.0] * len(query_tokens)

        scores = []
        for token in query_tokens:
            non_ctx, any_ctx = self._score_token_in_seqs(
                token, context_seqs, context_positions)
            precision_outside = non_ctx / len(context_seqs)
            precision_any = any_ctx / len(context_seqs)
            scores.append(0.8 * precision_outside + 0.2 * precision_any)
        return scores

    def query_token_relevance_rich(self, query_tokens: list[str],
                                    context_tokens: list[str] | None = None,
                                    context_weights: dict[str, float] | None = None,
                                    ) -> dict[str, list[float]]:
        """
        Rich relevance signal for each query token. Returns multiple
        signal components so the AN can learn its own weighting.

        When positional matching succeeds, returns position-aware scores.
        When positional matching fails (format mismatch), automatically
        falls back to pairwise position-invariant scoring so the same
        channels carry useful signal regardless of query format.

        Returns dict with:
          'blended':    0.8*outside + 0.2*any (same as query_token_relevance)
          'outside':    precision at non-context positions only
          'match_count': raw match count (non-context), normalized by max
          'context_coverage': fraction of total sequences matching context
        """
        n = len(query_tokens)
        empty = {
            "blended": [0.0] * n,
            "outside": [0.0] * n,
            "match_count": [0.0] * n,
            "context_coverage": 0.0,
        }

        seed_ids, context_seqs, context_positions = self._positional_intersect(
            context_tokens)

        if not seed_ids:
            return empty

        # If positional intersection found matches, use position-aware scoring
        if context_seqs:
            blended = []
            outside = []
            raw_counts = []

            for token in query_tokens:
                non_ctx, any_ctx = self._score_token_in_seqs(
                    token, context_seqs, context_positions)
                p_outside = non_ctx / len(context_seqs)
                p_any = any_ctx / len(context_seqs)
                blended.append(0.8 * p_outside + 0.2 * p_any)
                outside.append(p_outside)
                raw_counts.append(float(non_ctx))

            # Check if positional scoring produced any signal
            if max(blended) > 0:
                max_count = max(raw_counts) if raw_counts else 1.0
                match_count = [c / max(max_count, 1.0) for c in raw_counts]
                total_seqs = max(self._sequence_counter, 1)
                coverage = len(context_seqs) / total_seqs
                return {
                    "blended": blended,
                    "outside": outside,
                    "match_count": match_count,
                    "context_coverage": coverage,
                }

        # Fallback: pairwise position-invariant scoring.
        # For each query token, find max co-occurrence with any individual
        # context token. This works when the query format doesn't match
        # the teaching format's positional layout.
        known_ctx = [t for t in (context_tokens or []) if t in self.vocab]
        if not known_ctx:
            return empty

        blended = []
        raw_counts = []
        for q_token in query_tokens:
            if q_token not in self.vocab:
                blended.append(0.0)
                raw_counts.append(0.0)
                continue

            q_id = self.vocab[q_token]
            q_seqs = self._token_sequences.get(q_id, set())
            if not q_seqs:
                blended.append(0.0)
                raw_counts.append(0.0)
                continue

            best_score = 0.0
            best_count = 0.0
            for c_token in known_ctx:
                c_id = self.vocab[c_token]
                c_seqs = self._token_sequences.get(c_id, set())
                if not c_seqs:
                    continue
                overlap = len(c_seqs & q_seqs)
                score = overlap / len(c_seqs)
                if context_weights is not None:
                    score *= context_weights.get(c_token, 1.0)
                if score > best_score:
                    best_score = score
                    best_count = float(overlap)

            blended.append(best_score)
            raw_counts.append(best_count)

        max_count = max(raw_counts) if raw_counts else 1.0
        match_count = [c / max(max_count, 1.0) for c in raw_counts]

        # Coverage: average fraction of sequences containing each context token
        total_seqs = max(self._sequence_counter, 1)
        coverages = []
        for c_token in known_ctx:
            c_id = self.vocab[c_token]
            c_seqs = self._token_sequences.get(c_id, set())
            coverages.append(len(c_seqs) / total_seqs)
        coverage = sum(coverages) / len(coverages) if coverages else 0.0

        return {
            "blended": blended,
            "outside": blended,  # same as blended in unpositioned mode
            "match_count": match_count,
            "context_coverage": coverage,
        }

    def query_token_relevance_unpositioned(
        self, query_tokens: list[str],
        context_tokens: list[str] | None = None,
        context_weights: dict[str, float] | None = None,
    ) -> list[float]:
        """
        Position-invariant relevance: for each context token individually,
        find sequences containing it, then score each query token by how
        often it co-occurs. Returns the max score across all context tokens.

        Uses pairwise co-occurrence rather than full intersection, so it
        works even when context tokens never all appear in the same sequence
        (e.g., "Monday, Tuesday, Wednesday" were taught as separate pairs).
        """
        if context_tokens is None:
            return [0.0] * len(query_tokens)

        # Filter to known context tokens
        known_ctx = [t for t in context_tokens if t in self.vocab]
        if not known_ctx:
            return [0.0] * len(query_tokens)

        # For each query token, take the max pairwise score across
        # all context tokens
        scores = []
        for q_token in query_tokens:
            if q_token not in self.vocab:
                scores.append(0.0)
                continue

            q_id = self.vocab[q_token]
            q_seqs = self._token_sequences.get(q_id, set())
            if not q_seqs:
                scores.append(0.0)
                continue

            best = 0.0
            for c_token in known_ctx:
                c_id = self.vocab[c_token]
                c_seqs = self._token_sequences.get(c_id, set())
                if not c_seqs:
                    continue
                overlap = len(c_seqs & q_seqs)
                score = overlap / len(c_seqs)
                if context_weights is not None:
                    score *= context_weights.get(c_token, 1.0)
                if score > best:
                    best = score

            scores.append(best)

        return scores

    def compute_neighbor_overlap(
        self, context_tokens: list[str],
        option_tokens: list[list[str]],
        context_weights: dict[str, float] | None = None,
    ) -> list[float]:
        """
        For each option, compute what fraction of its WM neighbors are also
        neighbors of any context token. This is a purely structural signal —
        tokens that share neighborhood structure are likely related, regardless
        of what position they appeared at.
        """
        # Collect all neighbors of context tokens
        # With weights: skip low-weight tokens (< 0.3) to reduce noise
        context_neighbor_set: set[int] = set()
        for token in context_tokens:
            if token in self.vocab:
                if context_weights is not None and context_weights.get(token, 1.0) < 0.3:
                    continue
                tid = self.vocab[token]
                context_neighbor_set.update(self._neighbors.get(tid, set()))

        if not context_neighbor_set:
            return [0.0] * len(option_tokens)

        scores = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                scores.append(0.0)
                continue
            opt_id = self.vocab[token]
            opt_neighbors = self._neighbors.get(opt_id, set())
            if not opt_neighbors:
                scores.append(0.0)
                continue
            overlap = len(opt_neighbors & context_neighbor_set)
            scores.append(overlap / len(opt_neighbors))

        # Normalize
        max_s = max(scores) if scores else 1.0
        if max_s > 0:
            scores = [s / max_s for s in scores]

        return scores

    def compute_edge_affinity(self, context_tokens: list[str],
                               option_tokens: list[list[str]],
                               context_weights: dict[str, float] | None = None,
                               ) -> list[float]:
        """
        Direct edge weight between context tokens and each option.
        Independent of the sequence index — pure graph co-occurrence.
        """
        known_ctx = [(t, self.vocab[t]) for t in context_tokens if t in self.vocab]
        if not known_ctx:
            return [0.0] * len(option_tokens)

        affinities = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                affinities.append(0.0)
                continue
            opt_id = self.vocab[token]
            total_w = 0.0
            for ctx_tok, ctx_id in known_ctx:
                raw_w = self._get_raw_edge_weight(ctx_id, opt_id)
                if raw_w > 0:
                    w = self._idf_weight(ctx_id, opt_id, raw_w)
                    if context_weights is not None:
                        w *= context_weights.get(ctx_tok, 1.0)
                    total_w += w
            affinities.append(total_w)

        # Normalize
        max_a = max(affinities) if affinities else 1.0
        if max_a > 0:
            affinities = [a / max_a for a in affinities]
        return affinities

    def compute_edge_recency(self, context_tokens: list[str],
                             option_tokens: list[list[str]],
                             context_weights: dict[str, float] | None = None,
                             ) -> list[float]:
        """
        Edge recency between context tokens and each option.

        Returns the max recency of edges connecting context to each option.
        High recency = this association was observed recently (episodic).
        Low recency = old association from pre-teaching (semantic).
        """
        known_ctx = [(t, self.vocab[t]) for t in context_tokens if t in self.vocab]
        if not known_ctx:
            return [0.0] * len(option_tokens)

        recencies = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                recencies.append(0.0)
                continue
            opt_id = self.vocab[token]
            max_r = 0.0
            for ctx_tok, ctx_id in known_ctx:
                cw = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                e1 = self._edges.get((ctx_id, opt_id))
                if e1:
                    max_r = max(max_r, e1[3] * cw)
                e2 = self._edges.get((opt_id, ctx_id))
                if e2:
                    max_r = max(max_r, e2[3] * cw)
            recencies.append(max_r)

        # Normalize
        max_val = max(recencies) if recencies else 1.0
        if max_val > 0:
            recencies = [r / max_val for r in recencies]
        return recencies

    def compute_multihop_edge_recency(self, context_tokens: list[str],
                                      option_tokens: list[list[str]],
                                      top_pivots: int = 3,
                                      context_weights: dict[str, float] | None = None,
                                      ) -> list[float]:
        """
        2-hop edge recency: context → pivot → option.

        Finds the most recently associated non-trivial neighbors of context
        tokens (pivots), then checks each pivot's recency to each option.
        Chain score = min(ctx→pivot, pivot→option) to ensure both hops are recent.
        """
        known_ctx = [(t, self.vocab[t]) for t in context_tokens if t in self.vocab]
        context_ids = [cid for _, cid in known_ctx]
        if not context_ids:
            return [0.0] * len(option_tokens)

        # Build exclusion sets
        option_id_set = set()
        for opt_toks in option_tokens:
            if opt_toks and opt_toks[0] in self.vocab:
                option_id_set.add(self.vocab[opt_toks[0]])

        noise = {"the", "a", "an", "is", "in", "on", "of", "to", "and", "or",
                 "where", "was", "what", "who", "how", "when", "?", ".",
                 "are", "were", "has", "had", "be", "been", "it", "its",
                 "this", "that", "with", "for", "from", "by", "at", "as"}
        noise_ids = {self.vocab[t] for t in noise if t in self.vocab}
        context_id_set = set(context_ids)

        # Score all potential pivots by structural strength (weight × count)
        # Uses sparse random sampling for high-degree nodes
        import math as _math
        import random as _random
        thin_threshold = self._nb_thin_threshold
        thin_scale = self._nb_thin_scale

        pivot_scores: dict[int, float] = {}
        for ctx_tok, ctx_id in known_ctx:
            cw = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
            nb_set = self._neighbors.get(ctx_id, set())
            n_nb = len(nb_set)

            if n_nb > thin_threshold:
                # Sparse sampling: first threshold + random sample of remainder
                nb_list = list(nb_set)
                remainder = n_nb - thin_threshold
                n_sample = int(thin_scale * (1.0 - _math.exp(-remainder / thin_scale)))
                n_sample = max(n_sample, 10)
                if remainder > n_sample:
                    evaluate = nb_list[:thin_threshold] + _random.sample(nb_list[thin_threshold:], n_sample)
                else:
                    evaluate = nb_list
            else:
                evaluate = nb_set

            for nb_id in evaluate:
                if nb_id in option_id_set or nb_id in noise_ids or nb_id in context_id_set:
                    continue
                e1 = self._edges.get((ctx_id, nb_id))
                e2 = self._edges.get((nb_id, ctx_id))
                # Use weight × count for pivot ranking (structural strength)
                w1 = (e1[0] * e1[2]) if e1 else 0.0
                w2 = (e2[0] * e2[2]) if e2 else 0.0
                strength = max(w1, w2) * cw
                if nb_id not in pivot_scores or strength > pivot_scores[nb_id]:
                    pivot_scores[nb_id] = strength

        sorted_pivots = sorted(pivot_scores.items(), key=lambda x: -x[1])[:top_pivots]
        if not sorted_pivots:
            return [0.0] * len(option_tokens)

        # For each option, find max 2-hop chain recency through any pivot
        recencies = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                recencies.append(0.0)
                continue
            opt_id = self.vocab[token]
            max_chain = 0.0
            for pivot_id, pivot_rec in sorted_pivots:
                e1 = self._edges.get((pivot_id, opt_id))
                e2 = self._edges.get((opt_id, pivot_id))
                hop2_rec = max(e1[3] if e1 else 0.0,
                               e2[3] if e2 else 0.0)
                chain_rec = min(pivot_rec, hop2_rec)
                max_chain = max(max_chain, chain_rec)
            recencies.append(max_chain)

        # Normalize
        max_val = max(recencies) if recencies else 1.0
        if max_val > 0:
            recencies = [r / max_val for r in recencies]
        return recencies

    def compute_pivot_affinity(self, context_tokens: list[str],
                               option_tokens: list[list[str]],
                               k_pivots: int = 3,
                               context_weights: dict[str, float] | None = None,
                               ) -> list[float]:
        """Multi-hop affinity via WM-discovered pivots.

        For each option, computes: sum over top pivots of
            pivot_confidence × idf_edge_weight(pivot, option)

        This tells the AN which options are reachable through intermediate
        tokens — enabling transitive reasoning (A→B→C) without requiring
        the AN to have seen the full chain during training.
        """
        pivots = self.find_pivot_candidates(
            context_tokens, k=k_pivots, context_weights=context_weights)
        if not pivots:
            return [0.0] * len(option_tokens)

        num_options = len(option_tokens)
        scores = [0.0] * num_options

        for pivot_token, pivot_confidence in pivots:
            if pivot_token not in self.vocab:
                continue
            pivot_id = self.vocab[pivot_token]

            for i, opt_toks in enumerate(option_tokens):
                if not opt_toks or opt_toks[0] not in self.vocab:
                    continue
                opt_id = self.vocab[opt_toks[0]]

                raw_w = self._get_raw_edge_weight(pivot_id, opt_id)
                if raw_w > 0:
                    w = self._idf_weight(pivot_id, opt_id, raw_w)
                    scores[i] += pivot_confidence * w

        # Normalize
        max_s = max(scores) if scores else 0.0
        if max_s > 0:
            scores = [s / max_s for s in scores]

        return scores

    def compute_option_coverage(self, option_tokens: list[list[str]]) -> list[float]:
        """Per-option coverage: fraction of WM sequences containing each option token.

        Unlike context_coverage (global), this tells the AN how much the WM
        knows about EACH specific option. Options the WM has rich data for
        will have higher coverage than unfamiliar options.
        """
        total_seqs = self._sequence_counter if hasattr(self, '_sequence_counter') else 0
        if total_seqs == 0:
            # Fall back to vocab presence
            return [1.0 if (opt and opt[0] in self.vocab) else 0.0
                    for opt in option_tokens]

        scores = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                scores.append(0.0)
                continue
            tid = self.vocab[token]
            # Count sequences containing this token at any position
            seq_count = 0
            for pos in range(20):  # check up to position 20
                seqs = self._token_pos_sequences.get((tid, pos), set())
                seq_count += len(seqs)
            # Normalize by total sequences (capped at 1.0)
            scores.append(min(seq_count / max(total_seqs, 1), 1.0))

        return scores

    def compute_absolute_affinity(self, context_tokens: list[str],
                                   option_tokens: list[list[str]],
                                   context_weights: dict[str, float] | None = None,
                                   ) -> list[float]:
        """Absolute (unnormalized) edge affinity between context and options.

        Unlike compute_edge_affinity which normalizes to [0,1], this returns
        log-scaled raw weights. The AN can see absolute WM richness —
        an option with 100x more co-occurrence data will have a visibly
        different signal than a sparse option.
        """
        import math
        known_ctx = [(t, self.vocab[t]) for t in context_tokens if t in self.vocab]
        if not known_ctx:
            return [0.0] * len(option_tokens)

        scores = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                scores.append(0.0)
                continue
            opt_id = self.vocab[token]
            total_w = 0.0
            for ctx_tok, ctx_id in known_ctx:
                raw_w = self._get_raw_edge_weight(ctx_id, opt_id)
                if raw_w > 0:
                    if context_weights is not None:
                        raw_w *= context_weights.get(ctx_tok, 1.0)
                    total_w += raw_w
            # Log scale to prevent extreme values
            scores.append(math.log1p(total_w))

        # Scale to reasonable range (0-1) using sigmoid-like transform
        # but preserve relative magnitudes
        max_s = max(scores) if scores else 0.0
        if max_s > 0:
            scores = [s / (max_s + 1.0) for s in scores]

        return scores

    def compute_option_familiarity(self, option_tokens: list[list[str]]) -> list[float]:
        """Per-option familiarity: fraction of each option's neighbors in the WM.

        High familiarity = the WM has rich context around this token.
        Low familiarity = this token is isolated or unknown.
        Inverse of novelty — helps the AN learn explore/exploit tradeoffs.
        """
        scores = []
        for opt_toks in option_tokens:
            token = opt_toks[0] if opt_toks else ""
            if token not in self.vocab:
                scores.append(0.0)
                continue
            tid = self.vocab[token]
            neighbors = self._neighbors.get(tid, set())
            if not neighbors:
                scores.append(0.0)
                continue
            # Familiarity = neighbor count / max reasonable neighbors
            # Log scale to handle high-degree nodes
            import math
            scores.append(math.log1p(len(neighbors)) / 10.0)

        # Normalize
        max_s = max(scores) if scores else 0.0
        if max_s > 0:
            scores = [s / max_s for s in scores]

        return scores

    def compute_sequence_cooccurrence(self, context_tokens: list[str],
                                      option_tokens: list[list[str]]) -> list[float]:
        """Score options by sequence co-occurrence with context tokens.

        For each option, counts how many observed sequences contain BOTH the
        option token AND all content context tokens. This captures compositional
        relationships (e.g. "7+3=10" as a sequence) that pairwise edge scores
        miss at scale.

        Uses progressive relaxation: tries all context tokens first, then
        drops the least specific ones until matches are found.
        """
        # Filter context to content tokens only (skip punctuation, short tokens)
        content = [t for t in context_tokens
                   if t in self.vocab and len(t) >= 1 and t != "?"]
        if not content:
            return [0.0] * len(option_tokens)

        # Count shared sequences between context and each option
        scores = []
        content_ids = {self.vocab[t] for t in content if t in self.vocab}
        content_seqs = set()
        for cid in content_ids:
            content_seqs |= self._token_sequences.get(cid, set())

        for opt_toks in option_tokens:
            best = 0.0
            for t in opt_toks:
                tid = self.vocab.get(t)
                if tid is None:
                    continue
                t_seqs = self._token_sequences.get(tid, set())
                overlap = len(t_seqs & content_seqs)
                if overlap > best:
                    best = overlap
            scores.append(best)

        return scores

    def compute_sliding_window_signal(self, context_tokens: list[str],
                                       option_tokens: list[list[str]]) -> tuple[list[float], list[float]]:
        """Score options by sliding window subsequence match in WM.

        Returns (fwd_scores, bwd_scores) — two separate positive signals:
        - fwd_scores: option continues/extends the context chain forward
        - bwd_scores: option precedes the context chain backward

        Both are positive values, independently normalized to [0,1].
        The MLP learns when each matters (e.g., "what comes after?" uses
        fwd, "what comes before?" uses bwd, math uses fwd).

        Algorithm:
        1. Build ordered list of context tokens in vocab
        2. For each starting index i, for each WM anchor position p:
           Extend match forward through subsequent context tokens.
           Record which token IDs participated in each chain.
        3. For each option: if it's a chain member or forward extension,
           update fwd_scores. If backward extension, update bwd_scores.
        """
        _skip = {"?", "??", "???", "_", "__", "___"}

        # Build ordered list of (token, token_id) for context tokens in vocab
        ctx_ordered = []
        for t in context_tokens:
            if t in self.vocab and t not in _skip:
                ctx_ordered.append((t, self.vocab[t]))

        n_opts = len(option_tokens)
        if not ctx_ordered:
            return [0.0] * n_opts, [0.0] * n_opts

        # Precompute option IDs
        opt_ids = []
        for opt_toks in option_tokens:
            if opt_toks and opt_toks[0] in self.vocab:
                opt_ids.append(self.vocab[opt_toks[0]])
            else:
                opt_ids.append(None)
        opt_id_set = {oid for oid in opt_ids if oid is not None}

        # Use cached max position (updated in observe_sequence)
        max_pos = min(getattr(self, '_max_seq_pos', 0), 30)  # cap at 30

        fwd_scores = [0.0] * len(option_tokens)
        bwd_scores = [0.0] * len(option_tokens)

        # Build chains and score options in one pass
        for ci in range(len(ctx_ordered)):
            _, cid = ctx_ordered[ci]

            for anchor_pos in range(max_pos + 1):
                anchor_seqs = self._token_pos_sequences.get(
                    (cid, anchor_pos), set())
                if not anchor_seqs:
                    continue

                # Track chain members with their position in the chain
                # token_id -> position (1-indexed: first member = 1)
                chain_positions = {cid: 1}
                matched_seqs = set(anchor_seqs)
                match_len = 1
                wm_pos = anchor_pos + 1

                # Extend forward through subsequent context tokens
                for cj in range(ci + 1, len(ctx_ordered)):
                    _, next_cid = ctx_ordered[cj]
                    next_seqs = self._token_pos_sequences.get(
                        (next_cid, wm_pos), set())
                    extended = matched_seqs & next_seqs
                    if extended:
                        matched_seqs = extended
                        match_len += 1
                        wm_pos += 1
                        # Record position — keep highest if token appears twice
                        if next_cid not in chain_positions or match_len > chain_positions[next_cid]:
                            chain_positions[next_cid] = match_len
                    # If no match, skip this token and try next

                # Score options that are chain members — by their position
                for oi, oid in enumerate(opt_ids):
                    if oid is not None and oid in chain_positions:
                        pos_score = float(chain_positions[oid])
                        if pos_score > fwd_scores[oi]:
                            fwd_scores[oi] = pos_score

                # Score options that extend the chain (after or before)
                for oi, oid in enumerate(opt_ids):
                    if oid is None or oid in chain_positions:
                        continue
                    # After chain — forward extension (positive)
                    opt_seqs = self._token_pos_sequences.get(
                        (oid, wm_pos), set())
                    if matched_seqs & opt_seqs:
                        length = float(match_len + 1)
                        if length > fwd_scores[oi]:
                            fwd_scores[oi] = length
                    # Before chain — backward extension (negative)
                    if anchor_pos > 0:
                        pre_seqs = self._token_pos_sequences.get(
                            (oid, anchor_pos - 1), set())
                        if matched_seqs & pre_seqs:
                            neg_length = -(match_len + 1)
                            if neg_length < bwd_scores[oi]:
                                bwd_scores[oi] = float(neg_length)

        # Make backward scores positive (they were stored as negative)
        bwd_pos = [-s for s in bwd_scores]

        # Normalize each independently to [0, 1]
        fwd_max = max(fwd_scores, default=0.0)
        if fwd_max > 0:
            fwd_scores = [s / fwd_max for s in fwd_scores]
        bwd_max = max(bwd_pos, default=0.0)
        if bwd_max > 0:
            bwd_pos = [s / bwd_max for s in bwd_pos]

        return fwd_scores, bwd_pos

    def find_pivot_candidates(self, context_tokens: list[str],
                              k: int = 5,
                              context_weights: dict[str, float] | None = None,
                              ) -> list[tuple[str, float]]:
        """
        Find the top-K tokens most associated with the context, using the
        WM's own graph structure. These are candidate intermediate values
        for multi-hop reasoning.

        Searches both forward (what follows the context) and backward
        (what precedes it). For combo [-, 5], forward finds tokens after
        "- 5" in sequences; backward tries the combo at offsets 1-4 and
        finds tokens at earlier positions (e.g., [7, -, 5] → surfaces 7).
        """
        skip_tokens = {"?", "???", "_", "__"}
        valid_tokens = [(i, t) for i, t in enumerate(context_tokens)
                        if t in self.vocab and t not in skip_tokens]
        if not valid_tokens:
            return []

        # Skip very low-weight context tokens from pivot search
        if context_weights is not None:
            valid_tokens = [(i, t) for i, t in valid_tokens
                            if context_weights.get(t, 1.0) >= 0.2]
            if not valid_tokens:
                return []

        token_ids = [self.vocab[t] for _, t in valid_tokens]
        context_id_set = set(token_ids)
        token_counts: dict[int, int] = defaultdict(int)

        # Build candidate pool from strongest neighbors
        candidate_ids = set()
        for _, tok in valid_tokens:
            tid = self.vocab[tok]
            cw = context_weights.get(tok, 1.0) if context_weights else 1.0
            nb_set = self._neighbors.get(tid, set())
            # Low-weight tokens contribute fewer candidates
            max_candidates = max(int(k * 6 * cw), k)
            if len(nb_set) <= max_candidates:
                candidate_ids.update(nb_set)
            else:
                scored = []
                for nb_id in nb_set:
                    e1 = self._edges.get((tid, nb_id))
                    e2 = self._edges.get((nb_id, tid))
                    w = max((e1[0] if e1 else 0.0),
                            (e2[0] if e2 else 0.0))
                    scored.append((nb_id, w))
                scored.sort(key=lambda x: -x[1])
                for nb_id, _ in scored[:max_candidates]:
                    candidate_ids.add(nb_id)

        n_ctx = len(valid_tokens)

        # Try the combo at multiple offsets (0-4) to search both
        # forward and backward positions
        for offset in range(5):
            # Place context tokens at positions offset, offset+1, ...
            seed_pairs = [(offset + i, self.vocab[t]) for i, (_, t) in enumerate(valid_tokens)]

            # Positional intersection
            match_seqs: set[int] | None = None
            for pos, seed_id in seed_pairs:
                pos_seqs = self._token_pos_sequences.get((seed_id, pos), set())
                if match_seqs is None:
                    match_seqs = set(pos_seqs)
                else:
                    match_seqs &= pos_seqs
                if not match_seqs:
                    break

            if not match_seqs:
                continue

            # Search backward: positions before the combo
            for search_pos in range(0, offset):
                for token_id in candidate_ids:
                    if token_id in context_id_set:
                        continue
                    pos_key = (token_id, search_pos)
                    if pos_key in self._token_pos_sequences:
                        overlap = len(self._token_pos_sequences[pos_key] & match_seqs)
                        if overlap > 0:
                            token_counts[token_id] += overlap

            # Search forward: positions after the combo
            combo_end = offset + n_ctx
            for search_pos in range(combo_end, combo_end + 5):
                for token_id in candidate_ids:
                    if token_id in context_id_set:
                        continue
                    pos_key = (token_id, search_pos)
                    if pos_key in self._token_pos_sequences:
                        overlap = len(self._token_pos_sequences[pos_key] & match_seqs)
                        if overlap > 0:
                            token_counts[token_id] += overlap

        if not token_counts:
            return []

        max_count = max(token_counts.values())
        scored = [
            (self.reverse_vocab.get(tid, ""), count / max_count)
            for tid, count in token_counts.items()
            if tid in self.reverse_vocab
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def _build_embedding_parts(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the embedding components shared by compact and multi-hop states."""
        # Use _ctx_activation (new system) if available, fall back to _activated_ids (old)
        if self._ctx_activation:
            sorted_act = sorted(self._ctx_activation.items(),
                                key=lambda x: x[1], reverse=True)
            top_ids = [nid for nid, val in sorted_act[:16]
                       if val > 0.01 and nid < len(self._node_embedding)]
            act_map = dict(sorted_act)
        elif self._activated_ids:
            top_ids = self._activated_ids[:16]
            act_map = self._activation_scores
        else:
            top_ids = []
            act_map = {}

        K = len(top_ids)

        if K > 0:
            embs = torch.stack([self._node_embedding[nid] for nid in top_ids])
            act_weights = torch.tensor(
                [act_map.get(nid, 0.0) for nid in top_ids])
            act_weights = act_weights / (act_weights.sum() + 1e-8)

            weighted_mean = (embs * act_weights.unsqueeze(1)).sum(dim=0)
            plain_mean = embs.mean(dim=0)

            freqs = [self._node_frequency[nid] for nid in top_ids]
            stabs = [self._node_stability[nid] for nid in top_ids]
            max_freq = max(
                max(self._node_frequency) if self._node_frequency else 1.0, 1.0)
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

        # Sqrt compression: amplify weak signals, compress strong ones.
        # sign(x) * sqrt(|x|) maps ±0.01 → ±0.1 and ±1.0 → ±1.0.
        # Makes small embedding differences (domain identity) visible to attention.
        plain_mean = torch.sign(plain_mean) * torch.sqrt(torch.abs(plain_mean))
        weighted_mean = torch.sign(weighted_mean) * torch.sqrt(torch.abs(weighted_mean))

        return plain_mean, weighted_mean, meta

    def get_compact_state_tensor(self, option_tokens: list[list[str]] | None = None,
                                   context_tokens: list[str] | None = None) -> torch.Tensor:
        """
        Compact state with rich relevance signal.

        Returns:
          - Top-K embeddings plain mean (node_dim)
          - Top-K activation-weighted mean (node_dim)
          - Graph metadata (4 dims)
          - Blended relevance (num_options) — 0.8*outside + 0.2*any
          - Outside-only relevance (num_options) — precision at result positions
          - Match confidence (num_options) — normalized raw match counts
          - Edge affinity (num_options) — direct co-occurrence strength
          - Unpositioned relevance (num_options) — position-invariant matching
          - Neighbor overlap (num_options) — structural similarity
          - Edge recency (num_options) — episodic memory signal
          - Multi-hop edge recency (num_options) — 2-hop chain recency
          - Pivot affinity (num_options) — multi-hop reachability via pivots
          - Option coverage (num_options) — fraction of WM sequences per option
          - Absolute affinity (num_options) — unnormalized edge weight
          - Option familiarity (num_options) — neighbor density per option
          - Context coverage (1) — fraction of WM sequences matching context
        """
        plain_mean, weighted_mean, meta = self._build_embedding_parts()
        parts = [plain_mean, weighted_mean, meta]

        if option_tokens is not None:
            # Flatten option tokens for relevance query
            flat_options = [t[0] for t in option_tokens if t]

            # Rich relevance signal
            rich = self.query_token_relevance_rich(
                flat_options, context_tokens=context_tokens)

            # Blended (normalized)
            blended = torch.tensor(rich["blended"], dtype=torch.float32)
            if blended.max() > 0:
                blended = blended / (blended.max() + 1e-8)
            parts.append(blended)

            # Outside-only (normalized)
            outside = torch.tensor(rich["outside"], dtype=torch.float32)
            if outside.max() > 0:
                outside = outside / (outside.max() + 1e-8)
            parts.append(outside)

            # Match confidence (already normalized in rich query)
            parts.append(torch.tensor(rich["match_count"], dtype=torch.float32))

            # Edge affinity
            affinity = self.compute_edge_affinity(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(affinity, dtype=torch.float32))

            # Position-invariant relevance
            unpos = self.query_token_relevance_unpositioned(
                flat_options, context_tokens=context_tokens)
            unpos_t = torch.tensor(unpos, dtype=torch.float32)
            if unpos_t.max() > 0:
                unpos_t = unpos_t / (unpos_t.max() + 1e-8)
            parts.append(unpos_t)

            # Neighbor overlap (structural similarity)
            nb_overlap = self.compute_neighbor_overlap(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(nb_overlap, dtype=torch.float32))

            # Edge recency (episodic memory signal)
            edge_rec = self.compute_edge_recency(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(edge_rec, dtype=torch.float32))

            # Multi-hop edge recency (2-hop chain: context → pivot → option)
            multihop_rec = self.compute_multihop_edge_recency(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(multihop_rec, dtype=torch.float32))

            # Pivot affinity (multi-hop reachability via WM-discovered pivots)
            pivot_aff = self.compute_pivot_affinity(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(pivot_aff, dtype=torch.float32))

            # Per-option coverage (how much WM knows about each option)
            opt_cov = self.compute_option_coverage(option_tokens)
            parts.append(torch.tensor(opt_cov, dtype=torch.float32))

            # Absolute affinity (unnormalized edge weight — WM richness)
            abs_aff = self.compute_absolute_affinity(
                context_tokens or [], option_tokens)
            parts.append(torch.tensor(abs_aff, dtype=torch.float32))

            # Option familiarity (neighbor density per option)
            familiarity = self.compute_option_familiarity(option_tokens)
            parts.append(torch.tensor(familiarity, dtype=torch.float32))

            # Context coverage
            parts.append(torch.tensor([rich["context_coverage"]],
                                       dtype=torch.float32))

        return torch.cat(parts)

    # ── Atomic Feature Channels (A-J) ──
    # Each returns a list of floats, one per option. These are the smallest
    # decomposable WM data signals — used as base channels and as building
    # blocks for automated combination testing.

    def compute_edge_distance(self, context_tokens: list[str],
                              option_tokens: list[list[str]],
                              context_weights: dict | None = None,
                              ) -> list[float]:
        """Feature A: Mean edge distance (context→option). Lower = closer in sequences."""
        results = []
        for opts in option_tokens:
            total_d, count = 0.0, 0
            for ctx_tok in context_tokens:
                ctx_id = self.vocab.get(ctx_tok)
                if ctx_id is None:
                    continue
                w = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                for opt_tok in opts:
                    opt_id = self.vocab.get(opt_tok)
                    if opt_id is None:
                        continue
                    edge = self._edges.get((ctx_id, opt_id))
                    if edge:
                        total_d += edge[_E_D] * w
                        count += 1
            # Invert: close distance = high signal. Cap at 10.
            avg_d = (total_d / count) if count > 0 else 10.0
            results.append(max(0.0, 1.0 - avg_d / 10.0))
        return results

    def compute_edge_count(self, context_tokens: list[str],
                           option_tokens: list[list[str]],
                           context_weights: dict | None = None,
                           ) -> list[float]:
        """Feature B: Total co-fire count (context→option edges)."""
        results = []
        for opts in option_tokens:
            total_c = 0.0
            for ctx_tok in context_tokens:
                ctx_id = self.vocab.get(ctx_tok)
                if ctx_id is None:
                    continue
                w = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                for opt_tok in opts:
                    opt_id = self.vocab.get(opt_tok)
                    if opt_id is None:
                        continue
                    edge = self._edges.get((ctx_id, opt_id))
                    if edge:
                        total_c += edge[_E_C] * w
            results.append(total_c)
        return results

    def compute_node_frequency(self, option_tokens: list[list[str]]) -> list[float]:
        """Feature C: Option token observation frequency."""
        results = []
        max_freq = max(self._node_frequency) if self._node_frequency else 1.0
        for opts in option_tokens:
            freq = 0.0
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    freq += self._node_frequency[nid]
            results.append(freq / max(max_freq, 1.0))
        return results

    def compute_node_recency(self, option_tokens: list[list[str]]) -> list[float]:
        """Feature D: Option token recency (1.0 = just seen, decays to 0)."""
        results = []
        for opts in option_tokens:
            rec = 0.0
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    rec = max(rec, self._node_recency[nid])
            results.append(rec)
        return results

    def compute_node_stability(self, option_tokens: list[list[str]]) -> list[float]:
        """Feature E: Option token representation stability (settled = high)."""
        results = []
        for opts in option_tokens:
            stab = 0.0
            count = 0
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    stab += self._node_stability[nid]
                    count += 1
            results.append(stab / max(count, 1))
        return results

    def compute_weight_per_count(self, context_tokens: list[str],
                                  option_tokens: list[list[str]],
                                  context_weights: dict | None = None,
                                  ) -> list[float]:
        """Feature F: Mean edge weight / count ratio (average strength per co-occurrence)."""
        results = []
        for opts in option_tokens:
            total_r, count = 0.0, 0
            for ctx_tok in context_tokens:
                ctx_id = self.vocab.get(ctx_tok)
                if ctx_id is None:
                    continue
                w = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                for opt_tok in opts:
                    opt_id = self.vocab.get(opt_tok)
                    if opt_id is None:
                        continue
                    edge = self._edges.get((ctx_id, opt_id))
                    if edge and edge[_E_C] > 0:
                        total_r += (edge[_E_W] / edge[_E_C]) * w
                        count += 1
            results.append(total_r / max(count, 1))
        return results

    def compute_embedding_cosine(self, context_tokens: list[str],
                                  option_tokens: list[list[str]],
                                  context_weights: dict | None = None,
                                  ) -> list[float]:
        """Feature G: Mean cosine similarity between option and context embeddings."""
        results = []
        # Build context embedding (weighted average)
        ctx_embs = []
        ctx_ws = []
        for tok in context_tokens:
            nid = self.vocab.get(tok)
            if nid is not None:
                ctx_embs.append(self._node_embedding[nid])
                ctx_ws.append(context_weights.get(tok, 1.0) if context_weights else 1.0)
        if not ctx_embs:
            return [0.0] * len(option_tokens)
        ctx_stack = torch.stack(ctx_embs)
        ctx_w = torch.tensor(ctx_ws, dtype=torch.float32)
        ctx_avg = (ctx_stack * ctx_w.unsqueeze(-1)).sum(0) / (ctx_w.sum() + 1e-8)
        ctx_norm = F.normalize(ctx_avg.unsqueeze(0), dim=-1)

        for opts in option_tokens:
            opt_embs = []
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    opt_embs.append(self._node_embedding[nid])
            if not opt_embs:
                results.append(0.0)
                continue
            opt_avg = torch.stack(opt_embs).mean(0)
            opt_norm = F.normalize(opt_avg.unsqueeze(0), dim=-1)
            cos = (ctx_norm * opt_norm).sum().item()
            results.append(max(0.0, cos))  # clamp negative
        return results

    def compute_recency_weighted_affinity(self, context_tokens: list[str],
                                           option_tokens: list[list[str]],
                                           context_weights: dict | None = None,
                                           ) -> list[float]:
        """Feature H: Sum of edge_weight * edge_recency (fresh strong connections)."""
        results = []
        for opts in option_tokens:
            total = 0.0
            for ctx_tok in context_tokens:
                ctx_id = self.vocab.get(ctx_tok)
                if ctx_id is None:
                    continue
                w = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                for opt_tok in opts:
                    opt_id = self.vocab.get(opt_tok)
                    if opt_id is None:
                        continue
                    edge = self._edges.get((ctx_id, opt_id))
                    if edge:
                        total += edge[_E_W] * edge[_E_R] * w
            results.append(total)
        return results

    def compute_distance_filtered_affinity(self, context_tokens: list[str],
                                            option_tokens: list[list[str]],
                                            context_weights: dict | None = None,
                                            ) -> list[float]:
        """Feature I: Edge weight sum for only close co-occurrences (distance < 3)."""
        results = []
        for opts in option_tokens:
            total = 0.0
            for ctx_tok in context_tokens:
                ctx_id = self.vocab.get(ctx_tok)
                if ctx_id is None:
                    continue
                w = context_weights.get(ctx_tok, 1.0) if context_weights else 1.0
                for opt_tok in opts:
                    opt_id = self.vocab.get(opt_tok)
                    if opt_id is None:
                        continue
                    edge = self._edges.get((ctx_id, opt_id))
                    if edge and edge[_E_D] < 3.0:
                        total += edge[_E_W] * w
            results.append(total)
        return results

    def compute_neighbor_count_ratio(self, option_tokens: list[list[str]]) -> list[float]:
        """Feature J: Option neighbor count / max neighbor count (hub vs leaf)."""
        results = []
        max_nb = 1.0
        for opts in option_tokens:
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    max_nb = max(max_nb, len(self._neighbors.get(nid, set())))
        for opts in option_tokens:
            nb = 0
            for tok in opts:
                nid = self.vocab.get(tok)
                if nid is not None:
                    nb = max(nb, len(self._neighbors.get(nid, set())))
            results.append(nb / max_nb)
        return results

    # ── Channel Signal Automation ──
    # Registry of all atomic features and candidate combination testing.

    ATOMIC_FEATURES = {
        "A": "edge_distance",
        "B": "edge_count",
        "C": "node_frequency",
        "D": "node_recency",
        "E": "node_stability",
        "F": "weight_per_count",
        "G": "embedding_cosine",
        "H": "recency_weighted_affinity",
        "I": "distance_filtered_affinity",
        "J": "neighbor_count_ratio",
    }

    def get_compact_state_structured(self, option_tokens: list[list[str]] | None = None,
                                      context_tokens: list[str] | None = None,
                                      context_weights: dict[str, float] | None = None,
                                      ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Structured compact state — variable-width option support.

        Args:
            context_weights: optional {token: weight} map. When provided,
                each channel computation weights context token contributions
                by these values. Used for confidence-modulated context
                weighting — early (original) tokens get higher weight than
                late (enriched) tokens, modulated by AN confidence.

        Returns:
            context_tensor: shape (context_dim,) — embeddings + meta + coverage
            option_tensor:  shape (N, 9) where N = len(option_tokens), or None
        """
        plain_mean, weighted_mean, meta = self._build_embedding_parts()

        if option_tokens is None:
            context = torch.cat([plain_mean, weighted_mean, meta,
                                 torch.zeros(1),   # coverage
                                 torch.zeros(1)])  # env_flag (answers_ready)
            return context, None

        flat_options = [t[0] for t in option_tokens if t]
        num_options = len(flat_options)

        cw = context_weights  # shorthand

        # Per-option self-exclusion: for each option, remove only THAT
        # option's tokens from context for GRAPH-BASED channels. This
        # prevents self-boosting from shared edges while preserving
        # question tokens that happen to match a different option.
        #
        # POSITIONAL channels (blended, outside, match_count) use the
        # FULL unfiltered context. Positional matching doesn't have a
        # self-boosting problem — a token at its own position in context
        # is correctly scored as "inside." Per-option exclusion would
        # shorten the positional match and inflate scores for context
        # tokens that appear as options (e.g., Sequence domain).
        full_ctx = context_tokens or []

        per_option_channels = []
        for oi in range(num_options):
            opt_toks_i = option_tokens[oi]  # tokens for this option
            excl_set = set(opt_toks_i)

            # Filtered context for graph channels only
            if context_tokens and excl_set:
                ctx_i = [t for t in context_tokens if t not in excl_set]
                if not ctx_i:
                    ctx_i = context_tokens  # fallback if all removed
            else:
                ctx_i = context_tokens or []

            cw_i = cw
            if cw_i and excl_set:
                cw_i = {k: v for k, v in cw_i.items() if k not in excl_set}

            # Single-option lists for channel methods
            single_opt = [option_tokens[oi]]
            single_flat = [flat_options[oi]]

            # Positional channels: FULL context (no exclusion)
            rich = self.query_token_relevance_rich(
                single_flat, context_tokens=full_ctx, context_weights=cw)
            blended = rich["blended"][0]
            outside = rich["outside"][0]
            match_ct = rich["match_count"][0]

            # Graph-based channels: FILTERED context (per-option exclusion)
            affinity = self.compute_edge_affinity(
                ctx_i, single_opt, context_weights=cw_i)[0]
            unpos = self.query_token_relevance_unpositioned(
                single_flat, context_tokens=ctx_i, context_weights=cw_i)[0]
            nb_overlap = self.compute_neighbor_overlap(
                ctx_i, single_opt, context_weights=cw_i)[0]
            edge_rec = self.compute_edge_recency(
                ctx_i, single_opt, context_weights=cw_i)[0]
            multihop_rec = self.compute_multihop_edge_recency(
                ctx_i, single_opt, context_weights=cw_i)[0]
            pivot_aff = self.compute_pivot_affinity(
                ctx_i, single_opt, context_weights=cw_i)[0]
            opt_cov = self.compute_option_coverage(single_opt)[0]
            abs_aff = self.compute_absolute_affinity(
                ctx_i, single_opt, context_weights=cw_i)[0]
            familiarity = self.compute_option_familiarity(single_opt)[0]
            seq_cooc = self.compute_sequence_cooccurrence(
                ctx_i, single_opt)[0]

            # Atomic features (computed per-option with filtered context)
            edge_dist = self.compute_edge_distance(ctx_i, single_opt, cw_i)[0]
            edge_cnt = self.compute_edge_count(ctx_i, single_opt, cw_i)[0]
            node_freq = self.compute_node_frequency(single_opt)[0]
            node_rec = self.compute_node_recency(single_opt)[0]
            node_stab = self.compute_node_stability(single_opt)[0]
            wt_per_ct = self.compute_weight_per_count(ctx_i, single_opt, cw_i)[0]
            emb_cos = self.compute_embedding_cosine(ctx_i, single_opt, cw_i)[0]
            rec_aff = self.compute_recency_weighted_affinity(ctx_i, single_opt, cw_i)[0]
            dist_aff = self.compute_distance_filtered_affinity(ctx_i, single_opt, cw_i)[0]
            nb_ratio = self.compute_neighbor_count_ratio(single_opt)[0]

            per_option_channels.append([
                blended, outside, match_ct, affinity,           # 0-3
                unpos, nb_overlap, edge_rec, multihop_rec,      # 4-7
                pivot_aff, opt_cov, abs_aff, familiarity,       # 8-11
                seq_cooc,                                        # 12
                0.0,  # ch13: seq_forward (filled below)
                0.0,  # ch14: seq_backward (filled below)
                edge_dist,    # ch15: Feature A
                edge_cnt,     # ch16: Feature B
                node_freq,    # ch17: Feature C
                node_rec,     # ch18: Feature D
                node_stab,    # ch19: Feature E
                wt_per_ct,    # ch20: Feature F
                emb_cos,      # ch21: Feature G
                rec_aff,      # ch22: Feature H
                dist_aff,     # ch23: Feature I
                nb_ratio,     # ch24: Feature J
                0.0,          # ch25: candidate slot (filled below)
            ])

        # Sliding window signal: computed once for ALL options using FULL context.
        # Returns separate forward/backward scores (both positive, 0-1).
        if full_ctx and option_tokens:
            sw_fwd, sw_bwd = self.compute_sliding_window_signal(full_ctx, option_tokens)
            for oi in range(num_options):
                per_option_channels[oi][13] = sw_fwd[oi]
                per_option_channels[oi][14] = sw_bwd[oi]

        option_tensor = torch.tensor(per_option_channels, dtype=torch.float32)

        # Normalize channels that need it (across all options)
        for ch_idx in [0, 1, 4]:  # blended, outside, unpos
            col = option_tensor[:, ch_idx]
            if col.max() > 0:
                option_tensor[:, ch_idx] = col / (col.max() + 1e-8)

        # Store context coverage from last option's rich query
        _last_ctx_coverage = rich["context_coverage"]

        # Apply channel attenuation (gradual curriculum for query tokens)
        if self._channel_attenuation < 1.0:
            option_tensor *= self._channel_attenuation

        # Apply query token overrides at full strength (bypass attenuation)
        if self._channel_overrides:
            for ch_idx, override in self._channel_overrides.items():
                n = min(len(override), num_options)
                option_tensor[:n, ch_idx] = torch.tensor(
                    override[:n], dtype=torch.float32)
                if n < num_options:
                    option_tensor[n:, ch_idx] = 0.0

        # Apply disabled channels (zeroed unless overridden above)
        if self._disabled_channels:
            for ch_idx in self._disabled_channels:
                if ch_idx not in self._channel_overrides:
                    option_tensor[:, ch_idx] = 0.0

        # Cache per-option novelty targets.
        # novelty = 1 - mean(familiarity channels).
        _nov_channels = [5, 6, 7, 11, 12]
        _valid = [c for c in _nov_channels if c < option_tensor.shape[-1]]
        if _valid:
            _fam = option_tensor[:, _valid].mean(dim=-1)
            self._last_novelty_targets = (1.0 - _fam.clamp(0.0, 1.0)).detach()
        else:
            self._last_novelty_targets = None

        # Control tokens use «delimited» unique IDs — their WM graph
        # connections reflect actual control usage, not English word noise.
        # No zeroing needed: the AN sees real context-dependent signals.

        # Control token ID — fixed value per control token. Appended as
        # the LAST channel (after all data channels). Additional signal on top
        # distinguishable signal regardless of attenuation or WM state.
        ctrl_id_channel = torch.zeros(num_options)
        for i, opt in enumerate(flat_options):
            ctrl_id_channel[i] = self._control_token_ids.get(opt, 0.0)
        option_tensor = torch.cat(
            [option_tensor, ctrl_id_channel.unsqueeze(-1)], dim=-1)

        # Context: embeddings + meta + coverage + env_flag
        coverage = torch.tensor([rich["context_coverage"]], dtype=torch.float32)
        env_flag = torch.zeros(1)  # set by caller (e.g., answers_ready)
        context = torch.cat([plain_mean, weighted_mean, meta, coverage, env_flag])

        return context, option_tensor

    # ── WM-State Scoring (Phase 1) ──────────────────────────────────

    def activate_image(self, rows):
        self.activate_bytes(rows)

    def activate_bytes(self, rows, *, register=True):
        """Use existing byte nodes, preserving raw bytes even across learned merges."""
        from .shutter import label
        names = [label(bytes([b])) for b in rows]
        if register:
            self.register_prompt_tokens(names)
        for distance, name in enumerate(reversed(names)):
            nid = self.vocab.get(name)
            if nid is None:
                continue
            self._ctx_activation[nid] = max(self._ctx_activation.get(nid, 0), .97**distance)
            self._ctx_activation_count[nid] = self._ctx_activation_count.get(nid, 0) + 1
        if self.byte_shutter:
            # Activate learned multi-byte chunks too, without observing tool output.
            for frame in self.byte_shutter.segment(rows):
                for token in frame:
                    if token not in names:
                        nid = self.vocab.get(token)
                        if nid is None:
                            continue
                        self._ctx_activation[nid] = max(self._ctx_activation.get(nid, 0), .9)
        self._ctx_emb_dirty = True
        self._cached_activation_summary = self._cached_familiarity = None

    def recall_suffix(self, tokens):
        """Vote for direct successors of the longest matching input suffix."""
        from collections import Counter
        ids = [self.vocab.get(t) for t in tokens[-4:]]
        if self._by_position is None:
            # Share the existing posting sets. No sequence copies or checkpoint growth.
            self._by_position = defaultdict(dict)
            for (i, pos), posting in self._token_pos_sequences.items():
                self._by_position[pos][i] = posting
        index = self._token_pos_sequences
        matches = {}
        if ids and ids[-1] is not None:
            for pos in range(self._max_seq_pos):
                posting = index.get((ids[-1], pos))
                if posting:
                    matches[pos] = posting
        levels = [matches]
        for offset, i in enumerate(reversed(ids[:-1]), 1):
            if i is None:
                break
            matches = {p: shared for p, seqs in matches.items()
                       if (other := index.get((i, p-offset))) and (shared := seqs & other)}
            if not matches:
                break
            levels.append(matches)

        self.clear_context_activation()
        for depth in range(len(levels), 0, -1):
            votes = Counter()
            for pos, seqs in levels[depth-1].items():
                for i, posting in self._by_position.get(pos+1, {}).items():
                    if self.reverse_vocab.get(i) in self._control_tokens:
                        continue
                    n = len(seqs & posting)
                    if n:
                        votes[i] += n
            if votes:
                peak = max(votes.values())
                for i, count in votes.most_common(64):
                    self._ctx_activation[i] = count / peak
                    self._ctx_activation_count[i] = count
                return depth
        return 0

    def suppress_context(self, tokens):
        """Remove literal input words from activation without editing memory or draft."""
        blocked = set(" ".join(tokens).casefold().split())
        remove = [i for i in self._ctx_activation
                  if self.reverse_vocab.get(i, "").strip().casefold() in blocked]
        for i in remove:
            self._ctx_activation.pop(i)
            self._ctx_activation_count.pop(i, None)
        self._ctx_emb_dirty = True
        self._cached_activation_summary = self._cached_familiarity = None
        return len(remove)

    def navigate_sequence(self, anchor, direction):
        """One hop using indexed adjacency. Ordinary co-occurrence is often symmetric."""
        from heapq import nlargest
        if anchor is None or direction not in (-1, 1):
            return 0
        index = self._token_pos_sequences
        positions = [(p + direction, index[anchor, p])
                     for p in range(getattr(self, "_max_seq_pos", 0) + 1)
                     if p + direction >= 0 and (anchor, p) in index]
        if not positions:
            return 0
        neighbors = (i for i in self._neighbors.get(anchor, ())
                     if self.reverse_vocab.get(i) not in self._control_tokens)
        def support(i):
            return sum(len(seqs & other) for p, seqs in positions
                       if (other := index.get((i, p))))
        hits = nlargest(8, ((count, -i) for i in neighbors if (count := support(i))))
        for count, neg_id in hits:
            i = -neg_id
            self._ctx_activation[i] = max(self._ctx_activation.get(i, 0), count / hits[0][0])
            self._ctx_activation_count[i] = self._ctx_activation_count.get(i, 0) + 1
        if hits:
            self._ctx_emb_dirty = True
            self._cached_activation_summary = self._cached_familiarity = None
        return len(hits)

    def activate_context(self, tokens: list[str]) -> None:
        """Absorb context tokens into WM activation state.

        Each token sets its node activation to 1.0. All previously-activated
        nodes decay by _ctx_activation_decay per token. This encodes temporal
        order in the activation values: first token has lowest activation,
        most recent has highest.

        After literal activation, does a small automatic 1-hop spread:
        top-3 strongest neighbors per activated node at 0.3 weight. This
        gives the context embedding enough dimensionality to distinguish
        domain types without requiring explicit retrieve calls.
        """
        for token in tokens:
            if token not in self.vocab:
                continue
            node_id = self.vocab[token]

            # Decay all existing activations
            decay = self._ctx_activation_decay
            for nid in self._ctx_activation:
                self._ctx_activation[nid] *= decay

            # Activate this token
            self._ctx_activation[node_id] = 1.0
            self._ctx_activation_count[node_id] = (
                self._ctx_activation_count.get(node_id, 0) + 1)

        # Mini auto-spread: top-3 strongest neighbors per directly-activated node
        # at 0.3 weight. Fixed cost, domain-agnostic, enriches context embedding.
        _AUTO_SPREAD_K = 3
        _AUTO_SPREAD_WEIGHT = 0.3
        spread_nodes = {}
        for nid in list(self._ctx_activation_count.keys()):
            nbs = self._neighbors.get(nid, set())
            if not nbs:
                continue
            # Rank neighbors by edge weight, pick top-K
            # Skip control tokens and structural tokens from spread
            scored = []
            for nb_id in nbs:
                if nb_id in self._ctx_activation:
                    continue  # skip already-activated
                # Skip control/structural tokens
                nb_name = self.reverse_vocab.get(nb_id, '')
                if nb_name.startswith('«') or nb_name in ('?', '??', '???', '::', 'context:', 'options:'):
                    continue
                edge = self._edges.get((nid, nb_id)) or self._edges.get((nb_id, nid))
                if edge:
                    scored.append((nb_id, edge[0]))
            scored.sort(key=lambda x: x[1], reverse=True)
            for nb_id, _ in scored[:_AUTO_SPREAD_K]:
                if nb_id not in spread_nodes or spread_nodes[nb_id] < _AUTO_SPREAD_WEIGHT:
                    spread_nodes[nb_id] = _AUTO_SPREAD_WEIGHT
        for nb_id, weight in spread_nodes.items():
            if nb_id not in self._ctx_activation:
                self._ctx_activation[nb_id] = weight

        if self.byte_shutter:
            self.byte_shutter.activate(self, tokens)

        # Refresh edge_activation for edges between co-activated nodes.
        # When two nodes are both active, their edge "lights up" — connection_strength
        # and threshold get updated, edge_activation refreshes to 1.0.
        if len(self._ctx_activation) > 1:
            act_ids = list(self._ctx_activation.keys())
            # Cap to top-20 activated nodes to bound cost
            if len(act_ids) > 20:
                act_ids = sorted(act_ids, key=lambda n: self._ctx_activation[n],
                                 reverse=True)[:20]
            act_set = set(act_ids)
            for nid in act_ids:
                for nb_id in self._neighbors.get(nid, set()):
                    if nb_id not in act_set:
                        continue
                    edge = self._edges.get((nid, nb_id))
                    if edge and len(edge) > _E_EA:
                        edge = list(edge)
                        edge[_E_CS] += 1.0
                        act_diff = abs(self._ctx_activation[nid] -
                                       self._ctx_activation[nb_id])
                        old_cs = edge[_E_CS]
                        edge[_E_TH] = (edge[_E_TH] * (old_cs - 1) + act_diff) / old_cs
                        edge[_E_EA] = 1.0
                        self._edges[(nid, nb_id)] = edge

        # Cache embedding centroid for scoring
        self._ctx_emb_centroid = None
        self._ctx_emb_dirty = True
        self._cached_activation_summary = None

    def step_decay_activation(self, factor: float = 0.995) -> None:
        """Apply small decay to all activations. Call once per step.

        Gradually fades stale signal so recent activations dominate.
        Nodes that decay below 0.005 are pruned to keep the set lean.
        """
        if not self._ctx_activation:
            return
        to_remove = []
        for nid in self._ctx_activation:
            self._ctx_activation[nid] *= factor
            if self._ctx_activation[nid] < 0.005:
                to_remove.append(nid)
        for nid in to_remove:
            del self._ctx_activation[nid]
            self._ctx_activation_count.pop(nid, None)
        self._ctx_emb_dirty = True
        self._cached_familiarity = None
        self._cached_activation_summary = None

    def clear_context_activation(self) -> None:
        """Reset context activation state (call between episodes)."""
        self._ctx_activation.clear()
        self._ctx_activation_count.clear()
        self._ctx_emb_centroid = None
        self._ctx_emb_dirty = True
        self._cached_activation_summary = None
        self._cached_familiarity = None

    _cached_activation_summary: list[float] | None = None
    _cached_familiarity: float | None = None

    # Growth tracking — sliding window for growth rate computation
    _GROWTH_WINDOW: int = 50  # number of snapshots to keep

    def record_growth_snapshot(self):
        """Record current node/edge counts for growth rate computation.

        Call once per episode/step boundary. The growth rate is computed
        over the sliding window of snapshots.
        """
        self._growth_snapshots.append((len(self.vocab), len(self._edges)))
        if len(self._growth_snapshots) > self._GROWTH_WINDOW:
            self._growth_snapshots = self._growth_snapshots[-self._GROWTH_WINDOW:]

    def compute_growth_rate(self) -> float:
        """Compute normalized WM growth rate over the sliding window.

        Returns 0-1 value. 0.5 = neutral (including warm-up), 1 = rapid growth.
        Uses sigmoid-like normalization so it's scale-invariant.

        Growth is measured as (current - earliest) / earliest for both
        nodes and edges, then combined and squashed.
        """
        import math
        if len(self._growth_snapshots) < 2:
            return 0.5

        old_nodes, old_edges = self._growth_snapshots[0]
        new_nodes, new_edges = self._growth_snapshots[-1]

        # Relative growth rates
        node_growth = (new_nodes - old_nodes) / max(old_nodes, 1)
        edge_growth = (new_edges - old_edges) / max(old_edges, 1)

        # Combined growth (edges weighted more — they carry more information)
        raw_growth = 0.4 * node_growth + 0.6 * edge_growth

        # Sigmoid normalization: 0.5 at no growth, approaches 1 at high growth
        # Scale factor 10 means ~5% growth → ~0.62, ~20% growth → ~0.88
        return 1.0 / (1.0 + math.exp(-10.0 * raw_growth))

    def compute_familiarity(self) -> float:
        """Compute a 0-1 scalar measuring how familiar the current WM state is.

        Combines three signals from the activation summary:
          - n_activated_norm (feature 0): how many nodes are activated
          - edge_density (feature 4): how interconnected activated nodes are
          - n_sequences_norm (feature 5): training sequence coverage
          - mean_degree_norm (feature 3): connectivity of activated nodes

        Returns 0.0 when no nodes are activated (completely unfamiliar),
        approaches 1.0 when activation is in well-connected, well-trained territory.

        Cached — only recomputed when activation state changes.
        """
        if self._cached_familiarity is not None and not self._ctx_emb_dirty:
            return self._cached_familiarity

        if not self._ctx_activation:
            self._cached_familiarity = 0.0
            return 0.0

        summary = self._compute_activation_summary()
        # Weighted combination: coverage(0.3) + density(0.3) + seq_coverage(0.3) + degree(0.1)
        fam = (0.3 * summary[0]    # n_activated_norm
             + 0.3 * summary[4]    # edge_density
             + 0.3 * summary[5]    # n_sequences_norm
             + 0.1 * summary[3])   # mean_degree_norm
        fam = max(0.0, min(1.0, fam))
        self._cached_familiarity = fam
        return fam

    def compute_activation_confidence(self) -> float:
        """Compute 0-1 confidence based on activated edge fraction.

        Raw signal: count of edges touching at least one activated node / total edges.
        This fraction is small and changes subtly step-to-step, so we maintain a
        running EMA mean+variance and output a sigmoid-normalized z-score.
        Result: 0.5 = average activation coverage, >0.5 = above average, <0.5 = below.

        Returns 0.0 when no nodes are activated.
        """
        if not self._ctx_activation:
            return 0.0
        total_edges = len(self._edges)
        if total_edges == 0:
            return 0.0
        # Count edges with at least one activated endpoint
        activated_set = set(self._ctx_activation.keys())
        activated_edges = 0
        for n in activated_set:
            activated_edges += len(self._neighbors.get(n, set()))
        # Raw fraction
        frac = activated_edges / total_edges
        # Update running EMA (alpha=0.05 for smooth baseline)
        alpha = 0.05
        self._act_conf_ema_count += 1
        if self._act_conf_ema_count == 1:
            self._act_conf_ema = frac
            self._act_conf_ema_var = 1e-4
        else:
            delta = frac - self._act_conf_ema
            self._act_conf_ema += alpha * delta
            self._act_conf_ema_var = (1 - alpha) * self._act_conf_ema_var + alpha * delta * delta
        # Z-score relative to running stats, then sigmoid to 0-1
        std = max(math.sqrt(self._act_conf_ema_var), 1e-6)
        z = (frac - self._act_conf_ema) / std
        # Sigmoid with steepness 1.0 on z-score: ±2 std → 0.12/0.88
        return 1.0 / (1.0 + math.exp(-z))

    def compute_activation_fingerprint(self) -> list[float]:
        """Return 8-dim activation landscape fingerprint for head training.

        Public wrapper around _compute_activation_summary(). Used to measure
        state change magnitude between steps (before/after action).
        """
        return list(self._compute_activation_summary())

    def _compute_activation_summary(self, node_filter: set | None = None) -> list[float]:
        """Compute 8 high-level features describing the current activation landscape.

        Cached — only recomputed when _ctx_emb_dirty is True (full view only).
        No internal spreading (retrieve handles that now).

        Args:
            node_filter: If provided, only include activated nodes whose IDs are
                         in this set. Used for split-WM bagged views.

        Features:
          0: n_activated_norm  — log-scaled count of activated nodes
          1: activation_std    — std of activation values (0=uniform, high=peaked)
          2: activation_entropy — Shannon entropy of activation distribution
          3: mean_degree       — log-scaled mean neighbor count of activated nodes
          4: edge_density      — sampled edge density among activated nodes
          5: n_sequences_norm  — log-scaled fraction of sequences covered
          6: mean_hub_score    — mean hub score relative to max activated hub
          7: activation_spread — fraction of activated nodes from spreading (act < 0.5)
        """
        # Use cache only for unfiltered (full) view
        if node_filter is None:
            if not self._ctx_emb_dirty and self._cached_activation_summary is not None:
                return self._cached_activation_summary

        import math

        if not self._ctx_activation:
            result = [0.0] * 8
            if node_filter is None:
                self._ctx_emb_dirty = False
                self._cached_activation_summary = result
            return result

        # Build filtered activation dict
        if node_filter is not None:
            filtered_act = {k: v for k, v in self._ctx_activation.items()
                           if k in node_filter}
        else:
            filtered_act = self._ctx_activation

        if not filtered_act:
            result = [0.0] * 8
            if node_filter is None:
                self._ctx_emb_dirty = False
                self._cached_activation_summary = result
            return result

        act_vals = list(filtered_act.values())
        n_direct = len(act_vals)

        # 0: log-scaled count
        n_activated_norm = math.log(1 + n_direct) / math.log(501)

        # 1: activation std
        mean_act = sum(act_vals) / n_direct
        var = sum((v - mean_act) ** 2 for v in act_vals) / n_direct
        activation_std = math.sqrt(var)
        activation_std_norm = 2 * activation_std / (1 + 2 * activation_std)

        # 2: activation entropy
        act_sum = sum(act_vals)
        entropy = 0.0
        if act_sum > 0 and n_direct > 1:
            for v in act_vals:
                p = v / act_sum
                if p > 1e-10:
                    entropy -= p * math.log(p)
            max_entropy = math.log(n_direct)
            entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        # 3: mean degree (log-scaled)
        total_degree = 0
        max_hub = 1
        for nid in filtered_act:
            nbs = self._neighbors.get(nid)
            if nbs:
                n = len(nbs)
                total_degree += n
                if n > max_hub:
                    max_hub = n
        mean_degree = total_degree / n_direct
        mean_degree_norm = math.log(1 + mean_degree) / math.log(1001)

        # 4: edge density — sample up to 100 pairs
        if n_direct <= 1:
            edge_density = 0.0
        elif n_direct <= 15:
            direct_ids = list(filtered_act.keys())
            edge_count = 0
            possible = n_direct * (n_direct - 1)
            for i, a in enumerate(direct_ids):
                for b in direct_ids[i + 1:]:
                    if (a, b) in self._edges or (b, a) in self._edges:
                        edge_count += 1
            edge_density = (2 * edge_count / possible) if possible > 0 else 0.0
        else:
            import random
            direct_ids = list(filtered_act.keys())
            hits = 0
            samples = 100
            for _ in range(samples):
                a, b = random.sample(direct_ids, 2)
                if (a, b) in self._edges or (b, a) in self._edges:
                    hits += 1
            edge_density = hits / samples

        # 5: sequence coverage (sample-based for large activations)
        if n_direct <= 50:
            covered_seqs = set()
            for nid in filtered_act:
                seqs = self._token_sequences.get(nid)
                if seqs:
                    covered_seqs.update(seqs)
            total_seqs = max(getattr(self, '_sequence_counter', 0), 1)
            n_sequences_norm = math.sqrt(min(len(covered_seqs) / total_seqs, 1.0))
        else:
            # Sample 50 activated nodes
            import random
            sample = random.sample(list(filtered_act.keys()), 50)
            covered = set()
            for nid in sample:
                seqs = self._token_sequences.get(nid)
                if seqs:
                    covered.update(seqs)
            total_seqs = max(getattr(self, '_sequence_counter', 0), 1)
            est_frac = len(covered) / total_seqs * (n_direct / 50)
            n_sequences_norm = math.sqrt(min(est_frac, 1.0))

        # 6: mean hub score relative to max activated hub
        mean_hub_norm = (mean_degree / max_hub) if max_hub > 0 else 0.0

        # 7: spread ratio — fraction of nodes with low activation (from spreading)
        n_spread = sum(1 for v in act_vals if v < 0.5)
        spread = n_spread / n_direct if n_direct > 0 else 0.0

        result = [
            n_activated_norm,
            activation_std_norm,
            entropy,
            mean_degree_norm,
            edge_density,
            n_sequences_norm,
            mean_hub_norm,
            spread,
        ]
        if node_filter is None:
            self._ctx_emb_dirty = False
            self._cached_activation_summary = result
        return result

    # ── Percentile Diff Encoding ──────────────────────────────────

    _FINGERPRINT_P = 8   # number of bands (fixed partition of ALL WM nodes by ID)
    _FINGERPRINT_K = 59  # stats per band (see docstring)

    def _compute_band_stats(self, band_node_ids: list[range] | list[list[int]],
                            act: dict[int, float],
                            act_set: set[int],
                            act_threshold: float = 0.0,
                            direct_ctx_ids: set[int] | None = None,
                            opt_id: int = -1,
                            ) -> list[float]:
        """Compute K stats for each band. Returns flat list of len(bands)*K floats.

        Each band is an iterable of node IDs. Stats aggregate over the
        activated subset within each band.
        act_threshold: minimum activation for a neighbor to be included in
        edge stats and chain computation. Filters weakly-activated nodes
        from the expensive neighbor traversal.
        direct_ctx_ids: node IDs directly in context (act=1.0, not spread).
        Used for context-exclusive AWE channels.

        Stats per band (K=51):
        Activation shape:
          0:     activated_fraction
          1:     mean_activated_index (avg position 0..1 of activated nodes in band)
          2-5:   activation          {mean, min, max, sum}
        Node properties (of activated nodes):
          6-9:   frequency           {mean, min, max, sum}  (log-normalized)
          10-13: recency             {mean, min, max, sum}
          14-16: stability           {mean, min, max}
          17-19: familiarity         {mean, min, max}       (total nb weight, log-norm)
          20-22: seq_count           {mean, min, max}       (sequences per node, log-norm)
        Edge properties (activated→activated edges within band):
          23-26: edge_weight         {mean, min, max, sum}
          27-29: edge_distance       {mean, min, max}
          30:    edge_recency_mean
        Counts:
          31:    activated_nb_count   (activated neighbors across all bands, log-norm)
        Within-band chain structure (connected components of activated nodes):
          32:    max_chain_len       (log-norm relative to band)
          33:    chain_count         (log-norm)
          34:    interior_fraction   (nodes with 2+ within-band activated neighbors)
        Activation-weighted:
          35:    act_weighted_edge_sum   (sum of edge_weight * act_a * act_b, log-norm)
          36:    act_weighted_proximity  (sum of act_a * act_b / (edge_dist + 0.1), log-norm)
          37:    act_weighted_freq_mean  (sum(freq * act) / sum(act) — activation-weighted mean freq)
        Context-exclusive:
          38:    ctx_only_awe_sum        (AWE only counting edges to direct context tokens, log-norm)
          39:    differential_awe        (AWE to pre-existing activated nbs minus AWE to option-spread nbs, log-norm)
        Structural:
          40:    triangle_closure        (sum of min(ew_OA, ew_OB, ew_AB)*act_A*act_B for all activated pairs A,B sharing edge)
          41:    recency_gradient_align  (correlation between edge weights to activated nbs and their activation values)
        Directional edge AWE:
          42:    outgoing_awe            (sum of edge(nid→nb).weight * act_nid * act_nb — this node predicts neighbors)
          43:    incoming_awe            (sum of edge(nb→nid).weight * act_nid * act_nb — neighbors predict this node)
        New discriminative signals (S78):
          44:    option_nb_act_count     (# of option token's direct neighbors that are activated in this band, log-norm)
          45:    seq_chain_match         (longest consecutive sequence chain between option token and activated band nodes, log-norm)
          46:    harmonic_nb_overlap     (harmonic mean of neighbor overlap between option and each activated node)
          47:    act_exclusion_frac      (fraction of option's activated nbs unique to option simulation vs baseline)
          48:    context_gap_bridge      (does option create edges to both left-of-gap and right-of-gap context tokens)
          49:    triangulation_density   (mean shared-neighbor count between option token and activated nodes, log-norm)
          50:    inv_freq_awe            (AWE weighted by inverse frequency — rare connected tokens = stronger evidence)
        Edge metadata aggregates (rich edge fields — connection_strength, threshold, edge_activation):
          51:    edge_cs_mean            (mean connection_strength of activated edges in band)
          52:    edge_cs_max             (max connection_strength)
          53:    edge_cs_sum             (sum connection_strength, log-norm)
          54:    edge_th_mean            (mean threshold of activated edges)
          55:    edge_th_max             (max threshold)
          56:    edge_ea_mean            (mean edge_activation of activated edges)
          57:    edge_ea_max             (max edge_activation)
          58:    edge_ea_sum             (sum edge_activation, log-norm)
        """
        import math as _math

        K = self._FINGERPRINT_K
        _inf = float('inf')
        result = []

        # Preserve node order for reductions and capped samples. Only scan
        # active IDs, even when the vocabulary has grown much larger.
        from bisect import bisect_left
        active_ids = sorted(nid for nid, value in act.items() if value > 0)
        for band_nodes in band_node_ids:
            bl = len(band_nodes)

            if bl == 0:
                result.extend([0.0] * K)
                continue

            if isinstance(band_nodes, range) and band_nodes.step == 1:
                start = bisect_left(active_ids, band_nodes.start)
                end = bisect_left(active_ids, band_nodes.stop, start)
                activated_in_band = [(nid, act[nid]) for nid in active_ids[start:end]]
            else:
                activated_in_band = [(nid, act[nid]) for nid in band_nodes
                                     if act.get(nid, 0.0) > 0.0]

            n_act = len(activated_in_band)

            if n_act == 0:
                result.extend([0.0] * K)
                continue

            # Activation shape
            activated_frac = n_act / bl
            # Mean activated index: position within band's node list (0..1)
            # For contiguous bands: (nid - band_start) / (bl - 1)
            # For strided bands: index within the band's node list
            if isinstance(band_nodes, range):
                band_start = band_nodes.start
                s_idx = sum((nid - band_start) for nid, _ in activated_in_band)
            else:
                # Build position lookup for non-contiguous bands
                _pos = {nid: i for i, nid in enumerate(band_nodes)}
                s_idx = sum(_pos[nid] for nid, _ in activated_in_band)
            mean_act_idx = (s_idx / n_act) / max(bl - 1, 1)

            # Accumulators over activated nodes — single pass
            s_act = 0.0;  mn_act = _inf;  mx_act = -_inf
            s_freq = 0.0; mn_freq = _inf; mx_freq = -_inf
            s_rec = 0.0;  mn_rec = _inf;  mx_rec = -_inf
            s_stab = 0.0; mn_stab = _inf; mx_stab = -_inf
            s_fam = 0.0;  mn_fam = _inf;  mx_fam = -_inf
            s_seq = 0.0;  mn_seq = _inf;  mx_seq = -_inf
            s_ew = 0.0;   mn_ew = _inf;   mx_ew = -_inf;  ew_ct = 0
            s_ed = 0.0;   mn_ed = _inf;   mx_ed = -_inf;  ed_ct = 0
            s_er = 0.0;   er_ct = 0
            s_act_nb = 0
            s_awe = 0.0   # activation-weighted edge sum
            s_awp = 0.0   # activation-weighted proximity (act*act / (dist+0.1))
            s_awf = 0.0   # activation-weighted frequency sum
            s_awf_w = 0.0 # activation weight sum (for weighted mean)
            s_ctx_awe = 0.0  # context-exclusive AWE (only direct context neighbors)
            s_pre_awe = 0.0  # AWE to pre-existing activated neighbors (not option-spread)
            s_spread_awe = 0.0  # AWE to option-spread-only neighbors
            s_out_awe = 0.0  # directional: outgoing edge weight (nid→nb) * act * act
            s_in_awe = 0.0   # directional: incoming edge weight (nb→nid) * act * act
            _dci = direct_ctx_ids or set()
            s_inv_freq_awe = 0.0  # inverse-frequency-weighted AWE

            # Edge metadata accumulators (connection_strength, threshold, edge_activation)
            s_ecs = 0.0; mx_ecs = -_inf  # connection_strength sum, max
            s_eth = 0.0; mx_eth = -_inf  # threshold sum, max
            s_eea = 0.0; mx_eea = -_inf  # edge_activation sum, max
            em_ct = 0  # count of edges with metadata

            # For S1 (triangle closure) and S2 (recency gradient alignment):
            # Collect (nb_id, edge_weight, activation) per node for post-loop computation
            _node_active_nb_data: dict[int, list[tuple[int, float, float]]] = {}  # nid -> [(nb_id, ew, nb_act)]

            # Within-band activated adjacency for chains
            band_act_set = set(nid for nid, _ in activated_in_band)
            band_adj: dict[int, set[int]] = {nid: set() for nid in band_act_set}

            for nid, av in activated_in_band:
                s_act += av
                if av < mn_act: mn_act = av
                if av > mx_act: mx_act = av

                # Node properties
                if nid < len(self._node_frequency):
                    f = self._node_frequency[nid]
                    r = self._node_recency[nid]
                    st = self._node_stability[nid]
                    fm = self._nb_total_weight[nid]
                else:
                    f = r = st = fm = 0.0
                s_freq += f; s_rec += r; s_stab += st; s_fam += fm
                s_awf += f * av; s_awf_w += av
                if f < mn_freq: mn_freq = f
                if f > mx_freq: mx_freq = f
                if r < mn_rec: mn_rec = r
                if r > mx_rec: mx_rec = r
                if st < mn_stab: mn_stab = st
                if st > mx_stab: mx_stab = st
                if fm < mn_fam: mn_fam = fm
                if fm > mx_fam: mx_fam = fm

                sc = len(self._token_sequences.get(nid, ()))
                s_seq += sc
                if sc < mn_seq: mn_seq = sc
                if sc > mx_seq: mx_seq = sc

                # Neighbor pass — only check activated neighbors (intersection)
                # Instead of iterating all neighbors (can be thousands) and
                # filtering to activated ones, intersect the small activation
                # set with the neighbor set directly.
                if av < act_threshold:
                    active_nbs = ()
                else:
                    nbs = self._neighbors.get(nid, set())
                    active_nbs = act_set & nbs if len(nbs) > len(act_set) else [n for n in nbs if n in act_set]
                for nb_id in active_nbs:
                    nb_av = act.get(nb_id, 0.0)
                    if nb_av <= 0.0:
                        continue
                    s_act_nb += 1
                    # Within-band activated edge
                    if nb_id in band_act_set:
                        band_adj[nid].add(nb_id)
                    e_out = self._edges.get((nid, nb_id))
                    e_in = self._edges.get((nb_id, nid))
                    edge = e_out or e_in
                    if edge:
                        w = edge[_E_W]
                        s_ew += w; ew_ct += 1
                        # Collect for structural channels (S1/S2)
                        if nid not in _node_active_nb_data:
                            _node_active_nb_data[nid] = []
                        _node_active_nb_data[nid].append((nb_id, w, nb_av))
                        # Activation-weighted edge: weight * act_a * act_b
                        s_awe += w * av * nb_av
                        s_awp += av * nb_av / (edge[_E_D] + 0.1)
                        # Directional AWE
                        act_prod = av * nb_av
                        if e_out:
                            s_out_awe += e_out[_E_W] * act_prod
                        if e_in:
                            s_in_awe += e_in[_E_W] * act_prod
                        # Context-exclusive AWE: only direct context tokens
                        if nb_id in _dci:
                            s_ctx_awe += w * av * nb_av
                        # Differential AWE: pre-existing (act>=0.3) vs spread-only
                        if nb_av >= 0.3:
                            s_pre_awe += w * av * nb_av
                        else:
                            s_spread_awe += w * av * nb_av
                        # Inverse-frequency-weighted AWE: rare tokens get higher weight
                        nb_freq = self._node_frequency[nb_id] if nb_id < len(self._node_frequency) else 1.0
                        inv_f = 1.0 / (nb_freq + 1.0)
                        s_inv_freq_awe += w * av * nb_av * inv_f
                        if w < mn_ew: mn_ew = w
                        if w > mx_ew: mx_ew = w
                        d = edge[_E_D]
                        s_ed += d; ed_ct += 1
                        if d < mn_ed: mn_ed = d
                        if d > mx_ed: mx_ed = d
                        s_er += edge[_E_R]; er_ct += 1
                        # Edge metadata (connection_strength, threshold, edge_activation)
                        if len(edge) > _E_EA:
                            cs = edge[_E_CS]; th = edge[_E_TH]; ea = edge[_E_EA]
                            s_ecs += cs; s_eth += th; s_eea += ea; em_ct += 1
                            if cs > mx_ecs: mx_ecs = cs
                            if th > mx_eth: mx_eth = th
                            if ea > mx_eea: mx_eea = ea

            # Within-band connected components of activated nodes
            visited = set()
            components: list[list[int]] = []
            for nid in band_act_set:
                if nid in visited or not band_adj[nid]:
                    visited.add(nid)
                    continue
                comp = []
                stack = [nid]
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    comp.append(cur)
                    for nb in band_adj[cur]:
                        if nb not in visited:
                            stack.append(nb)
                if len(comp) >= 2:
                    components.append(comp)

            if components:
                max_chain = max(len(c) for c in components)
                chain_ct = len(components)
                interior_ct = sum(1 for nid in band_act_set if len(band_adj[nid]) >= 2)
                interior_frac = interior_ct / n_act
            else:
                max_chain = 0; chain_ct = 0; interior_frac = 0.0

            # S1: Triangle closure strength
            # For each node, check all pairs of its activated neighbors — if they
            # share an edge, that forms a triangle. Score = min(ew_OA, ew_OB, ew_AB) * act_A * act_B
            s_triangle = 0.0
            for nid, nb_list in _node_active_nb_data.items():
                if len(nb_list) < 2:
                    continue
                # Check pairs (capped at 20 neighbors to bound cost)
                capped = nb_list[:20]
                for i in range(len(capped)):
                    nb_a, ew_a, act_a = capped[i]
                    for j in range(i + 1, len(capped)):
                        nb_b, ew_b, act_b = capped[j]
                        # Check if A-B edge exists
                        ab_edge = self._edges.get((nb_a, nb_b)) or self._edges.get((nb_b, nb_a))
                        if ab_edge:
                            s_triangle += min(ew_a, ew_b, ab_edge[_E_W]) * act_a * act_b

            # S2: Recency gradient alignment
            # Correlation between edge weights and activation values across all
            # activated neighbors. Positive = strongest edges go to most recent tokens.
            s_rga = 0.0
            all_ew_act_pairs = []
            for nb_list in _node_active_nb_data.values():
                for _, ew, nb_act in nb_list:
                    all_ew_act_pairs.append((ew, nb_act))
            if len(all_ew_act_pairs) >= 3:
                n_p = len(all_ew_act_pairs)
                sum_ew = sum(e for e, _ in all_ew_act_pairs)
                sum_act = sum(a for _, a in all_ew_act_pairs)
                sum_ew2 = sum(e * e for e, _ in all_ew_act_pairs)
                sum_act2 = sum(a * a for _, a in all_ew_act_pairs)
                sum_ea = sum(e * a for e, a in all_ew_act_pairs)
                num = n_p * sum_ea - sum_ew * sum_act
                den_ew = n_p * sum_ew2 - sum_ew * sum_ew
                den_act = n_p * sum_act2 - sum_act * sum_act
                den = (max(den_ew, 0.0) * max(den_act, 0.0)) ** 0.5
                s_rga = max(min(num / den, 1.0), -1.0) if den > 1e-6 else 0.0

            # Fix sentinels
            def _fix(mn, mx): return (0.0, 0.0) if mn == _inf else (mn, mx)
            mn_act, mx_act = _fix(mn_act, mx_act)
            mn_freq, mx_freq = _fix(mn_freq, mx_freq)
            mn_rec, mx_rec = _fix(mn_rec, mx_rec)
            mn_stab, mx_stab = _fix(mn_stab, mx_stab)
            mn_fam, mx_fam = _fix(mn_fam, mx_fam)
            mn_seq, mx_seq = _fix(mn_seq, mx_seq)
            mn_ew, mx_ew = _fix(mn_ew, mx_ew)
            mn_ed, mx_ed = _fix(mn_ed, mx_ed)
            if mx_ecs == -_inf: mx_ecs = 0.0
            if mx_eth == -_inf: mx_eth = 0.0
            if mx_eea == -_inf: mx_eea = 0.0

            # ── New discriminative signals (S78) ──
            # These are option-aware: they measure the option token's relationship
            # to activated nodes in this band. When opt_id=-1 (baseline), all are 0.
            opt_nb_act_ct = 0       # stat 44: option's direct neighbors activated in band
            seq_chain_len = 0       # stat 45: longest consecutive seq chain
            harmonic_ovlp = 0.0     # stat 46: harmonic neighbor overlap
            act_excl_frac = 0.0     # stat 47: fraction of option nbs unique to option
            gap_bridge = 0.0        # stat 48: bridges left and right of gap
            triang_density = 0.0    # stat 49: mean shared-neighbor count
            # stat 50: inv_freq_awe accumulated in the neighbor loop above

            if opt_id >= 0 and n_act > 0:
                opt_nbs = self._neighbors.get(opt_id, set())

                # 44: option_nb_act_count — how many of option's neighbors are activated in band
                for nid, _ in activated_in_band:
                    if nid in opt_nbs:
                        opt_nb_act_ct += 1

                # 45: edge_cooc_depth — sum of connection_strength of edges between
                # option token and activated band nodes (replaces seq_chain_match).
                # High connection_strength = many co-occurrences = strong evidence.
                if opt_nbs:
                    for nid, _ in activated_in_band[:50]:  # cap
                        if nid in opt_nbs:
                            e = self._edges.get((opt_id, nid)) or self._edges.get((nid, opt_id))
                            if e and len(e) > _E_CS:
                                seq_chain_len += e[_E_CS]

                # 46: harmonic_nb_overlap — for each activated node, compute
                # |opt_nbs ∩ node_nbs| / |opt_nbs ∪ node_nbs|, then harmonic mean
                if opt_nbs:
                    shared_counts = []
                    ovlp_scores = []
                    for nid, _ in activated_in_band[:50]:  # cap
                        nid_nbs = self._neighbors.get(nid, set())
                        isect = len(opt_nbs & nid_nbs)
                        shared_counts.append(isect)
                        union = len(opt_nbs) + len(nid_nbs) - isect
                        if union > 0:
                            ovlp_scores.append(isect / union)
                    if ovlp_scores:
                        # Harmonic mean: n / sum(1/x_i), skip zeros
                        pos_scores = [s for s in ovlp_scores if s > 0]
                        if pos_scores:
                            harmonic_ovlp = len(pos_scores) / sum(1.0 / s for s in pos_scores)

                # 47: act_exclusion_frac — fraction of option's activated nbs
                # that are NOT in the baseline activation (i.e., unique to option simulation)
                opt_act_nbs = opt_nbs & act_set
                if opt_act_nbs:
                    baseline_act = self._ctx_activation
                    unique_ct = sum(1 for nid in opt_act_nbs if nid not in baseline_act)
                    act_excl_frac = unique_ct / len(opt_act_nbs)

                # 48: context_gap_bridge — does the option connect to tokens on
                # both sides of the gap? Uses direct_ctx_ids (the original context tokens)
                if _dci and opt_nbs:
                    # Approximate left/right: partition direct ctx by node ID relative to opt
                    left_hit = any(nid in opt_nbs for nid in _dci if nid < opt_id)
                    right_hit = any(nid in opt_nbs for nid in _dci if nid > opt_id)
                    if left_hit and right_hit:
                        gap_bridge = 1.0
                    elif left_hit or right_hit:
                        gap_bridge = 0.5

                # 49: triangulation_density — mean shared-neighbor count
                if opt_nbs and shared_counts:
                    triang_density = sum(shared_counts) / len(shared_counts)

            _l = _math.log1p
            _L10K = _l(10000); _L500 = _l(500); _L1K = _l(1000)

            result.extend([
                # Activation shape
                activated_frac,                            # 0
                mean_act_idx,                              # 1
                s_act / n_act,                             # 2
                mn_act,                                    # 3
                mx_act,                                    # 4
                min(s_act / 10.0, 1.0),                    # 5
                # Frequency {mean, min, max, sum} (log-norm)
                _l(s_freq / n_act) / _L10K,                # 6
                _l(mn_freq) / _L10K,                       # 7
                _l(mx_freq) / _L10K,                       # 8
                _l(s_freq + 1) / _l(10000 * n_act + 1),   # 9
                # Recency {mean, min, max, sum}
                s_rec / n_act,                             # 10
                mn_rec,                                    # 11
                mx_rec,                                    # 12
                min(s_rec / 10.0, 1.0),                    # 13
                # Stability {mean, min, max}
                s_stab / n_act,                            # 14
                mn_stab,                                   # 15
                mx_stab,                                   # 16
                # Familiarity {mean, min, max} (log-norm)
                _l(s_fam / n_act) / _L1K,                  # 17
                _l(mn_fam) / _L1K,                         # 18
                _l(mx_fam) / _L1K,                         # 19
                # Seq count {mean, min, max} (log-norm)
                _l(s_seq / n_act) / _L500,                 # 20
                _l(mn_seq) / _L500,                        # 21
                _l(mx_seq) / _L500,                        # 22
                # Edge weight {mean, min, max, sum}
                min((s_ew / ew_ct) if ew_ct else 0.0, 10.0) / 10.0,  # 23
                min(mn_ew / 10.0, 1.0),                                # 24
                min(mx_ew / 10.0, 1.0),                                # 25
                min(s_ew / 100.0, 1.0),                                # 26
                # Edge distance {mean, min, max}
                min((s_ed / ed_ct) if ed_ct else 0.0, 10.0) / 10.0,   # 27
                min(mn_ed / 10.0, 1.0),                                # 28
                min(mx_ed / 10.0, 1.0),                                # 29
                # Edge recency mean
                min((s_er / er_ct) if er_ct else 0.0, 1.0),           # 30
                # Counts
                _l(s_act_nb) / _l(500 * n_act + 1),       # 31
                # Within-band chains
                _l(max_chain) / _l(bl + 1),                # 32
                _l(chain_ct) / _l(bl + 1),                 # 33
                interior_frac,                              # 34
                # Activation-weighted
                _l(s_awe) / _l(100 * n_act + 1),           # 35: edge sum (log-norm)
                _l(s_awp + 1) / _l(100 * n_act + 1),       # 36: proximity
                _l((s_awf / s_awf_w) if s_awf_w > 0 else 0.0) / _L10K,  # 37: freq mean
                # Context-exclusive
                _l(s_ctx_awe) / _l(100 * n_act + 1),              # 38: ctx_only_awe_sum
                _l(s_pre_awe + 1) / _l(100 * n_act + 1) - _l(s_spread_awe + 1) / _l(100 * n_act + 1),  # 39: differential_awe
                # Structural
                _l(s_triangle + 1) / _l(100 * n_act + 1),     # 40: triangle_closure
                max(min(s_rga, 1.0), -1.0),                    # 41: recency_gradient_align (correlation, clamped [-1,1])
                # Directional edge AWE
                _l(s_out_awe + 1) / _l(100 * n_act + 1),      # 42: outgoing_awe (nid→nb, this node predicts)
                _l(s_in_awe + 1) / _l(100 * n_act + 1),       # 43: incoming_awe (nb→nid, neighbors predict this)
                # New discriminative signals (S78)
                _l(opt_nb_act_ct) / _l(n_act + 1),             # 44: option_nb_act_count
                _l(seq_chain_len) / _l(50 + 1),                # 45: seq_chain_match
                harmonic_ovlp,                                   # 46: harmonic_nb_overlap (already 0-1)
                act_excl_frac,                                   # 47: act_exclusion_frac (already 0-1)
                gap_bridge,                                      # 48: context_gap_bridge (0, 0.5, or 1.0)
                _l(triang_density) / _l(100 + 1),              # 49: triangulation_density
                _l(s_inv_freq_awe + 1) / _l(100 * n_act + 1), # 50: inv_freq_awe
                # Edge metadata aggregates (S82)
                min((s_ecs / em_ct) if em_ct else 0.0, 1.0),    # 51: edge_cs_mean (norm to 1.0)
                min(mx_ecs / 100.0, 1.0),                        # 52: edge_cs_max (log would skew; cap at 100)
                _l(s_ecs + 1) / _l(100 * em_ct + 1),            # 53: edge_cs_sum (log-norm)
                min((s_eth / em_ct) if em_ct else 0.0, 1.0),    # 54: edge_th_mean (threshold is 0-1 range)
                min(mx_eth, 1.0),                                 # 55: edge_th_max
                min((s_eea / em_ct) if em_ct else 0.0, 1.0),    # 56: edge_ea_mean (activation 0-1)
                min(mx_eea, 1.0),                                 # 57: edge_ea_max
                _l(s_eea + 1) / _l(100 * em_ct + 1),            # 58: edge_ea_sum (log-norm)
            ])

        return result

    def _build_band_partitions(self) -> list[range]:
        """Build P contiguous band partitions over all WM nodes.

        Returns P bands. Band b = node_ids [b*sz .. (b+1)*sz).
        """
        P = self._FINGERPRINT_P
        total_nodes = self.next_id
        band_size = max(total_nodes // P, 1)

        bands = []
        for b in range(P):
            start = b * band_size
            end = total_nodes if b == P - 1 else (b + 1) * band_size
            bands.append(range(start, end))

        return bands

    def _compute_activation_fingerprint(self,
                                         activation: dict[int, float] | None = None,
                                         direct_ctx_ids: set[int] | None = None,
                                         opt_id: int = -1,
                                         ) -> list[float]:
        """Compute a fixed-band fingerprint of the current activation state.

        ALL WM nodes partitioned into P equal bands by node_id. Stats
        aggregate over the activated subset within each band.

        Returns flat list of P*K floats.  Cached for the default (non-simulated)
        activation state — invalidated when activation changes.
        """
        P = self._FINGERPRINT_P
        K = self._FINGERPRINT_K
        total_nodes = self.next_id
        if total_nodes == 0:
            return [0.0] * (P * K)

        # Controls can change activation and edges in place between decisions.
        act = activation if activation is not None else self._ctx_activation
        act_set = set(act.keys()) if act else set()

        # Build direct_ctx_ids from current context if not provided
        if direct_ctx_ids is None:
            # Identify direct context tokens: those with act >= 1.0
            direct_ctx_ids = {nid for nid, a in act.items() if a >= 1.0}

        # Activation threshold: nodes below this skip neighbor traversal.
        act_threshold = 0.15

        bands = self._build_band_partitions()
        result = self._compute_band_stats(bands, act, act_set,
                                          act_threshold=act_threshold,
                                          direct_ctx_ids=direct_ctx_ids,
                                          opt_id=opt_id)

        return result

    def _simulate_option_fingerprint(self, opt_id: int,
                                      baseline_fp: list[float],
                                      ) -> list[float]:
        """Simulate activating an option and return the fingerprint diff.

        Temporarily adds the option to the activation state with 1-hop
        spread at 0.3, computes the new fingerprint, then returns
        (new - baseline) for each element.

        Does NOT modify self._ctx_activation — builds a local copy.
        """
        P = self._FINGERPRINT_P
        K = self._FINGERPRINT_K
        n_signals = P * K  # contiguous bands

        if opt_id < 0:
            return [0.0] * n_signals

        # Build simulated activation: copy current + activate option + 1-hop spread
        sim_act = dict(self._ctx_activation)
        sim_act[opt_id] = 1.0  # activate option at full strength

        # 1-hop spread at 0.3 — cap to top-K neighbors by edge weight
        # to prevent explosion on high-degree nodes (e.g., "the" has 1000+ nbs)
        _MAX_SPREAD = 50
        nbs = self._neighbors.get(opt_id, set())
        if len(nbs) > _MAX_SPREAD:
            # Pick top-K by edge weight
            scored = []
            for nb_id in nbs:
                edge = self._edges.get((opt_id, nb_id)) or self._edges.get((nb_id, opt_id))
                if edge:
                    scored.append((edge[_E_W], nb_id, edge))
            scored.sort(reverse=True)
            for _, nb_id, edge in scored[:_MAX_SPREAD]:
                if nb_id not in sim_act:
                    spread_val = min(edge[_E_W] * 0.3, 0.3)
                    sim_act[nb_id] = max(sim_act.get(nb_id, 0.0), spread_val)
        else:
            for nb_id in nbs:
                if nb_id not in sim_act:
                    edge = self._edges.get((opt_id, nb_id)) or self._edges.get((nb_id, opt_id))
                    if edge:
                        spread_val = min(edge[_E_W] * 0.3, 0.3)
                        sim_act[nb_id] = max(sim_act.get(nb_id, 0.0), spread_val)

        # Direct context IDs: original context tokens (act >= 1.0 before simulation)
        # Don't include the option itself or its spread neighbors
        direct_ctx = {nid for nid, a in self._ctx_activation.items() if a >= 1.0}

        # Compute fingerprint on simulated state (with opt_id for new signals)
        sim_fp = self._compute_activation_fingerprint(activation=sim_act,
                                                       direct_ctx_ids=direct_ctx,
                                                       opt_id=opt_id)

        # Return diff
        return [sim_fp[i] - baseline_fp[i] for i in range(n_signals)]

    def get_compact_state_activated(self, option_tokens: list[list[str]] | None = None,
                                     ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Activation-based compact state — band fingerprint encoding.

        Context is the P*K baseline fingerprint. Each option carries P*K
        differences followed by its fixed control ID and activation rank.
        """
        if self.input_mode in ("direct_v1", "encoded_v1"):
            from .direct_pack import pack
            context, options, self.last_pack_stats = pack(self, option_tokens)
            self._last_novelty_targets = None
            return context, options
        if option_tokens is None:
            _baseline_fp = self._compute_activation_fingerprint()
            context = torch.tensor(_baseline_fp, dtype=torch.float32)
            return context, None

        flat_options = [t[0] for t in option_tokens if t]
        num_options = len(flat_options)

        PCT_CHANNELS = self._FINGERPRINT_P * self._FINGERPRINT_K + 2  # band diffs + ctrl_id + activation_rank

        # Compute baseline fingerprint once, then per-option diffs
        _baseline_fp = self._compute_activation_fingerprint()
        per_option_channels = []
        for oi in range(num_options):
            opt_tok = flat_options[oi]
            oid = self.vocab.get(opt_tok, -1)
            diff = self._simulate_option_fingerprint(oid, _baseline_fp)
            # Append ctrl_id and activation_rank placeholders
            ctrl_id = self._control_token_ids.get(opt_tok, 0.0)
            per_option_channels.append(diff + [ctrl_id, 0.0])

        option_tensor = torch.tensor(per_option_channels, dtype=torch.float32)

        # Fill activation_rank (last channel)
        rank_ch = PCT_CHANNELS - 1
        if num_options > 1:
            act_vals = torch.tensor([
                self._ctx_activation.get(self.vocab.get(flat_options[oi], -1), 0.0)
                for oi in range(num_options)
            ])
            sorted_idx = act_vals.argsort(descending=True)
            for rank, oi in enumerate(sorted_idx):
                option_tensor[oi, rank_ch] = 1.0 - rank / (num_options - 1)
        elif num_options == 1:
            option_tensor[0, rank_ch] = 1.0

        # Novelty targets (use band 7 mean_activation diff as proxy)
        _top_band_act = option_tensor[:, 7 * self._FINGERPRINT_K]  # band 7, stat 0
        self._last_novelty_targets = (1.0 - _top_band_act.clamp(0.0, 1.0)).detach()

        context = torch.tensor(_baseline_fp, dtype=torch.float32)
        return context, option_tensor
    def activated_num_signals(self) -> int:
        """Number of per-option channels: P*K band diffs + ctrl_id + activation_rank."""
        return self._FINGERPRINT_P * self._FINGERPRINT_K + 2  # 410

    def compact_context_size(self) -> int:
        """Width delivered to heads after optional graph encoding."""
        if self.input_mode == "encoded_v1":
            return 128
        return self._FINGERPRINT_P * self._FINGERPRINT_K  # 408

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
        token_ids = tuple(self.vocab[t] for t in tokens if t in self.vocab)
        # Skip re-activation if same tokens (e.g. control token → optionState cycle)
        if token_ids != self._activation_cache_key:
            self._activation_cache_key = token_ids
            self.activate(list(token_ids))

    def reset_memory(self) -> None:
        """
        Soft reset between episodes.
        Clears activation state but preserves the graph.
        """
        self._activated_ids = []
        self._activation_scores = {}
        self._activation_cache_key = None
        self._channel_overrides.clear()
        self.clear_context_activation()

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
            "total_nodes": len(self.vocab),
            "total_edges": num_edges,
            "split_edges": sum(len(v) for v in self._split_edges.values()),
            "split_pairs": len(self._split_edges),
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
            "pack_nodes": dict(self.pack_nodes), "pack_links": dict(self.pack_links),
            "node_limit": self.node_limit, "edge_limit": self.edge_limit,
            "internal_observations": self.internal_observations,
            "growth_snapshots": list(self._growth_snapshots),
            "vocab": dict(self.vocab),
            "reverse_vocab": dict(self.reverse_vocab),
            "next_id": self.next_id,
            "node_embedding": [e.clone() for e in self._node_embedding],
            "node_frequency": list(self._node_frequency),
            "node_recency": list(self._node_recency),
            "node_stability": list(self._node_stability),
            "edge_weight_ema": list(self._edge_weight_ema),
            "edges": {f"{k[0]},{k[1]}": v for k, v in self._edges.items()},
            "split_edges": {f"{k[0]},{k[1]}": v for k, v in self._split_edges.items()},
            "token_sequences": token_seqs,
            "token_pos_sequences": token_pos_seqs,
            "sequence_counter": self._sequence_counter,
            "timestamp": self._timestamp,
            "total_tokens_observed": self._total_tokens_observed,
            "compound_tokens": list(self._compound_tokens),
            "input_mode": self.input_mode,
            "round_tests": self.round_tests,
            "sparse_reward": self.sparse_reward,
            "byte_shutter": dict(self.byte_shutter.counts) if self.byte_shutter else None,
        }

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        """Deserialize graph state."""
        self.internal_observations = state.get("internal_observations", {})
        self.node_limit = state.get("node_limit", 0)
        self.edge_limit = state.get("edge_limit", 0)
        self.pack_nodes = dict(state.get("pack_nodes", {}))
        self.pack_links = dict(state.get("pack_links", {}))
        self.split_count = sum(map(len, state.get("split_edges", {}).values()))
        self.sparse_reward = state.get("sparse_reward", False)
        self.round_tests = state.get("round_tests", False)
        self.input_mode = state.get("input_mode", "bands")
        if self.input_mode not in ("bands", "direct_v1", "encoded_v1"):
            raise ValueError(f"Unsupported graph representation {self.input_mode}")
        self._growth_snapshots = list(state.get("growth_snapshots", []))[-self._GROWTH_WINDOW:]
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
            key = (int(parts[0]), int(parts[1]))
            # Backward compat: old checkpoints store edge as dict, new as list
            if isinstance(v, dict):
                self._edges[key] = [v["weight"], v["avg_distance"], v["count"],
                                    v.get("recency", 0.0), 1.0, 0.0, 0.0]
            elif isinstance(v, list) and len(v) == 4:
                # Migrate 4-field edges to 7-field: add conn_strength, threshold, edge_activation
                self._edges[key] = v + [float(v[_E_C]), 0.0, 0.0]
            else:
                self._edges[key] = v
                # Ensure 7-field format
                while len(self._edges[key]) < 7:
                    self._edges[key].append(0.0)
        # Sequence indices
        self._token_sequences = defaultdict(set)
        for k, v in state.get("token_sequences", {}).items():
            self._token_sequences[int(k)] = set(v)
        self._by_position = None
        self._token_pos_sequences = defaultdict(set)
        for k, v in state.get("token_pos_sequences", {}).items():
            parts = k.split(",")
            self._token_pos_sequences[(int(parts[0]), int(parts[1]))] = set(v)
        self._sequence_counter = state.get("sequence_counter", 0)
        self._timestamp = state.get("timestamp", 0)
        self._total_tokens_observed = state.get("total_tokens_observed", 0)
        self._activated_ids = []
        self._activation_scores = {}
        self._sequences_since_decay = 0
        # Rebuild neighbor index from edges
        self._neighbors = defaultdict(set)
        for src, dst in self._edges:
            self._neighbors[src].add(dst)
            self._neighbors[dst].add(src)
        # Load split edges (backward compat: old checkpoints have none)
        self._split_edges = {}
        for k, v in state.get("split_edges", {}).items():
            parts = k.split(",")
            key = (int(parts[0]), int(parts[1]))
            # v is a list of edge lists
            self._split_edges[key] = v
        # Rebuild incremental embedding sums from edges + embeddings
        self._rebuild_incremental_sums()
        # Rebuild max seq position from positional index
        self._max_seq_pos = max((pos for (_, pos) in self._token_pos_sequences), default=0)
        # Restore compound tokens
        self._compound_tokens = set(state.get("compound_tokens", []))
        self.byte_shutter = None
        if state.get("byte_shutter") is not None:
            self.enable_shutter(state["byte_shutter"])
