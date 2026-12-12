# WM Channel Signals — Analysis & Candidates

## Current activation bands · Session 88

The [action network](ARCHITECTURE_SPEC.md#action-network) receives eight bands of 59 values grouped by node ID. The current context is a 472-element vector. Each candidate row contains 472 differences from a simulated activation plus a control ID and an activation rank. Content candidates use the same state interface. Node count can change without resizing the network.

| Zero-based offsets within each band | Signals |
|---|---|
| 0–5 | Fraction active, mean position and activation statistics |
| 6–22 | Frequency, recency, stability, familiarity and sequence counts |
| 23–34 | Edge weights, distance, recency, active neighbors and connected components |
| 35–43 | Activation-weighted relationships, closure, directional weights and context overlap |
| 44–50 | Candidate-specific neighbors, sequence match, overlap, exclusion, gap bridging, triangulation and inverse frequency |
| 51–58 | Connection strength, threshold and edge activation statistics |

The byte experiment changes which nodes activate and which links form. It adds no dedicated byte-count input to the heads. The novelty target uses a separate eight-value summary measured across the executed action. Dashboard growth metrics are diagnostics.

## Earlier channel research

The remaining sections describe the previous scoring interface and ablation proposals. Historical channel numbers do not index the current bands.

---

## Legacy signals (16 channels)

| # | Name | Source | What it measures | Limitations |
|---|------|--------|-----------------|-------------|
| 0 | blended | `query_token_relevance_rich` | Positional relevance — how well option matches context positions in WM | Symmetric — no before/after. High for any token co-occurring with context |
| 1 | outside | `query_token_relevance_rich` | Tokens connected to option but NOT in context | Indirect. Useful for pivots but noisy |
| 2 | match_ct | `query_token_relevance_rich` | Count of context tokens with WM edges to option | Binary connected-or-not. Small numbers always high |
| 3 | affinity | `compute_edge_affinity` | Sum of edge weights between option and filtered context | Symmetric. Dominated by high-frequency tokens |
| 4 | unpos | `query_token_relevance_unpositioned` | Unpositioned relevance (embedding similarity) | Soft/fuzzy. Good for semantic similarity, not ordered relationships |
| 5 | nb_overlap | `compute_neighbor_overlap` | Jaccard overlap of neighbor sets (option vs context) | Symmetric. "Same topic" not "which comes next" |
| 6 | edge_rec | `compute_edge_recency` | Recency of edges to context tokens | Fresh absorb makes everything recency=1.0 |
| 7 | multihop_rec | `compute_multihop_edge_recency` | 2-hop recency via intermediate nodes | Slow. Similar to edge_rec limitations |
| 8 | pivot_aff | `compute_pivot_affinity` | Shared intermediate nodes between option and context | Good for indirect relationships. Noisy at scale |
| 9 | opt_cov | `compute_option_coverage` | Overall option connectivity (degree/frequency) | Context-independent — "how known" not "is it right" |
| 10 | abs_aff | `compute_absolute_affinity` | Raw edge weight sum without context weighting | Similar to affinity, less targeted |
| 11 | familiarity | `compute_option_familiarity` | Is option in WM vocab (binary) | Coarse (0 or 1). Only useful when some options unknown |
| 12 | seq_cooc | `compute_sequence_cooccurrence` | Fraction of context tokens sharing sequences with option | Undirected — no positional info |
| 13 | seq_forward | `compute_sliding_window_signal` | Forward chain extension score (option continues context chain) | Requires exact positional match in WM sequences |
| 14 | seq_backward | `compute_sliding_window_signal` | Backward chain extension score (option precedes context chain) | Same positional match requirement |
| +1 | ctrl_id | Injected post-zeroing | Fixed unique value per control token (0.1-1.0) | Not a WM signal — used for control token identification |

### Key architectural notes
- Channels 0-2 use FULL context (no per-option exclusion) — positional matching doesn't self-boost
- Channels 3-12 use FILTERED context (option tokens excluded) — prevents self-boosting from shared edges
- Channels 13-14 use FULL context including candidates — position-aware sequential matching
- All channels normalized per-option before MLP scoring (min-max across options)
- Control tokens get ALL channels zeroed, then ctrl_id injected

### Signal categories
- **Connectivity** (3, 5, 8, 9, 10): How connected is the option to context in the graph?
- **Positional** (0, 1, 2): Where does the option sit relative to context positions?
- **Temporal** (6, 7): How recently was the connection observed?
- **Sequential** (12, 13, 14): Does the option participate in ordered sequences with context?
- **Identity** (4, 11): Embedding similarity and vocab membership

---

## Proposed Additions

| ID | Name | Source data | What it measures | Priority | Helps with |
|----|------|------------|-----------------|----------|------------|
| A | edge_distance | `_edges[key][_E_D]` | Average edge distance between option and context. Low=adjacent, high=distant | High | Distinguishing "directly adjacent" from "same neighborhood" |
| B | transition_prob | `_edges` weights | P(option \| last context token) = edge weight / total outgoing weight | High | Sequential prediction, bigram-like probability |
| C | relative_position | `_token_pos_sequences` | Average signed position difference between option and reference context token | High | Direct ordinal signal for before/after queries |
| D | directed_affinity | `_edges` asymmetry | Edge weight (context→option) only, not bidirectional | Medium | Ordered relationships where A→B ≠ B→A |
| E | positional_mode | `_token_pos_sequences` | Most common position of option across all WM sequences | Medium | Math (answers at position 4), ordinal tasks |
| F | sequence_exclusivity | `_token_sequences` | Fraction of option's sequences containing ALL context tokens | Medium | Specificity — option only with this exact context pattern |
| G | chain_depth | `compute_sliding_window_signal` | Depth of option within matched chain (not just extension) | Low | Already partially in seq_forward, could be distinct signal |

### Notes on candidates
- **A (edge_distance)**: Already stored per edge, just not surfaced. Cheap to compute. Could distinguish "adjacent answer" from "distant association."
- **B (transition_prob)**: Normalized edge weight. Strong for "what comes after X?" — essentially a bigram model over WM. Needs total outgoing weight cached per node for efficiency.
- **C (relative_position)**: Most powerful for Memory but requires knowing which token is the "reference." Could average over all context tokens, or focus on the last non-query token.
- **D-G**: Lower priority. Implement after A-C are validated.

---

## Ablation Results

Track experiments that remove/disable individual channels to measure impact.

| Date | Channels removed | Domains tested | Accuracy change | Notes |
|------|-----------------|----------------|-----------------|-------|
| — | — | — | — | No ablations run yet |

### Ablation plan
- Remove one channel at a time, run 10-epoch training block, compare accuracy
- Focus on domains where the channel should matter most (e.g., seq_forward on TokenMath)
- Also test removing groups: all connectivity channels, all temporal channels, etc.
- Channels with zero impact on any domain are candidates for removal (efficiency gain)
- Channels with unexpected cross-domain impact reveal learned combinations

---

## Signal Interaction Hypotheses

The MLP may discover channel combinations that we haven't considered. Track observations here.

| Hypothesis | Evidence | Status |
|-----------|----------|--------|
| seq_forward + affinity together identify "correct sequential answer" better than either alone | TokenMath recovery after slide_win fix (affinity was already good, slide_win added discrimination) | Plausible — needs ablation |
| familiarity acts as a gate — MLP ignores other channels for unfamiliar tokens | Memory D1: unknown tokens get all-zero channels, MLP score = 0.4742 (baseline) | Observed |
| opt_cov + abs_aff together create a "confidence" signal for how reliable other channels are | High-coverage tokens have more stable channel values | Untested |
| seq_cooc is redundant with affinity for well-connected WMs | Both measure "option appears with context" — seq_cooc via sequences, affinity via edges | Needs ablation |

---

## WM Data Stores Available

For reference — what the WM stores that could be surfaced as channels.

| Store | Key | Contents | Currently used by |
|-------|-----|----------|-------------------|
| `_edges` | `(node_a, node_b)` | `[weight, avg_distance, count, recency]` | affinity, edge_rec, abs_aff, multihop_rec, nb_overlap |
| `_neighbors` | `node_id` | set of connected node IDs | nb_overlap, pivot_aff |
| `_token_sequences` | `node_id` | set of sequence IDs containing token | seq_cooc |
| `_token_pos_sequences` | `(node_id, position)` | set of sequence IDs with token at position | seq_forward, seq_backward, blended, outside, match_ct |
| `_node_embedding` | `node_id` | 32d learned vector | unpos |
| `_node_frequency` | `node_id` | total observation count | opt_cov, familiarity |
| `_node_recency` | `node_id` | last-seen recency (decays) | edge_rec |
| `_nb_embedding_sum` | `node_id` | neighbor-weighted embedding sum | unpos |
| `_sequence_counter` | — | total sequences observed | normalization |

### Untapped data
- **Edge `avg_distance`**: Stored but never surfaced as a channel. Direct adjacency signal.
- **Edge `count`**: Number of times two tokens co-occurred. Not directly surfaced (weight encodes it indirectly).
- **Directed edge asymmetry**: `_edges[(A,B)]` vs `_edges[(B,A)]` may differ in weight/distance. Never compared.
- **Sequence length**: Not stored. Could indicate if token appears in short (focused) vs long (noisy) sequences.
- **Position statistics**: `_token_pos_sequences` knows all positions a token has appeared at. Mode, variance, range never computed.
