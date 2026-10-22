# Labyrinth Architecture Spec

Full specification of the World Model (Summer), Action Network (Talk), and TextGen tool.
Updated after each Integration & Update session.

Last updated: 2026-10-21 (Session 45)

---

## World Model (Summer)

**Core:** Token co-occurrence graph. Unbounded, no backprop. Grows via `observe_sequence()`.

### Data Structures
- **Nodes:** Every unique token ever observed (`self.vocab`)
- **Edges:** Co-occurrence weights + positional distance (`self._edges`, `self._neighbors`)
- **Index:** Sequence inverted index for triangulation (`self._token_pos_sequences`)
- **IDF normalization:** `_idf_weight()` reduces stop-word dominance

### Output Interface — 13-Channel Compact State

| # | Channel | Method | Description |
|---|---------|--------|-------------|
| 1 | Blended relevance | `query_token_relevance_rich()` | 0.8x outside + 0.2x any |
| 2 | Outside-only relevance | `query_token_relevance_rich()` | Precision at result positions |
| 3 | Match confidence | `query_token_relevance_rich()` | Normalized raw match counts |
| 4 | Edge affinity | `compute_edge_affinity()` | Direct co-occurrence strength (normalized) |
| 5 | Unpositioned relevance | `query_token_relevance_unpositioned()` | Position-invariant matching |
| 6 | Neighbor overlap | `compute_neighbor_overlap()` | Structural graph similarity |
| 7 | Edge recency | `compute_edge_recency()` | Episodic memory signal |
| 8 | Multihop recency | `compute_multihop_edge_recency()` | 2-hop chain recency |
| 9 | Pivot affinity | `compute_pivot_affinity()` | Multi-hop reachability via pivots |
| 10 | Option coverage | `compute_option_coverage()` | Fraction of WM sequences per option |
| 11 | Absolute affinity | `compute_absolute_affinity()` | Log-scaled raw edge weight |
| 12 | Option familiarity | `compute_option_familiarity()` | Neighbor density per option |
| 13 | Sequence co-occurrence | `compute_sequence_cooccurrence()` | Conjunction query on sequence index |

### Context Vector
69d total: 32d plain mean + 32d weighted mean + 4d graph meta + 1d context coverage

### Output Formats
- **Flat:** `get_compact_state_tensor()` -> single tensor (129d for 5 options)
- **Structured:** `get_compact_state_structured()` -> `(context[69], options[N, 13])` for variable N

### Additional Capabilities
- `find_pivot_candidates()` — domain-general multi-hop pivot discovery
- `score_sequence_coherence()` — bigram/order/coverage scoring for sequence evaluation
- `observe_sequence()` — grow graph from token sequences (universal absorption interface)
- `observe_tokens()` — read-only observation (activates nodes without growing graph)
- `state_dict()` / `load_state_dict()` — checkpoint save/load
- `get_diagnostics()` — node/edge counts, graph stats

---

## Action Network (Talk)

**Core:** Transformer Actor-Critic. 2-layer, 4-head, 64d hidden. PPO-trained.

### Input
Sequence of `[context_token, option_0, ..., option_N]`:
- Context projected from 69d -> 64d via `context_proj`
- Options projected from 12d -> 64d via `option_proj`
- Learned type embeddings (context vs option) via `type_embedding`
- Sinusoidal positional encoding for options (variable-width, not learned)

### Heads

| Head | Output | Purpose | Training |
|------|--------|---------|----------|
| Policy | 1 logit per option | Action selection | PPO (clipped ratio) |
| Value | scalar from context token | Expected return (critic) | PPO (smooth L1) |
| Confidence | sigmoid scalar from context token | P(correct) estimate | BCE vs ground truth |
| Extra action | logits from context token | Focus/defer actions | PPO |

### Forward Signatures
- `forward(state)` -> `(logits, value)` — backward compatible, confidence cached in `self.last_confidence`
- `forward_with_confidence(state)` -> `(logits, value, confidence)` — explicit 3-tuple
- `select_action(state, epsilon)` -> `int` — epsilon-greedy action selection

### Input Formats (all supported)
- **Flat tensor:** Single 129d tensor, parsed via `component_splits`
- **Structured tuple:** `(context_tensor, option_tensor)` — preferred
- **Two-arg:** `forward(context, options)` — explicit

### Variable-Width Support
Same trained network handles 2, 3, 5, 10+ options. Option count inferred from input shape. Sinusoidal PE (not learned embeddings) enables generalization to unseen option counts.

---

## TextGen (Internal Tool)

**Core:** Autoregressive language model. AN calls it to generate text from prompt tokens.

### Backend: Transformer (default, as of Session 33)
- 2-layer Transformer with causal self-attention
- 128d model, 4 heads, 512d feedforward, 50-token context window
- Positional embeddings (learned), causal mask
- PPL 13 at 162K corpus, Llama grade 2.7/5 (base), 3.3/5 (large)
- Scales with corpus size — improves as WM absorbs more content

### Backend: LSTM (legacy)
- 2-layer LSTM, 128d embed, 256d hidden
- Incremental hidden state for generation
- PPL 28-47 depending on corpus size. Does not scale well beyond 100K tokens.

### Interface (`src/tools/text_gen.py`)
- `TextGenTool(backend="transformer")` — default
- `build_vocab(sequences)` — build token vocabulary from training data
- `train(sequences, epochs, lr)` — train on next-token prediction
- `generate(prompt_tokens, max_tokens, temperature, top_k)` — autoregressive generation
- `perplexity(sequences)` — held-out evaluation
- `state_dict()` / `load_state_dict()` — checkpoint save/load (includes backend type)

### Corpus
- Persistent at `data/text_corpus/corpus.json`
- 2.56M tokens (78K seqs) — Llama responses + Wikipedia + 18 Gutenberg books
- Grows via `add_llama_batch()`, `add_wiki_batch()`, and conversation training
- Target: 5M+ tokens for generalization

### Integration
- AN selects prompt tokens from WM-scored candidates
- TextGen generates continuation
- AN evaluates output (confidence head) and decides accept/edit/regenerate
- Generated text can be absorbed back into WM (self-directed learning)

---

## Control Token Architecture

AN interacts with environments through control tokens only. Content never competes with controls.

### Control Token Vocabulary

| Token | Phase | Purpose |
|-------|-------|---------|
| `optionState` | 1 | Present content options, AN selects answer |
| `retrieve` | 2 | Targeted WM retrieval — AN picks query token, WM returns neighbors |
| `generate` | 3 | Call TextGen with working buffer as prompt |
| `submit` | 3 | Commit output to environment for grading |
| `query_direct` | 3 | AN picks token → WM returns top-K neighbors + edge weights |
| `query_compare` | 3 | AN picks two tokens → WM returns 6-channel comparison vector |
| `query_sequence` | 3 | AN picks token → WM returns positional co-occurrence continuations |
| `review` | 4 | Assess output quality via confidence head |
| `absorb` | 4 | Take context into WM, confidence-weighted |
| `skip` | 4 | Pass on current content |

### Phase 2 AN-Directed Retrieval

Query tokens enable the AN to drive its own WM retrieval strategy:
- **`query_direct`**: Two-step. Returns top-5 neighbors with weights. Results appended to context as `neighbors: [...]`.
- **`query_compare`**: Three-step (pick A, pick B, compare). Returns 6-channel vector: shared_seq_frac, neighbor_overlap, edge_strength, positional_match, seq_cooccurrence, pivot_reachability. Results appended as `compare(A,B): [channel:value, ...]`.
- **`query_sequence`**: Two-step. Returns tokens that follow the query token in stored sequences. Results appended as `sequence: [...]`.

Key insight: pre-computed channels (13ch) are globally-scoped and break at scale. AN-directed queries are locally-scoped and scale-invariant.

### Progressive Control Scaffold (Training)

4-phase introduction during training:
1. `optionState` only (0-25%)
2. `+ retrieve` (25-50%)
3. `+ generate, submit, query_direct, query_compare, query_sequence` (50-75%)
4. All controls (75-100%)

4-tier domain expansion runs in parallel.

---

## Checkpoint Format

Saved via `src/training/checkpoint.py` to `checkpoints/leading_model.pt`.

Contents:
- `world_model`: WM `state_dict()` (full graph, vocab, sequences)
- `action_net`: AN `state_dict()` (all weights)
- `an_config`: `{num_actions, hidden_size, num_signals, context_size, input_size, component_splits}`
- `wm_config`: `{node_dim, max_window_nodes}`
- `optimizer`: optimizer state (optional)
- `metadata`: training config, domain list, metrics (optional)

---

## Training Configuration (Leading Model)

Script: `scripts/train_leading_model.py`

- **PPO hyperparameters:** lr=3e-4, gamma=0.99, lambda=0.95, clip=0.2, entropy_coef=0.05, epochs=4, batch=5
- **Confidence BCE:** weight=0.5, trained jointly with PPO loss
- **WM:** Minimal training WM (~242 nodes) for speed. Full leading WM (45K nodes, 2.8M edges) for benchmarks.
- **Progressive scaffold:** 4-phase controls, 4-tier domains. See Control Token Architecture above.
- **Domains:** 33 training domains across MC, games, generative, audio, cooperative.
- **Observation:** `scripts/observe_sandbox.py` loads checkpoint, runs sandbox with zero reward
