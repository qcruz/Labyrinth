# Labyrinth Architecture Spec

Full specification of the World Model (Summer), Action Network (Talk), and TextGen tool.
Updated after each Integration & Update session.

Last updated: 2026-11-07 (Session 60)

---

## World Model (Summer)

**Core:** Token co-occurrence graph. Unbounded, no backprop. Grows via `observe_sequence()`.

### Data Structures
- **Nodes:** Every unique token ever observed (`self.vocab`)
- **Edges:** Co-occurrence weights + positional distance (`self._edges`, `self._neighbors`)
- **Index:** Sequence inverted index for triangulation (`self._token_pos_sequences`)
- **IDF normalization:** `_idf_weight()` reduces stop-word dominance
- **Neighbor index:** `_neighbors` rebuilt from edges on load (fixed S39 — was never serialized)
- **Batch decay:** `_apply_decay()` runs every 100 sequences, not every sequence (S39, 4.8x speedup)
- **Probabilistic thinning:** Nodes with >100 neighbors use exponential decay for evaluation (S41, 7-12x speedup)

### Output Interface — 27-Channel Compact State (26 data + 1 control ID)

| # | Channel | Source | Description |
|---|---------|--------|-------------|
| 0 | Blended relevance | `query_token_relevance_rich()` | 0.8x outside + 0.2x any |
| 1 | Outside-only relevance | `query_token_relevance_rich()` | Precision at result positions |
| 2 | Match confidence | `query_token_relevance_rich()` | Normalized raw match counts |
| 3 | Edge affinity | `compute_edge_affinity()` | Direct co-occurrence strength (normalized) |
| 4 | Unpositioned relevance | `query_token_relevance_unpositioned()` | Position-invariant matching |
| 5 | Neighbor overlap | `compute_neighbor_overlap()` | Structural graph similarity |
| 6 | Edge recency | `compute_edge_recency()` | Episodic memory signal |
| 7 | Multihop recency | `compute_multihop_edge_recency()` | 2-hop chain recency |
| 8 | Pivot affinity | `compute_pivot_affinity()` | Multi-hop reachability via pivots |
| 9 | Option coverage | `compute_option_coverage()` | Fraction of WM sequences per option |
| 10 | Absolute affinity | `compute_absolute_affinity()` | Log-scaled raw edge weight |
| 11 | Option familiarity | `compute_option_familiarity()` | Neighbor density per option |
| 12 | Sequence co-occurrence | `compute_sequence_cooccurrence()` | Conjunction query on sequence index |
| 13 | Seq forward | `compute_sliding_window_signal()` | Position-aware sequential chain matching (S52) |
| 14 | Seq backward | `compute_sliding_window_signal()` | Reverse-direction chain matching |
| 15 | Edge distance [A] | `compute_edge_distance()` | Avg positional distance (normalized) |
| 16 | Edge count [B] | `compute_edge_count()` | Co-occurrence count (log-normalized) |
| 17 | Node frequency [C] | `compute_node_frequency()` | How often this token has been observed |
| 18 | Node recency [D] | `compute_node_recency()` | How recently this token was seen |
| 19 | Node stability [E] | `compute_node_stability()` | Edge weight stability over time |
| 20 | Weight/count [F] | `compute_weight_per_count()` | Edge strength per co-occurrence |
| 21 | Embedding cosine [G] | `compute_embedding_cosine()` | Cosine similarity of embeddings |
| 22 | Recency-weighted affinity [H] | `compute_recency_weighted_affinity()` | Affinity × recency product |
| 23 | Distance-filtered affinity [I] | `compute_distance_filtered_affinity()` | Affinity for close co-occurrences only |
| 24 | Neighbor count ratio [J] | `compute_neighbor_count_ratio()` | Shared/total neighbor ratio |
| 25 | Candidate slot | `set_candidate_channel()` | A/B testing slot for signal combinations |
| 26 | Control token ID | (injected post-zeroing) | Fixed unique value per control token (0.1-1.0) |

**Atomic feature channels (A-J, S58):** 10 decomposed WM signals for the scoring MLP. Each is a single atomic measurement from the graph. The MLP learns cross-signal interactions through its hidden layer (products, ratios, nonlinear combinations). Candidate slot (ch 25) reserved for automated A/B testing of computed signal combinations.

**Control token handling:** Channels 0-25 are zeroed for control tokens (so English word WM signal doesn't interfere). Channel 26 is injected AFTER zeroing with a fixed unique value per control token. This ensures control tokens are distinguishable by their ID channel alone.

**Novelty target computation:** Per-option novelty targets are cached in `wm._last_novelty_targets` BEFORE control token zeroing. Uses channels 5, 6, 7, 11, 12 (neighbor_overlap, edge_recency, multihop_recency, familiarity, seq_cooccurrence). `novelty = 1 - mean(channels)`. Control tokens get real WM familiarity values in their novelty targets.

**Confidence-modulated context weighting (S48):** Position-based weights `exp(-i * steepness / n)` where `steepness = 3.0 * (1 - confidence)`. Threaded through all WM channel computations via `context_weights` parameter.

### Sleepstate — Consolidation, Decomposition & Forgetting (S58-S60)

Three maintenance operations run between training sessions:

**Consolidation** (`sleepstate_consolidate()`): Creates transitive edges. For paths A→B→C where both edges are strong, creates a weak direct A→C edge. Pre-computes what multihop/pivot channels would discover at query time. Max 1000 new edges per pass.

**Decomposition** (`sleepstate_decompose()`, S59): Sub-token discovery. Randomly splits tokens (length >= 4) into sub-tokens, creates new nodes with discounted edge transfer (0.2x parent weight). 30% chance per eligible token, max 200 per pass. Goal: discover sub-patterns that bridge formal training tokens and natural language (e.g., "same_as" → "same" + "as"). Forgetting naturally prunes useless sub-tokens. Embeddings seeded as 50/50 blend of parent + random init.

**Forgetting** (`sleepstate_forget()`): Adaptive probabilistic edge removal. Edges qualify when weight, recency, AND count are all below thresholds. Each qualifying edge has a probability of removal. Orphaned nodes (zero remaining edges) are tombstoned.

**Adaptive pressure:** Forgetting scales with two parameters:
- `forget_pressure` (0.0–1.0): Base aggressiveness. Training: 0.7–1.0, production: 0.1–0.3.
- `forget_target_edges`: Desired WM size. Pressure auto-scales when WM exceeds target.
- Scaling: `scale = pressure * (1 + sqrt(size_overshoot))` — sub-linear growth prevents cliff-edge removal.
- Effect on thresholds: weight/recency thresholds loosen, count threshold rises, removal probability increases.

**Persistent WM:** WM state saved in training checkpoint (`wm_state` key). Sleepstate effects accumulate across sessions. Decay accumulates naturally. Every 15 epochs, 200 random corpus sequences are fed to replenish trimmed edges.

| Setting | Pressure | Target Edges | Behavior |
|---------|----------|-------------|----------|
| Training | 0.8 | 15,000 | Aggressive — keeps WM small/fast |
| Evaluation | 0.3 | 100,000 | Conservative — preserves knowledge |
| Production | 0.1 | 500,000 | Minimal — only removes near-dead edges |
| Off | 0.0 | — | No forgetting |

### Context Vector
70d total: 32d plain mean + 32d weighted mean + 4d graph meta + 1d context coverage + 1d env_flag (answers_ready)

### Output Formats
- **Flat:** `get_compact_state_tensor()` -> single tensor (backward compat, stale — uses 12ch)
- **Structured:** `get_compact_state_structured()` -> `(context[70], options[N, 27])` for variable N

### Additional Capabilities
- `find_pivot_candidates()` — domain-general multi-hop pivot discovery
- `score_sequence_coherence()` — bigram/order/coverage scoring for sequence evaluation
- `observe_sequence()` — grow graph from token sequences (universal absorption interface)
- `observe_tokens()` — read-only observation (activates nodes without growing graph)
- `state_dict()` / `load_state_dict()` — checkpoint save/load (rebuilds `_neighbors` on load)
- `get_diagnostics()` — node/edge counts, graph stats

---

## Action Network (Talk)

**Core:** Transformer Actor-Critic. 2-layer, 4-head, 64d hidden. PPO-trained.

### Input
Sequence of `[context_token, option_0, ..., option_N]`:
- Context projected from 69d -> 64d via `context_proj`
- Options projected from 15d -> 64d via `option_proj`
- Learned type embeddings (context vs option) via `type_embedding`
- Sinusoidal positional encoding for options (variable-width, not learned)

### Heads

| Head | Output | Purpose | Training |
|------|--------|---------|----------|
| Policy | 1 logit per option | Action selection | PPO (clipped ratio) |
| Value | scalar from context token | Expected return (critic) | PPO (smooth L1) |
| Confidence | per-option sigmoid from option tokens | P(correct) estimate | BCE vs ground truth |
| Novelty | per-option sigmoid from option tokens | Context-option familiarity | MSE vs WM-derived targets |

**Head independence principle (S49):** Each head trains against its own distinct target signal. Heads must never reproduce the AN's final action decisions. Confidence trains on correctness, novelty trains on WM familiarity, policy trains on reward.

### Forward Signatures
- `forward(state)` -> `(logits, value)` — backward compatible. Confidence cached in `self.last_confidence`, novelty cached in `self.last_novelty`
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

| Token | ID (ch13) | Purpose |
|-------|-----------|---------|
| `optionState` | 0.3 | Present content options, AN selects answer |
| `submit` | 0.4 | Commit output to environment for grading |
| `retrieve` | 0.1 | Targeted WM retrieval — AN picks query token, WM returns neighbors |
| `generate` | 0.5 | Call TextGen with working buffer as prompt |
| `review` | 0.6 | Remove noise tokens from context (neighbor-based filtering) |
| `absorb` | 0.7 | Take context into WM, confidence-weighted |
| `skip` | 0.8 | Pass on current content |
| `decompose` | 0.15 | Split context into chunks, resolve via pivot search |
| `rephrase` | 0.25 | Pair sampling + pivot search, adds ≤5 tokens |
| `query_direct` | 0.35 | AN picks token → WM returns top-K neighbors + edge weights |
| `query_compare` | 0.45 | AN picks two tokens → WM returns equivalence comparison |
| `query_sequence` | 0.55 | AN picks token → WM returns positional co-occurrence continuations |

### Reward Structure

| Control | Base Reward | Notes |
|---------|------------|-------|
| `optionState` | 0.0 | Free — productive workflow |
| `submit` | ATTEMPT_REWARD (1.0) + accuracy reward | Core reward source |
| `skip` | 0.0 | Free |
| `retrieve` | 0.0 - 0.1 cost | Enrichment cost prevents looping |
| `generate` | 0.0 - 0.1 cost | Enrichment cost |
| `review` | 0.0 - 0.1 cost | Enrichment cost |
| `decompose` | 0.0 - 0.1 cost | Enrichment cost |
| `rephrase` | -0.1 base - 0.1 cost | Enrichment cost |
| `query_*` | 0.0 - 0.1 cost | Enrichment cost |
| `absorb` | 0.0 - 0.1 cost | Enrichment cost |
| Timeout (no submit) | -1.0 | Episode ends at max_steps without submit |

**Enrichment cost (S50):** All non-workflow controls (everything except optionState, submit, skip) cost -0.1 per call. Prevents AN from looping on zero-reward controls to avoid submit risk. Without this cost, AN discovers that looping on review or decompose is "safer" than submitting a potentially wrong answer.

### Content Selection
- `optionState` loads environment content options into context
- `submit` triggers AN forward pass on content options, selects by logits
- Content never appears in the control action space
- `ATTEMPT_REWARD = 1.0` makes optionState→submit always net positive at random accuracy

### Progressive Control Scaffold (Training)

4-phase introduction during training:
1. `optionState` + `submit` only (0-25%) — force workflow discovery
2. `+ retrieve` (25-50%)
3. `+ generate, query_direct, query_compare, query_sequence` (50-75%)
4. All controls including `decompose`, `review`, `absorb`, `skip` (75-100%)

4-tier domain expansion runs in parallel.

**S50 finding:** Progressive scaffold works — Phase 1 reaches 96-100% D1 in 5 eps. Each new control causes temporary regression but recovery occurs for most domains. Adding multiple controls simultaneously (Phase 3+) causes instability. Recommendation: introduce ONE control per phase.

### Phase 2 AN-Directed Retrieval

Query tokens enable the AN to drive its own WM retrieval strategy:
- **`query_direct`**: Two-step. Returns top-5 neighbors with weights. Results appended to context as `neighbors: [...]`.
- **`query_compare`**: Three-step (pick A, pick B, compare). Returns equivalence score from shared sequences (40%), edge weight (30%), neighbor overlap (30%). Results appended as `equiv: A B` when threshold exceeded.
- **`query_sequence`**: Two-step. Returns tokens that follow the query token in stored sequences. Results appended as `sequence: [...]`.

Key insight: pre-computed channels (14ch) are globally-scoped and break at scale. AN-directed queries are locally-scoped and scale-invariant.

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

- **PPO hyperparameters:** lr=3e-4 (cosine decay to 1e-5), gamma=0.99, lambda=0.95, clip=0.2, entropy_coef=0.05, epochs=4, batch=5
- **Confidence BCE:** weight=0.5, trained jointly with PPO loss (per-option targets)
- **Novelty MSE:** weight=0.3, trained jointly. Targets from WM channels before control zeroing.
- **WM:** Minimal training WM (~300 nodes) for speed. Full leading WM (45K nodes, 2.8M edges) for benchmarks.
- **Progressive scaffold:** 4-phase controls, 4-tier domains. See Control Token Architecture above.
- **Domains:** 19 active training domains (S60): FactsQA, Category, Sequence, TokenMath, Equiv, Kinship, GapDetect, Memory, SelfNoise, AdvMath, Logic, WikiComp, SelfTrain, WordRel (D8), ReadComp, ConfCal, EpiRecall, SignalRec, Comedy
- **Auto-escalation (S60):** When a domain's EMA running average reaches 40%, it auto-escalates to the next difficulty level at the start of the next training block. Tracked in checkpoint as `running_avgs`.
- **Enrichment cost:** -0.1 per non-workflow control call.
- **Observation:** `scripts/observe_sandbox.py` loads checkpoint, runs sandbox with zero reward

---

## Domain Difficulty Levels (S60)

| Domain | Current Level | Max Defined | Question Type |
|--------|--------------|-------------|---------------|
| WordRel | D8 | D8 | Synonyms, antonyms, definitions, analogies, chains, odd-one-out, relation ID, homonyms |
| GapDetect | D2 | D3 | Meta-knowledge: 1-3 answerable + 2-4 unanswerable questions |
| ReadComp | D2 | D2+ | Recall from absorbed book chapters |
| EpiRecall | D2 | D3 | Short-term episodic memory recall |
| Kinship | D2 | D3 | Family relationship reasoning |
| FactsQA | D1 | D3 | Factual knowledge retrieval |
| Equiv | D1 | D3 | Algebraic equivalence proofs |
| Comedy | D1 | D3 | Puns (D1), irony (D2), absurd juxtaposition (D3) |
| TokenMath | D1 | D3 | Single-step arithmetic |
| Logic | D1 | D3 | Syllogistic reasoning |
| Category | D1 | D3 | Category membership identification |
| Sequence | D1 | D3 | Sequence completion |
| AdvMath | D1 | D3 | Two-step arithmetic, word problems, algebra |
| SignalRec | D1 | D3 | Pattern detection (repeat, outlier, parity) |
| Memory | D1 | D3 | Temporal ordering (days, months, sequences) |
| ConfCal | D1 | D3 | Confidence calibration (answer vs "unknown") |
| WikiComp | D1 | D3 | Fill-in-the-blank from corpus |
| SelfNoise | D3 | D3 | Noise exploration |
| SelfTrain | D1 | D1 | Self-directed training |
