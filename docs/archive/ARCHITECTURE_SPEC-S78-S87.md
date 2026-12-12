# Labyrinth Architecture Spec

Full specification of the World Model (Summer), Action Network (Talk), and TextGen tool.
Updated after each Integration & Update session.

Baseline from Session 78 (2026-11-29). The head targets below reflect Session 87. See the [session log](../../SESSION_LOG.md) for changes since the baseline.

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
- **Activation decay:** 0.9 per context position — gives real recency gradient (S75)

### Output Interface — Activation-Based Band Fingerprint

The WM uses an activation-based encoding where context tokens are activated in the graph, then each option token is scored by simulating its addition to the activation state.

**Process:**
1. `activate_context(tokens)` — activate context tokens in WM graph, spread to 1-hop neighbors at 0.3
2. `_compute_activation_fingerprint()` — compute baseline band statistics over activated nodes
3. For each option: simulate activation (1-hop spread at 0.3), compute band stats, return diff vs baseline

**Band fingerprint structure:** P bands × K statistics per band. Each band is a partition of WM nodes (by node ID). Statistics include: Δ mean_edge_weight, Δ mean_activation, Δ seq_overlap_density, Δ mean_nb_count, triangle closure, recency gradient alignment, and others (K=42 total stats per band).

**Baseline caching (S77):** The baseline fingerprint is cached and only recomputed when activation changes (new `activate_context()` or `clear_context_activation()`). ~12% speedup.

**Activation threshold:** 0.15 (raised from 0.1 in S77 for performance).

### Context Activation Controls

Control tokens manipulate WM activation state:

| Control | Effect on Activation |
|---------|---------------------|
| `retrieve` | Re-activate top-K neighbors of query token |
| `focus` | Narrow activation to top-K strongest nodes |
| `suppress` | Remove option tokens from activation |
| `boost` | Spread activation one hop outward |
| `dampen` | Reduce all activation weights by decay factor |
| `scatter` | Lightly activate random WM nodes |

### Sleepstate — Consolidation, Decomposition, Recomposition & Forgetting

Four maintenance operations run between training epochs:

**Consolidation** (`sleepstate_consolidate()`): Creates transitive edges. For paths A→B→C where both edges are strong, creates a weak direct A→C edge. Max 1000 new edges per pass.

**Decomposition** (`sleepstate_decompose()`): Sub-token discovery. Randomly splits tokens (length >= 4) into sub-tokens, creates new nodes with discounted edge transfer (0.2x parent weight). Max 200 per pass.

**Recomposition** (`sleepstate_recompose()`): Compound token creation. Frequently co-occurring adjacent tokens get combined into compound tokens. Inherits weak edges from both parents.

**Forgetting** (`sleepstate_forget()`): Adaptive probabilistic edge removal. Edges qualify when weight, recency, AND count are all below thresholds. Orphaned nodes tombstoned.

**Adaptive pressure:** `forget_pressure` (0.3–1.2 based on accuracy trend) × `size_scale` (sub-linear growth when WM exceeds target). Training targets: 20K nodes, 100K edges.

**Corpus replenishment:** Every 15 epochs, 200 random corpus sequences fed to WM. **Known issue (S77):** This adds ~40K edges per cycle while sleepstate only removes ~8K, causing WM to balloon from 8K to 25K+ nodes. Needs rebalancing.

| Setting | Pressure | Effect |
|---------|----------|--------|
| Improving (acc +0.02) | 0.3 | Light trim — preserve what's working |
| Flat | 0.7 | Standard trim |
| Declining (acc -0.01) | 1.2 | Heavy trim — clear noise |

### Additional Capabilities
- `find_pivot_candidates()` — domain-general multi-hop pivot discovery
- `score_sequence_coherence()` — bigram/order/coverage scoring
- `observe_sequence()` — grow graph from token sequences (universal absorption)
- `state_dict()` / `load_state_dict()` — checkpoint save/load (rebuilds `_neighbors` on load)
- `get_diagnostics()` — node/edge counts, graph stats

---

## Action Network (Talk)

**Core:** Two separate Transformer Actor-Critics:
- **Policy AN** — PPO-trained (lr=5e-4), selects control tokens
- **Scoring AN** — CE-trained (lr=3e-4), scores content options during submit

### Input
Sequence of `[context_token, option_0, ..., option_N]`:
- Context projected from input dim → hidden dim via `context_proj`
- Options projected from input dim → hidden dim via `option_proj`
- Learned type embeddings (context vs option) via `type_embedding`
- Sinusoidal positional encoding for options (variable-width, not learned)

### Heads — Dependency Chain (S78, updated S85)

The AN has 5 output heads arranged in a dependency chain. Upstream head outputs are fed (detached) as inputs to downstream heads. Each head trains against its own independent target — no gradient leaks between heads.

```
transformer output
    ├── ctx_output ──→ confidence_head → conf ──┐
    │               ──→ novelty_head   → nov  ──┤
    │                                           ▼ (detached)
    ├── [ctx, opt, conf, nov] ──→ reward_head → rew ──┐
    │                                                   ▼ (detached)
    └── [ctx, conf, nov, rew_stats(3), wm_growth] ──→ value_head → V(s)
```

| Head | Input | Output | Target | Training |
|------|-------|--------|--------|----------|
| **Policy** | opt_output | 1 logit per option | Advantage | PPO (clipped ratio) |
| **Confidence** | context token | scalar sigmoid | Transition confidence (will next state be more familiar?) | MSE against sigmoid(10 × change in familiarity) |
| **Novelty** | context token | scalar sigmoid | Magnitude of activation change | MSE against sigmoid(L1 distance between consecutive eight-component activation fingerprints − 2) |
| **Reward** | ctx + opt + conf + nov (all detached) | per-option scalar | Actual step reward | MSE (action-conditioned) |
| **Value** | ctx + conf + nov + rew_stats(mean,max,std) + wm_growth (all detached) | scalar | Discounted returns | PPO (smooth L1) |

**Value head input (d_model + 6):**
| Component | Dims | Source |
|-----------|------|--------|
| Context output | d_model (64) | Transformer context token |
| Confidence | 1 | Confidence head (detached) |
| Novelty | 1 | Novelty head (detached) |
| Reward pred mean | 1 | Reward head across options (detached) |
| Reward pred max | 1 | Reward head across options (detached) |
| Reward pred std | 1 | Reward head across options (detached) |
| WM growth rate | 1 | WM.compute_growth_rate() (detached) |

**Closed-loop architecture (S85, targets revised S87):** The head chain is designed for eventual self-sufficient operation:
- Confidence head predicts state transitions (will familiarity increase?)
- Novelty predicts the size of the activation change. A large change can move toward either more or less familiar states.
- Reward head learns to predict rewards conditioned on conf + nov
- Value head estimates long-term returns using all head outputs + WM growth rate
- `compute_intrinsic_reward()` combines confidence verification + exploration bonus
- Intrinsic reward can be blended with environment reward via `intrinsic_blend` (currently 0.0 — observe only)
- Training acts as guardrail: environment rewards correct the reward head when intrinsic estimation is wrong

**WM growth as long-term value signal (S85):** The WM tracks node/edge growth over a sliding window of 50 snapshots. Growth rate is sigmoid-normalized to 0-1. A growing WM (>0.5) signals exploration and new knowledge acquisition. A stagnant WM (0.5) signals the agent is stuck in familiar territory. This gives the value head a long-term signal: short-term reward comes from navigating familiar space correctly, but long-term value requires growing the WM into unfamiliar territory.

**Design rationale (S78):** The chain enables emergent reward-from-heads behavior. Confidence and novelty provide informative inputs for reward prediction. All three inform the value estimate. Detachment ensures each head maintains its own training objective while reading upstream signals.

**Head independence principle (S49):** Each head trains against its own distinct target signal. Heads must never reproduce the AN's final action decisions.

### Scoring AN Replay Buffer (S76)
The scoring AN trains via CE loss on content selection samples. A replay buffer (max 2000 samples) prevents catastrophic interference — each CE update trains on current epoch samples + random sample from buffer. Without this, escalation in one domain (e.g., Sequence D1→D2) disrupts other domains' learned scoring patterns.

### Variable-Width Support
Same trained network handles 2, 3, 5, 10+ options. Option count inferred from input shape. Sinusoidal PE (not learned embeddings) enables generalization to unseen option counts.

---

## TextGen (Internal Tool)

**Core:** Autoregressive language model. AN calls it via `generate` control token.

### Backend: Transformer (default, as of Session 33)
- 2-layer Transformer with causal self-attention
- 128d model, 4 heads, 512d feedforward, 50-token context window
- PPL 13 at 162K corpus

### Interface (`src/tools/text_gen.py`)
- `TextGenTool(backend="transformer")`
- `build_vocab(sequences)` — build token vocabulary
- `train(sequences, epochs, lr)` — train on next-token prediction
- `generate(prompt_tokens, max_tokens, temperature, top_k)` — autoregressive generation
- `state_dict()` / `load_state_dict()` — checkpoint save/load

### Corpus
- Persistent at `data/text_corpus/corpus.json`
- 1.68M tokens (43K seqs) — 10 Gutenberg books, Wikipedia, Llama, factual patterns, math
- Target: 5M+ tokens for generalization

---

## Control Token Architecture

AN interacts with environments through control tokens only. Content never competes with controls.

### Control Token Vocabulary (40 defined, 32 active)

See `docs/CONTROL_TOKENS.md` for the full registry with usage stats, shelved controls, and design rules.

**Active controls (32) by category:**

| Category | Tokens |
|----------|--------|
| **Workflow** | `optionState`, `submit`, `absorb`, `generate` |
| **Queries** | `query_direct`, `query_compare`, `query_sequence`, `query_edge`, `query_rank` |
| **Context enrichment** | `decompose`, `rephrase` |
| **Activation manipulation** | `suppress`, `dampen` |
| **Signal processing** | `gate`, `isolate` |
| **Text buffer** | `writeTop`, `writeText`, `appendText`, `readActivation`, `readFiltered` |
| **Combination** | `converge`, `contrast`, `probe` |
| **Variants (S84)** | `absorbSelective`, `absorbWeak`, `writePivot`, `writeSequence`, `generateConstrained` |
| **New (S84)** | `rewind`, `sampleBuffer` |
| **Text output** | `clearText` |

**Shelved (S83-84):** `skip`, `focus`, `sharpen`, `normalize`, `scatter`, `retrieve`, `amplify`, `sweep`, `prune`, `refine`, `boost`

### Reward Structure

| Control | Base Reward | Notes |
|---------|------------|-------|
| `optionState` | 0.0 | Free — productive workflow |
| `submit` | ATTEMPT_REWARD (1.0) + accuracy reward | Core reward source |
| `skip` | 0.0 | Free |
| All others | 0.0 - escalating cost | -0.08 × step_number per round |
| Timeout (no submit) | -1.0 | Episode ends at max_steps |

**Per-round step cost (S61):** Escalating cost `0.08 × step_number` per round. Forces AN to learn efficient workflows. Max 6 steps per round (forced submit at cap). Max 20 rounds per episode.

### Content Selection
- `optionState` loads environment content options into context
- `submit` triggers scoring AN forward pass on content options, selects highest-scoring
- Content never appears in the control action space
- `ATTEMPT_REWARD = 1.0` makes optionState→submit always net positive at random accuracy

---

## Checkpoint Format

### Incremental Training Checkpoint (`incremental_v44_rewhead.pt`)

| Key | Contents |
|-----|----------|
| `an_state` | Policy AN state_dict |
| `opt_state` | Policy AN optimizer state |
| `scoring_an_state` | Scoring AN state_dict |
| `scoring_opt_state` | Scoring AN optimizer state |
| `wm_state` | WM state_dict (full graph, vocab, sequences) |
| `epoch` | Current epoch number |
| `running_avgs` | Per-domain EMA running averages |
| `domain_levels` | Per-domain current difficulty level |
| `episode_counts` | Per-domain episode counts |
| `rotate_idx` | Domain rotation index |
| `overall_accuracy` | Overall accuracy for sleepstate pressure |

### Leading Model Checkpoint (`leading_model.pt`)

Contains WM + AN + TextGen state from full training runs. TextGen loaded from here by incremental training.

---

## Training Configuration (Incremental v43)

Script: `scripts/train_incremental.py`

- **Policy AN:** PPO, lr=5e-4, gamma=0.99, lambda=0.95, clip=0.2, entropy_coef=0.05
- **Scoring AN:** CE loss, lr=3e-4, replay buffer (2000 samples)
- **WM:** Persistent — saved/loaded from checkpoint, grows during training
- **WM data feeds (dashboard-togglable):** math_starter, facts_starter, kinship, equivalence, word_relations, causal, sequential, corpus (500 seqs), taxonomy (category membership)
- **Sleepstate:** Consolidation + decomposition + recomposition + forgetting between each 10-epoch block
- **Corpus replenishment:** 200 random sequences every 15 epochs
- **Domains:** 20 active, 3 random per epoch, interleaved rotation
- **Controls:** 14 active (see vocabulary above)
- **Auto-escalation:** When running avg ≥ random + 10pp for 3+ episodes, escalate to next difficulty
- **Per-round:** Max 6 steps, escalating step cost (0.08 × step#), max 20 rounds
- **Checkpoint:** Saved every 5 epochs during long runs

### Domain Difficulty Levels (Epoch 315)

| Domain | Level | Max | Notes |
|--------|-------|-----|-------|
| ConfCal | D9 | 10 | Dead — needs de-escalation |
| ReadComp | D9 | 10 | Dead — needs de-escalation |
| Kinship | D8 | 10 | Just escalated |
| GapDetect | D8 | 10 | Marginal |
| FactsQA | D5 | 10 | |
| Sequence | D5 | 10 | Simplified D1 (single next token) |
| GenTrain | D5 | 8 | |
| Logic | D5 | 6 | |
| WordRel | D5 | 10 | |
| Category | D4 | 10 | Echo-match D1, taxonomy reinforcement |
| EpiRecall | D4 | 10 | |
| Comedy | D3 | 3 | At cap |
| Equiv | D3 | 10 | Identity match D1 |
| Fidelity | D3 | 10 | Dead |
| Memory | D3 | 10 | Stalled |
| Analogy | D2 | 10 | Below random |
| SignalRec | D2 | 6 | |
| TokenMath | D2 | 10 | |
| AdvMath | D1 | 10 | |
| WikiComp | D1 | 10 | |
