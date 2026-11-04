# Labyrinth

A three-component architecture for continual learning: a **World Model** (Summer — token co-occurrence graph), an **Action Network** (Talk — transformer actor-critic), and a **Text Generator** (TextGen — autoregressive transformer). The world model accumulates knowledge from any domain without forgetting. The action network learns workflow strategies to use that knowledge. Together they form **Summertalk**.

No external RL libraries. Built from scratch in PyTorch.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                  SUMMER (World Model)                     │
│  Token co-occurrence graph (unbounded, no backprop)       │
│                                                           │
│  Nodes: every unique token ever observed                  │
│  Edges: co-occurrence weights + positional distance       │
│  Index: sequence inverted index for triangulation         │
│                                                           │
│  observe_sequence() → grow graph                          │
│  get_compact_state_structured() → (ctx[70], opts[N,15])   │
└────────────────────────┬──────────────────────────────────┘
                         │ 15-channel compact state
                         │ (relevance, affinity, overlap, recency,
                         │  coverage, familiarity, seq_cooc,
                         │  sliding_window, control_token_id)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                   TALK (Action Network)                    │
│  Transformer Actor-Critic (2-layer, 4-head, 64d)          │
│  Self-attention over per-option signal channels           │
│  4 heads: policy, value, confidence, novelty              │
│  Scoring MLP: per-option WM channel → score (481 params)  │
│  Control token architecture: AN picks workflow,            │
│    not content. Content selected inside submit.            │
│                                                           │
│  Trained via PPO + BCE (confidence) + MSE (novelty)       │
│    + CE (scoring MLP, separate optimizer)                  │
└────────────────────────┬──────────────────────────────────┘
                         │ generate / review / submit
                         ▼
┌──────────────────────────────────────────────────────────┐
│                  TEXTGEN (Internal Tool)                   │
│  Transformer LM (2L/4h/128d, 50-token context)           │
│  2.56M token corpus (books, wiki, conversations)          │
│  Called by AN via 'generate' control token                 │
│  PPL 13 (transformer base)                                │
└──────────────────────────────────────────────────────────┘
```

### Control Token Architecture

The AN never selects content directly. Instead, it picks **control tokens** — generalized workflow primitives. Content exists in the context buffer and is acted upon by controls. This separation ensures the AN learns transferable workflow skills rather than being biased by WM signal on content tokens.

```
receive input → [retrieve]* → [optionState] → [evaluate]* → [submit]
                     ↑                              |
                     └── [decompose] / [review] ────┘
```

#### Control Token Specification

**`optionState`** — Load answer options into context
- Calls `_get_content_options()` on the environment to get candidate answers and the correct index
- Appends raw answer tokens directly to `context_tokens`
- Saves pre-option context separately (for submit to use as question context)
- Stores answer metadata in `_pending_answers` (candidates, correct_idx, correct_answer)
- Returns 0.0 reward (neutral — loading options is free)
- Must be called before `submit` can grade an answer; submit without prior optionState returns -1.0
- Can be called multiple times (reloads fresh options each time)

**`submit`** — Select and grade an answer via learned WM channel scoring
- Requires `_pending_answers` to be set (by prior optionState call)
- Computes WM signal for each candidate answer token against the question context:
  - Calls `get_compact_state_structured(opt_tokens, context_tokens=question_ctx)`
  - Multi-word candidates are split into token lists for WM lookup
  - Per-channel min-max normalization across options to [0,1]
  - Scoring MLP (`Linear(14,32)→ReLU→Linear(32,1)`, shared weights) scores each option from its 14 normalized WM channels
  - Selects highest-scoring candidate
- Scoring MLP trained via cross-entropy loss (correct answer should score highest), separate optimizer at lr=0.01, decoupled from PPO
- Pluggable scorer: `_submit_scorer` callback on ControlEnv allows alternative scoring functions
- Grades selection against correct index, returns environment-specific reward
- Adds `ATTEMPT_REWARD` (1.0) to every submission to ensure optionState→submit is net positive even at random accuracy
- Resets all pending state after grading (pending_answers, enrichment count, etc.)
- Without prior optionState: returns -1.0 penalty (empty submit)

**`retrieve`** — Pull WM neighbors into working buffer
- Takes the last token in `working_buffer` as query
- Calls `wm.get_compact_state_structured()` with query token against context
- Retrieves top activated tokens from WM and adds them to `working_buffer`
- Returns small positive reward if new information retrieved, 0.0 if redundant
- Useful for enriching context before submit — helps WM discriminate better

**`evaluate`** — AN-driven answer elimination (inverse of review)
- Requires `_pending_answers` with >1 candidate remaining
- Runs AN forward pass on candidate tokens as options against question context
- Removes the lowest-scored candidate (by AN logits): `logits.argmin()`
- Updates `_pending_answers` candidates list and recalculates correct_idx
- Removes the eliminated token from `context_tokens`
- Returns 0.0 reward (neutral — value comes from improving submit accuracy)
- Narrows the answer field so submit picks from higher-quality candidates
- Available only when candidates exist and count > 1

**`decompose`** — Split context and resolve via WM pivot search
- Takes current context tokens and finds a WM pivot point (a token with high connectivity to both halves of the context)
- Adds the pivot token and its neighborhood to context, enriching the signal
- Returns 0.0 reward (escalating cost: -0.05 × n for nth call per round)
- Useful for complex problems where direct WM signal is ambiguous

**`review`** — Remove weakest context token (noise filter)
- Examines context tokens and removes the one with lowest WM activation signal
- Uses relative threshold and position-weighted protection (earlier context tokens are protected more)
- Caps at 3 removals per call to prevent over-pruning
- Returns 0.0 reward (value comes from cleaner context improving submit accuracy)
- Inverse of decompose: decompose adds signal, review removes noise

**`generate`** — Call TextGen with buffer as prompt
- Passes `working_buffer` contents as prompt to the internal TextGen model
- TextGen generates continuation tokens and places them in `output_buffer`
- Returns 0.0 reward (value comes from using generated content)
- Used in generative tasks (text production, fact generation, etc.)

**`absorb`** — Write context to WM (confidence-weighted)
- Takes current context content and observes it into the WM via `observe_sequence()`
- Weight multiplied by AN's confidence head value: high confidence = strong WM edges, low = weak
- Floor of 0.1 prevents zero-weight absorption
- Returns reward scaled by novelty of absorbed content (novel tokens give higher reward)
- Used to learn from environmental content during interaction

**`query_direct`** — WM top-K neighbors for a token
- AN picks a token from context, WM returns its top-K neighbors with edge weights
- Results injected into context as enrichment
- Returns 0.0 reward; +0.0 (value from improved discrimination only)

**`query_compare`** — WM equivalence test between two tokens
- AN picks two tokens, WM returns comparison vector (shared sequences, neighbor overlap, edge strength, positional match, seq cooccurrence, pivot reachability)
- Results added to context for the AN to interpret
- Returns 0.0 reward

**`query_sequence`** — WM positional co-occurrence continuations
- AN picks a token, WM returns positional co-occurrence hits against current context
- Useful for sequence completion tasks (finding what follows a pattern)
- Returns 0.0 reward

**`skip`** — Pass without acting
- Does nothing, returns environment-specific skip reward (typically 0.0 or small negative)
- Used when the AN determines no action is beneficial

#### Universal Loop

The AN learns WHEN and HOW MANY times to call each control. Simple tasks: `optionState → submit`. Complex tasks: `retrieve → decompose → review → optionState → evaluate → submit`. The workflow emerges from training, not scripting.

#### Design Rules

- **Control tokens are never domain-specific.** Every control must be useful across multiple environments.
- **Content never competes with controls.** The AN's option space contains ONLY control tokens.
- **Escalating enrichment cost.** Non-free controls (decompose, review, evaluate) cost -0.05 × n where n increments per call per round, resets after submit.
- **Step limit per episode.** Prevents infinite cycling. Negative reward for no submit before limit.
- **Confidence flows through absorb.** AN confidence head value becomes WM edge weight multiplier.

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions
- **Knowledge and reasoning separated**: WM stores facts, AN learns workflow strategies to use them
- **Domain-general**: Same architecture handles math, text, facts, images, sequences, analogies, games, audio, strategy
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-directed learning**: AN controls what to absorb, retrieve, and generate
- **Self-knowledge**: AN knows what it knows (confidence calibration, gap detection)
- **Additive only**: No pruning, no forgetting — architecture grows without information loss
- **Control-content separation**: AN learns transferable workflow skills, not content-specific patterns

---

## Current Performance

### Incremental Training v17 (S56, 11 domains, epoch 227)

Full control token architecture with split sliding window channels, scoring MLP, TextGen integration. Enriched WM (~393 nodes base, grows during training). All 8 control tokens active on all domains.

| Domain | Avg Acc | Notes |
|--------|---------|-------|
| GapDetect D1 | 91% | Near ceiling |
| Category D1 | 55% | Strong, climbing |
| Kinship D1 | 51% | Stable |
| SelfNoise D3 | 40% | Exploration domain |
| Sequence D1 | 35% | Improving (was 22% at v13) |
| Equiv D1 | 31% | Recovering |
| TokenMath D1 | 30% | Fixed via sliding window split (S54) |
| Memory D1 | 24% | Near random — needs structural fix |
| LlamaConvo D1 | 100% | Full-response generate→select→submit pipeline |
| LlamaConvo D2 | 80-100% | WM growth reward, AN-controlled absorb |

Controls: optionState, submit, decompose, review, evaluate, absorb, retrieve, generate. All active on all domains. TextGen available everywhere.

### LlamaConversation Pipeline (S56)

Live model-to-model dialogue with Llama 3.1 via ollama. The AN drives the conversation using standard control tokens:
- `generate` calls TextGen with context → produces full response strings
- Multiple `generate` calls accumulate response options
- `optionState` selects one full response via MLP scoring
- `submit` sends selected response to Llama, Llama replies naturally
- `absorb` (D2+) AN-controlled, writes Llama content to WM

D2 accuracy = submitted content AND (generated OR absorbed) per exchange. MLP scores discriminate between generated options (spread: -0.8 to +1.3).

### Historical Benchmarks (Pre-S45, Direct Option Selection)

These results used direct content selection (AN picks from content options), not the current control token architecture. Included for historical reference.

| Domain | d1 | d2 | d3 |
|--------|-----|-----|-----|
| Math | 98.8% | 79.5% | 55.0% |
| FactsQA | 100% | 100% | 100% |
| Category | 100% | 100% | 100% |
| Sequence | 100% | 39.4% | 21.8% |
| TextPred | 46.1% | 42.6% | 43.1% |
| TopicCont | 97.5% | 98.3% | 98.9% |
| Calibration | 100% | 100% | 100% |
| GapDetect | 100% | 100% | 100% |

### Validated Capabilities

- **Continual learning**: CLS +63.7pp (S44). 5/7 domains show STRONG CL benefit. AN has zero base competency — all performance comes from WM knowledge.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer
- **Zero dilution**: Adding new domains never degrades existing ones (confirmed at 20x node scale)
- **Confidence calibration**: 100% — knows when the WM lacks coverage
- **Gap detection**: 91%+ — identifies which questions it can answer
- **MLP merge transfer**: Weight-averaged scoring MLPs from specialized models give +5-17pp on fresh training (S55)
- **Model-to-model conversation**: Full generate→select→submit pipeline with live Llama dialogue (S56)
- **Cooperative behavior**: Tournament dominance at 81.5%, reciprocity emerges at 1000 eps
- **Sandbox exploration**: 5/5 pages visited, zero-reward emergent behavior from game training

---

## Environments (67 total)

39 ControlEnv (control token architecture), 28 old Environment base. 11 in active incremental training (v17), 33 in full training script across 4 tiers.

See `docs/ENVIRONMENTS.md` for the complete catalog. See `docs/TRAINING_ROADMAP.md` for difficulty progression plan.

### Active Incremental Training (v17)

All domains share the same 8 control tokens. 3 random domains per epoch, interleaved rotation.

| Domain | Env Class | Difficulty | Notes |
|--------|-----------|------------|-------|
| FactsQA | FactsQAEnv | D1 | Relational knowledge retrieval |
| Category | CategoryMembershipEnv | D1 | Inverted FactsQA |
| Sequence | SequenceCompletionEnv | D1 | Ordered pattern completion |
| TokenMath | TokenMathEnv | D1 | Character-level arithmetic |
| Equiv | EquivalenceProofEnv | D1 | Direct equivalence chains |
| Kinship | KinshipReasoningEnv | D1 | Compositional family relations |
| GapDetect | GapDetectionEnv | D1 | Meta-knowledge — pick answerable questions |
| Memory | MemoryTestEnv | D1 | Working memory + temporal reasoning |
| SelfNoise | NoiseExplorationEnv | D3 | Reward exploration diversity |
| LlamaConvo | LlamaConversationEnv | D1 | Generate→select→submit to Llama |
| LlamaConvo | LlamaConversationEnv | D2 | WM growth reward, AN-controlled absorb |

### Full Training Tiers (33 domains)

| Tier | Domains | Description |
|------|---------|-------------|
| 1 — Core (9) | Facts, Category, Sequence, Math, Calibration, Signal, Exploration, Equiv, Memory | Foundation — workflow + WM retrieval |
| 2 — Expanded (17) | + GapDetect, TopicCont, Kinship, Logic, AdvMath, CoopAcq, TextPred, ReadComp, LitUnd, games... | Broader reasoning + strategy |
| 3 — Generative (5) | TextProd, LlamaInt, FactsGen, TextReview, MathGen | TextGen integration |
| 4 — Audio (4) | AudioListen, AudioSimon, AudioPitch, AudioMorse | Multimodal |

---

## Stack

- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch

## Project Structure

```
src/
  world_model/    — world model components (token graph, memory)
  neural_net/     — action network (transformer actor-critic)
  environments/   — training environments (67 domains)
  training/       — training loops, loggers, evaluation
  tools/          — internal tools (TextGen)
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts (MSI, CLS, insight)
scripts/          — training, observation, and utility scripts
docs/             — architecture spec, environment catalog, research notes
configs/          — hyperparameter configs
data/             — corpus, cache, runtime data
checkpoints/      — saved model states (gitignored)
```

## Key Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train_incremental.py` | **Primary**: 10-epoch resumable blocks, all domains, all controls. Checkpoint: `incremental_v17.pt` |
| `scripts/train_leading_model.py` | Full training: builds WM, trains AN across all 33 domains, saves checkpoint |
| `scripts/train_focused.py` | Focused training: core functions (build_wm, build_an, collect_episodes, ppo_update) |
| `scripts/observe_sandbox.py` | Load checkpoint, run sandbox (zero reward, observation only) |
| `scripts/build_leading_wm.py` | Build/rebuild leading WM with all accumulated data |
| `scripts/measure_cls.py` | Continual Learning Score: same AN with 4 WM levels |
| `experiments/benchmark_sweep.py` | MSI: evaluate checkpoint on all benchmarks |
