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
│  get_compact_state_activated() → (ctx[C], opts[N,C])      │
│  Band fingerprint encoding for activation-state signals   │
└────────────────────────────┬──────────────────────────────┘
                             │ Activation-based band fingerprint
                             │ per option (P bands × K stats)
                             ▼
┌──────────────────────────────────────────────────────────┐
│                   TALK (Action Network)                    │
│  Policy AN: Transformer Actor-Critic (PPO, lr=5e-4)       │
│  Scoring AN: Transformer (CE, lr=3e-4)                    │
│  Self-attention over per-option signal channels            │
│  5 heads: policy, value, confidence, novelty, reward        │
│  Head chain: conf+nov → reward → value (detached)          │
│  Control token architecture: AN picks workflow,            │
│    not content. Content selected inside submit.            │
└────────────────────────────┬──────────────────────────────┘
                             │ generate / review / submit
                             ▼
┌──────────────────────────────────────────────────────────┐
│                  TEXTGEN (Internal Tool)                   │
│  Transformer LM (2L/4h/128d, 50-token context)           │
│  1.68M token corpus (books, wiki, conversations)          │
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

**40 control tokens defined**, 32 currently active in training. See `docs/CONTROL_TOKENS.md` for the full registry.

| Category | Tokens | Purpose |
|----------|--------|---------|
| **Workflow** | `optionState`, `submit`, `absorb`, `generate` | Core loop |
| **Queries** | `query_direct`, `query_compare`, `query_sequence`, `query_edge`, `query_rank` | AN-directed WM retrieval |
| **Context** | `decompose`, `rephrase` | Enrich context via pivot/pair search |
| **Activation** | `suppress`, `dampen`, `gate`, `isolate` | Manipulate WM activation state |
| **Text buffer** | `writeTop`, `writeText`, `appendText`, `readActivation`, `readFiltered`, `clearText` | Buffer manipulation |
| **Combination** | `converge`, `contrast`, `probe` | Multi-step combos |
| **Variants** | `absorbSelective`, `absorbWeak`, `writePivot`, `writeSequence`, `generateConstrained` | Specialized variants of high-usage controls |
| **New** | `rewind`, `sampleBuffer` | Undo and random exploration |

### Head Dependency Chain

The AN has 5 output heads arranged in a dependency chain. Each head reads upstream outputs (detached) but trains against its own independent target:

```
transformer output
    ├── opt_output ──→ confidence_head → conf ──┐
    │               ──→ novelty_head   → nov  ──┤
    │                                           ▼ (detached)
    ├── [ctx, opt, conf, nov] ──→ reward_head → rew ──┐
    │                                                   ▼ (detached)
    └── [ctx, conf, nov, rew_stats(3), wm_growth] ──→ value_head → V(s)
```

| Head | Input | Target | Purpose |
|------|-------|--------|---------|
| **Confidence** | context token | BCE vs transition direction | Predicts whether next state will be more familiar |
| **Novelty** | context token | MSE vs WM familiarity | Predicts how familiar the current WM state is |
| **Reward** | ctx + opt + conf + nov (all detached) | MSE vs actual step reward | Predicted reward per option |
| **Value** | ctx + conf + nov + rew_stats + wm_growth (detached) | PPO returns | Expected cumulative return (d_model+6 input) |
| **Policy** | opt_output | PPO advantage | Action selection logits |

**Closed-loop target:** The head chain is designed for eventual self-sufficient operation. Confidence verification + novelty tracking generates intrinsic reward via `compute_intrinsic_reward()`. WM growth provides the long-term value signal. Training acts as a guardrail correcting reward estimation errors. Intrinsic blend (currently 0.0) can increase as heads become accurate.

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions
- **Knowledge and reasoning separated**: WM stores facts, AN learns workflow strategies to use them
- **Domain-general**: Same architecture handles math, text, facts, sequences, analogies, games, audio, strategy
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-directed learning**: AN controls what to absorb, retrieve, and generate
- **Additive only**: No pruning, no forgetting — architecture grows without information loss
- **Control-content separation**: AN learns transferable workflow skills, not content-specific patterns
- **Head independence with information flow**: Each head trains on its own signal but can read upstream head outputs for richer decision-making

---

## Current Performance

### Incremental Training v43 (S77, 20 domains, epoch 315)

Activation-based band fingerprint WM encoding. Split scoring: policy AN (PPO) + scoring AN (CE with replay buffer). Auto-escalation. Sleepstate with consolidation + decomposition + recomposition + forgetting. Persistent WM: ~8.7K nodes, ~47K edges in checkpoint (balloons to ~25K nodes during training due to corpus replenishment).

**PI: 55.8** | 11 at D4+ | 16/20 above random

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|
| Kinship | D8 | 23% | 20% | +3 | 3 | Just escalated |
| GapDetect | D8 | 24% | 20% | +4 | 18 | Marginal |
| ConfCal | D9 | 0% | 20% | -20 | 19 | Dead — over-escalated |
| ReadComp | D9 | 0% | 20% | -20 | 20 | Dead — over-escalated |
| FactsQA | D5 | 24% | 20% | +4 | 23 | Marginal |
| Sequence | D5 | 26% | 20% | +6 | 23 | OK |
| GenTrain | D5 | 21% | 20% | +1 | 12 | Marginal |
| Logic | D5 | 22% | 20% | +2 | 15 | Marginal |
| WordRel | D5 | 23% | 20% | +3 | 33 | Marginal |
| Category | D4 | 22% | 20% | +2 | 36 | Marginal |
| EpiRecall | D4 | 28% | 20% | +8 | 27 | OK |
| Comedy | D3 | 27% | 25% | +2 | 7 | OK |
| Equiv | D3 | 26% | 25% | +1 | 32 | Marginal |
| Fidelity | D3 | 0% | 25% | -25 | 40 | Dead |
| Memory | D3 | 25% | 25% | +0 | 40 | Stalled |
| Analogy | D2 | 29% | 33% | -4 | 43 | Below random |
| SignalRec | D2 | 35% | 33% | +2 | 43 | OK |
| TokenMath | D2 | 37% | 33% | +4 | 35 | OK |
| AdvMath | D1 | 50% | 50% | +0 | 47 | At random |
| WikiComp | D1 | 54% | 50% | +4 | 46 | OK |

**Active controls (14):** optionState, submit, decompose, review, evaluate, absorb, retrieve, generate, focus, suppress, boost, dampen, prune, scatter

### Validated Capabilities

- **Continual learning**: CLS +63.7pp (S44). 5/7 domains show STRONG CL benefit.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer
- **Zero dilution**: Adding new domains never degrades existing ones
- **Confidence calibration**: 100% — knows when the WM lacks coverage
- **Gap detection**: 91%+ — identifies which questions it can answer
- **MLP merge transfer**: Weight-averaged scoring MLPs give +5-17pp on fresh training
- **Model-to-model conversation**: Full generate→select→submit pipeline with live Llama dialogue
- **Cooperative behavior**: Tournament dominance at 81.5%, reciprocity emerges at 1000 eps

---

## Environments (67+ total)

20 in active incremental training (v43), with auto-escalation. See `docs/ENVIRONMENTS.md` for the complete catalog.

### Active Incremental Training (v43, 20 domains)

| Domain | Env Class | Current Level |
|--------|-----------|---------------|
| FactsQA | FactsQAEnv | D5 |
| Category | CategoryMembershipEnv | D4 |
| Sequence | SequenceCompletionEnv | D5 |
| TokenMath | TokenMathEnv | D2 |
| Equiv | EquivalenceProofEnv | D3 |
| Kinship | KinshipReasoningEnv | D8 |
| GapDetect | GapDetectionEnv | D8 |
| Memory | MemoryTestEnv | D3 |
| Fidelity | TextFidelityEnv | D3 |
| AdvMath | AdvancedMathEnv | D1 |
| Logic | LogicPuzzleEnv | D5 |
| WikiComp | WikiCompletionEnv | D1 |
| WordRel | WordRelationsEnv | D5 |
| ReadComp | ReadingComprehensionEnv | D9 |
| ConfCal | ConfidenceCalibrationEnv | D9 |
| EpiRecall | EpisodicRecallEnv | D4 |
| SignalRec | SignalRecognitionEnv | D2 |
| Comedy | ComedyRelationEnv | D3 |
| GenTrain | GeneralTrainEnv | D5 |
| Analogy | AnalogyEnv | D2 |

---

## Dashboard

Web-based training dashboard at `dashboard/`. Start with `python3 dashboard/serve.py`.

- **Training tab**: Real-time accuracy charts, per-domain breakdown, control token usage, epoch time with WM size overlay, head alignment (conf separation, value MAE, conf verification %), reward prediction, behavioral metrics (steps/round, buffer hit rate, control diversity), closed-loop KPIs (WM growth, intrinsic reward)
- **Action Network tab**: Policy + scoring head parameters, weight stats, control token distribution
- **World Model tab**: Node/edge stats, top tokens, feed source toggles
- **Sandbox tab**: Start/stop sandbox sessions, real-time step log, control usage + page visit charts, confidence/novelty/familiarity trends, value/reward prediction overlay
- **Controls**: Domain picker, start/stop training, sleepstate toggle, max epoch limit

---

## Stack

- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **Dashboard:** Python HTTP server + vanilla HTML/JS/Chart.js
- **No external RL libraries** — built from scratch

## Project Structure

```
src/
  world_model/    — world model components (token graph, memory)
  neural_net/     — action network (transformer actor-critic)
  environments/   — training environments (67+ domains)
  training/       — training loops, loggers, evaluation
  tools/          — internal tools (TextGen)
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts (MSI, CLS, insight)
scripts/          — training, observation, and utility scripts
dashboard/        — web-based training dashboard
docs/             — architecture spec, environment catalog, research notes
configs/          — hyperparameter configs
data/             — corpus, cache, runtime data
checkpoints/      — saved model states (gitignored)
```

## Key Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train_incremental.py` | **Primary**: 10-epoch resumable blocks, 20 domains, 14 controls. Checkpoint: `incremental_v44_rewhead.pt` |
| `scripts/train_focused.py` | Core functions: build_wm, build_an, collect_episodes, ppo_update |
| `scripts/new_checkpoint.py` | Rebuild WM checkpoint (called by dashboard Build button) |
| `scripts/observe_sandbox.py` | Load checkpoint, run sandbox (zero reward, observation only) |
| `scripts/build_leading_wm.py` | Build/rebuild leading WM with all accumulated data |
| `scripts/measure_cls.py` | Continual Learning Score: same AN with 4 WM levels |
| `experiments/benchmark_sweep.py` | MSI: evaluate checkpoint on all benchmarks |
| `dashboard/serve.py` | Dashboard HTTP server (training control + monitoring) |
