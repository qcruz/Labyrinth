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
│  get_compact_state_structured() → (ctx[69], opts[N,14])   │
└────────────────────────┬──────────────────────────────────┘
                         │ 14-channel compact state
                         │ (relevance, affinity, overlap, recency,
                         │  coverage, familiarity, seq_cooc,
                         │  control_token_id)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                   TALK (Action Network)                    │
│  Transformer Actor-Critic (2-layer, 4-head, 64d)          │
│  Self-attention over per-option signal channels           │
│  4 heads: policy, value, confidence, novelty              │
│  Control token architecture: AN picks workflow,            │
│    not content. Content selected inside submit.            │
│                                                           │
│  Trained via PPO + BCE (confidence) + MSE (novelty)       │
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

The AN never selects content directly. Instead, it picks **control tokens** — generalized workflow primitives:

```
receive input → [retrieve]* → [optionState] → [submit]
                                                  ↓
                                          content selection
                                          via AN forward pass
```

| Control | Purpose |
|---------|---------|
| `optionState` | Load content options into context |
| `submit` | Select answer from content via AN logits |
| `retrieve` | Pull WM neighbors into working buffer |
| `generate` | Call TextGen with buffer as prompt |
| `review` | Remove noise tokens from context |
| `decompose` | Split context, resolve via pivot search |
| `query_direct` | WM top-K neighbors for a token |
| `query_compare` | WM equivalence test between two tokens |
| `query_sequence` | WM positional co-occurrence continuations |
| `absorb` | Write context to WM (confidence-weighted) |
| `skip` | Pass without acting |

The AN learns WHEN and HOW to use each control. Simple tasks: `optionState → submit`. Complex tasks: `retrieve → decompose → review → optionState → submit`. Workflow emerges from training, not scripting.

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

### Focused Training — Progressive Control Introduction (S50)

5 core domains, progressive control + difficulty ramp. Demonstrates workflow discovery and control token learning.

**Phase 1: optionState + submit only (D1)**

| Domain | Accuracy | Controls |
|--------|----------|----------|
| FactsQA | 100% | optionState=50% submit=50% |
| Category | 100% | optionState=50% submit=50% |
| Sequence | 100% | optionState=50% submit=50% |
| Equivalence | 90% | optionState=50% submit=50% |
| TokenMath | 96% | optionState=50% submit=50% |

**Phase 2: + retrieve (D1+D2)**

| Domain | D1 | D2 |
|--------|-----|-----|
| FactsQA | 100% | 100% |
| Category | 100% | 100% |
| Sequence | 100% | 36% |
| Equivalence | 84% | 40% |
| TokenMath | 94% | 79% |

**Phase 3: + decompose + review (D1+D2+D3)**

| Domain | D1 | D2 | D3 |
|--------|-----|-----|-----|
| FactsQA | 93% | 95% | 91% |
| Category | 100% | 87% | 86% |
| Sequence | 98% | 38% | 23% |
| TokenMath | 92% | 71% | 49% |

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
- **Gap detection**: 100% — identifies which questions it can answer
- **Logical extrapolation**: 76.7% average across 6 domains with unified focus
- **Cooperative behavior**: Tournament dominance at 81.5%, reciprocity emerges at 1000 eps
- **Cross-architecture conversation**: 99% fidelity at 3x Llama absorption volume
- **Sandbox exploration**: 5/5 pages visited, zero-reward emergent behavior from game training

---

## Environments (66 total)

38 ControlEnv (control token architecture), 28 old Environment base. 33 in active training across 4 tiers.

See `docs/ENVIRONMENTS.md` for the complete catalog.

### Training Tiers

| Tier | Domains | Controls Available |
|------|---------|-------------------|
| 1 — Core (8) | Facts, Category, Sequence, Math, Calibration, Signal, Exploration, Equiv | optionState, submit |
| 2 — Expanded (17) | + GapDetect, TopicCont, Kinship, Logic, AdvMath, CoopAcq, TextPred, ReadComp, LitUnd, games... | + retrieve |
| 3 — Generative (5) | TextProd, LlamaInt, FactsGen, TextReview, MathGen | + generate, queries |
| 4 — Audio (4) | AudioListen, AudioSimon, AudioPitch, AudioMorse | All controls |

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
  environments/   — training environments (66 domains)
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
| `scripts/train_leading_model.py` | Full training: builds WM, trains AN across all domains, saves checkpoint |
| `scripts/train_focused.py` | Focused training: progressive control introduction on core domains |
| `scripts/observe_sandbox.py` | Load checkpoint, run sandbox (zero reward, observation only) |
| `scripts/build_leading_wm.py` | Build/rebuild leading WM with all accumulated data |
| `scripts/measure_cls.py` | Continual Learning Score: same AN with 4 WM levels |
| `experiments/benchmark_sweep.py` | MSI: evaluate checkpoint on all benchmarks |
