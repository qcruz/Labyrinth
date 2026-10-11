# Labyrinth

A dual-architecture system for continual learning: a **World Model** (knowledge store) paired with an **Action Network** (decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks.

No external RL libraries. Built from scratch in PyTorch.

---

## Performance

### Model Strength Index (MSI)

MSI = Knowledge × Efficiency × Alignment — a single unbounded metric tracking overall model capability.

| Version | MSI | Knowledge | Efficiency | Alignment |
|---|---|---|---|---|
| Transformer AN + Gap Detection | **5.1302** | 1.913 | 1.105 | 2.428 |
| Transformer AN (Session 12) | 4.0420 | 1.900 | 1.103 | 1.928 |
| MLP AN (Session 11) | 1.3402 | 1.294 | 1.034 | 1.002 |

### Core Benchmarks (Transformer AN, 200 eps, seed 42)

```
Domain                         Accuracy   NScore
────────────────────────────────────────────────
Math Addition                    99.2%     0.990
Facts QA                        100.0%     1.000
Category Membership             100.0%     1.000
Sequence Completion             100.0%     1.000
Text Prediction                  51.7%     0.396
Topic Continuation               96.7%     0.959
Confidence Calibration           96.4%     0.955
Gap Detection                   100.0%     1.000
```

### Insight Benchmarks (Transformer AN, 200 eps)

```
Benchmark                 Accuracy   Grade
──────────────────────────────────────────
Context Recall              77.4%      B
Topic Continuation          96.8%      A
Confidence Calibration     100.0%      A
Gap Detection              100.0%      A
──────────────────────────────────────────
Average                     93.5%      A
```

100% unknown detection — the AN perfectly identifies when the WM lacks coverage.
100% gap detection — the AN perfectly identifies which questions it can answer.

### Interactive Chat

Retrieval-based conversational prototype using WM triangulation + AN selection.

```
  you> what capital France
  bot> the capital of France is Paris

  you> tell about Japan
  bot> Japan is in Asia and its capital is Tokyo

  you> cat is_a
  bot> a cat is a mammal

  you> what is quantum physics
  bot> I don't have information about that.
```

Full-sentence responses from REPLY-delimited teaching sequences. Properly rejects unknown topics.

### Transformer AN Head (vs MLP baseline, 500 eps, seed 42)

```
Domain           MLP      Transformer    Delta
─────────────────────────────────────────────────
Math             50.1%      99.1%       +49.0%
Facts            81.6%     100.0%       +18.4%
Sequence         61.0%     100.0%       +39.0%
Analogy          28.1%      98.1%       +69.9%
Calibration      87.0%     100.0%       +13.0%
```

### Difficulty 2 Benchmarks (Transformer AN, 500 eps)

```
Benchmark              d1         d2      Delta
───────────────────────────────────────────────
FactsQA              100.0%    100.0%      0.0%
Category             100.0%    100.0%      0.0%
Calibration          100.0%    100.0%      0.0%
Math                  99.1%     78.1%    -21.0%
TextGen                  —      70.8%        —
ContextRecall         74.1%     64.1%    -10.0%
Sequence             100.0%     52.1%    -47.9%
Analogy               98.1%     48.1%    -50.0%
```

### Cross-Domain Unified WM (seed 42)

```
Domain       Baseline   Unified    Delta
──────────────────────────────────────────
Math           62.9%     95.3%    +32.4%
Facts          58.0%     81.1%    +23.1%
Text           48.0%     49.5%     +1.5%
Image          34.3%     47.4%    +13.1%
──────────────────────────────────────────
AVERAGE        50.8%     65.2%    +14.4%
```

No cross-domain dilution — unified WM is strictly >= single-domain baselines.

### AN→WM Write-Back (Transformer AN)

```
Task         Baseline   WB-Correct    Delta
─────────────────────────────────────────────
Analogy       70.1%      100.0%      +29.9%
FactsQA      100.0%      100.0%       0.0%
Sequence     100.0%      100.0%       0.0%
```

Self-teaching through correct-answer write-back. Write-back (all) is toxic — collapses to random.

---

## Performance History

| Session | Date | Key Result |
|---|---|---|
| 14 | 2026-10-11 | Chat REPL, gap detection (100%), insight avg 93.5%, MSI 5.13 |
| 13 | 2026-10-10 | D2 benchmarks, write-back with transformer, public benchmark planning |
| 12 | 2026-10-10 | Transformer AN: +49% math, +70% analogy. Insight avg 21%→70% |
| 11 | 2026-10-10 | Suffix matching: Sequence 20%→81%, Analogy 20%→58%. MSI 1.34 |
| 10 | 2026-10-10 | 7 new environments. Position-invariant retrieval. Insight baselines |
| 9 | 2026-10-09 | Unified WM: +14.4% cross-domain transfer, math 95.3% |
| 8 | 2026-10-09 | Image tokenization: 3×3 patches, 69.2% on MNIST digits |
| 7 | 2026-10-09 | Rich state (89d) broke 80% ceiling: 76%→90% average |
| 6 | 2026-10-08 | Math variance fixed. Save/load checkpoints |
| 5 | 2026-10-06 | Text prediction 58.6%. Co-evolution +18.1% vs random |
| 4 | 2026-10-05 | Text prediction env. Wikipedia fill-in-the-blank |
| 3 | 2026-10-04 | Multi-op math 81.8%. Cross-domain +12% transfer |
| 2 | 2026-10-04 | Generalization: 96.5% OOD, 100% novel compositions |
| 1 | 2026-10-03 | Token Graph WM. Interleaved training: 20%→70% |

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     WORLD MODEL                          │
│  Token co-occurrence graph (unbounded, no backprop)      │
│                                                          │
│  Nodes: every unique token ever observed                 │
│  Edges: co-occurrence weights + positional distance      │
│  Index: sequence inverted index for triangulation        │
│                                                          │
│  observe_sequence() → grow graph                         │
│  get_compact_state_tensor() → fixed-size output          │
│  query_token_relevance() → triangulation scores          │
│  find_pivot_candidates() → domain-general pivot discovery│
└────────────────────────┬─────────────────────────────────┘
                         │ compact state + relevance
                         ▼
┌──────────────────────────────────────────────────────────┐
│                    ACTION NETWORK                        │
│  Transformer Actor-Critic trained via PPO                │
│  Self-attention over per-option signal channels          │
│  Reads WM state → outputs action logits + value          │
│  Must generalize, not memorize                           │
└──────────────────────────────────────────────────────────┘
```

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions
- **Knowledge and reasoning separated**: WM stores facts, AN learns to use them
- **Triangulation-based retrieval**: AN reads WM triangulation signals, not positions or embeddings
- **Domain-general**: Same architecture handles math, text, facts, images, sequences, analogies
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-teaching**: AN correct answers reinforce WM knowledge through natural co-occurrence
- **Self-knowledge**: AN knows what it knows (100% calibration, 100% gap detection)

### Environments

| Domain | Type | Best Accuracy | Notes |
|---|---|---|---|
| Token Math | Multiple choice | 99.2% | Add/sub arithmetic |
| Facts QA | Relational triples | 100.0% | Geography, science, taxonomy |
| Category Membership | One-to-many lookup | 100.0% | |
| Sequence Completion | Ordinal chains | 100.0% | Days, months |
| Text Prediction | Fill-in-the-blank | 51.7% | |
| Topic Continuation | Topical coherence | 96.8% | |
| Image Classification | Patch tokens → digit | 69.2% | MNIST 3×3 patches |
| Text Generation | Autoregressive | 46.5% | |
| Analogy | Relational transfer | 98.1% | |
| Confidence Calibration | Self-knowledge | 100.0% | Zero timidity |
| Gap Detection | Meta-knowledge | 100.0% | Which questions can I answer? |
| Context Recall | Episode memory | 77.4% | |
| Equivalence Proof | Multi-hop reasoning | Built | Needs coverage |

---

## Stack

- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch

## Project Structure

```
src/
  world_model/    — world model components
  neural_net/     — action network architectures
  environments/   — training environments (13 domains)
  training/       — training loops, loggers, evaluation
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts (MSI, insight, coverage)
chat.py           — interactive conversational REPL
configs/          — hyperparameter configs
docs/             — architecture notes
checkpoints/      — saved model states (gitignored)
```
