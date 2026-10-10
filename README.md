# Labyrinth

A dual-architecture system for continual learning: a **World Model** (knowledge store) paired with an **Action Network** (decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks.

No external RL libraries. Built from scratch in PyTorch.

---

## Performance

### Model Strength Index (MSI)

MSI = Knowledge × Efficiency × Alignment — a single unbounded metric tracking overall model capability.

| Version | MSI | Knowledge | Efficiency | Alignment |
|---|---|---|---|---|
| Transformer AN (seed 42, 200 eps) | **4.0420** | 1.900 | 1.103 | 1.928 |
| MLP AN (seed 42, 200 eps) | 2.5869 | 1.390 | 1.045 | 1.781 |
| MLP AN original (Session 11) | 1.3402 | 1.294 | 1.034 | 1.002 |

### Core Benchmarks (v2 Token Graph, interleaved, seed 42)

```
Domain                         Accuracy   Grade
────────────────────────────────────────────────
Math Addition                    85.6%      A
Math Add+Sub                     93.8%      A
Facts QA                         80.3%      A
Text Prediction (Wiki)           99.1%      A
Image Classification (d1)        69.2%      B
────────────────────────────────────────────────
Average (excl. image)            89.7%      A
Average (all 5)                  85.6%      A
```

### Format Generalization (suffix matching + multi-format teaching)

```
Task              Before    After    Grade
──────────────────────────────────────────
Category          80.0%    100.0%      A
Sequence          20.0%     80.7%      A
TextGen           34.0%     46.5%      C
Analogy           20.0%     57.7%      B    (2000 eps)
```

### Insight Benchmarks (sessions)

```
Benchmark                 Before    After    Grade
──────────────────────────────────────────────────
Context Recall            18.3%     63.5%      B     (75.9% at 1000 eps)
Topic Continuation        23.1%     85.3%      A
Confidence Calibration    21.0%     61.6%      B     (87.3% standalone)
──────────────────────────────────────────────────
Average                   20.8%     70.1%      B
```

100% unknown detection on confidence calibration — the AN learns when the WM lacks coverage.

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

Self-attention over per-option signal channels lets the AN compare options and learn which signal to trust. Every domain benefits. ~20% training time overhead.

### Difficulty 2 Benchmarks (Transformer AN, 500 eps, seed 42)

```
Benchmark              d1         d2      Delta
───────────────────────────────────────────────
Math                  99.1%     78.1%    -21.0%
FactsQA              100.0%    100.0%      0.0%
Category             100.0%    100.0%      0.0%
Sequence             100.0%     52.1%    -47.9%
Analogy               98.1%     48.1%    -50.0%
ContextRecall         74.1%     64.1%    -10.0%
Calibration          100.0%    100.0%      0.0%
TextGen                  —      70.8%        —
```

Three benchmarks maintain perfect scores at d2. Sequence and Analogy need more WM coverage for d2 relation types.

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

Math 95.3% is the highest single-domain score achieved. No cross-domain dilution.

### AN→WM Write-Back

```
Task         Baseline   WB-Correct    Delta
─────────────────────────────────────────────
Analogy       31.3%       53.1%      +21.8%
FactsQA      100.0%      100.0%       0.0%
```

Write-back (correct only) reinforces knowledge. Write-back (all) is toxic — collapses to random.

---

## Performance History

| Session | Date | Key Result |
|---|---|---|
| 12 | 2026-10-10 | Transformer AN: +49% math, +70% analogy, +39% sequence. Insight avg 21%→70% |
| 11 | 2026-10-10 | Suffix matching: Sequence 20%→81%, Analogy 20%→58%. MSI baseline 1.34 |
| 10 | 2026-10-10 | 7 new environments. Position-invariant retrieval. Insight baselines |
| 9 | 2026-10-09 | Unified WM: +14.4% cross-domain transfer, math 95.3% |
| 8 | 2026-10-09 | Image tokenization: 3×3 patches, 69.2% on MNIST digits |
| 7 | 2026-10-09 | Rich state (89d) broke 80% ceiling: 76%→90% average. Multi-hop +20% FactsQA |
| 6 | 2026-10-08 | Math variance fixed (D→B). Save/load checkpoints. Equivalence proofs |
| 5 | 2026-10-06 | Text prediction 58.6%. Co-evolution +18.1% vs random expansion |
| 4 | 2026-10-05 | Text prediction env. Corpus mode with Wikipedia fill-in-the-blank |
| 3 | 2026-10-04 | Multi-op math 81.8%. Cross-domain +12% transfer |
| 2 | 2026-10-04 | Generalization breakthrough: 96.5% OOD, 100% novel compositions |
| 1 | 2026-10-03 | Token Graph WM built. Interleaved training: 20%→70% |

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
│  get_multi_hop_compact_state_tensor() → multi-hop output │
└────────────────────────┬─────────────────────────────────┘
                         │ compact state + relevance
                         ▼
┌──────────────────────────────────────────────────────────┐
│                    ACTION NETWORK                        │
│  Actor-Critic MLP trained via PPO                        │
│  Reads WM state → outputs action logits + value          │
│  Must generalize, not memorize                           │
└──────────────────────────────────────────────────────────┘
```

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions (exceeds 70% in-distribution)
- **Knowledge and reasoning separated**: WM stores facts, AN learns to use them
- **Triangulation-based retrieval**: AN reads WM triangulation signals, not positions or embeddings (verified by shuffled WM test)
- **Domain-general**: Same architecture handles math, text, facts, images, sequences, analogies
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-teaching**: AN correct answers reinforce WM knowledge through natural co-occurrence

### Environments

| Domain | Type | Best Accuracy | WM |
|---|---|---|---|
| Token Math | Multiple choice | 95.3% | v2 |
| Facts QA | Relational triples | 81.1% | v2 |
| Text Prediction | Fill-in-the-blank | 99.1% | v2 |
| Image Classification | Patch tokens → digit | 69.2% | v2 |
| Category Membership | One-to-many lookup | 100% | v2 |
| Text Generation | Autoregressive | 46.5% | v2 |
| Analogy | Relational transfer | 57.7% | v2 |
| Sequence Completion | Ordinal chains | 80.7% | v2 |
| Context Recall | Episode memory | 75.9% | v2 |
| Topic Continuation | Topical coherence | 85.3% | v2 |
| Confidence Calibration | Self-knowledge | 61.6% | v2 |
| Equivalence Proof | Multi-hop reasoning | Built | v2 |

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
  environments/   — training environments
  training/       — training loops, loggers, evaluation
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts
configs/          — hyperparameter configs
docs/             — architecture notes
checkpoints/      — saved model states (gitignored)
```
