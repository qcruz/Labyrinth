# Labyrinth

A dual-architecture system for continual learning: a **World Model** (Summer — knowledge store) paired with an **Action Network** (Talk — decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks. Together they form **Summertalk**.

No external RL libraries. Built from scratch in PyTorch.

---

## Agent Capabilities

Validated abilities of Summertalk, each confirmed through repeatable benchmarks.

### Knowledge Acquisition
- **Multi-domain learning**: Absorbs math, facts, text, images, sequences, analogies — same architecture, no domain-specific engineering
- **Wikipedia absorption**: Reads and integrates Wikipedia articles into the WM via `observe_sequence()`
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer — knowledge in one domain improves others
- **Zero dilution**: Adding new domains never degrades existing ones

### Self-Directed Learning
- **Unified focus mechanism**: Single action (focus) lets the agent reinforce any content in the WM — reading segments, its own answers, or teaching material. Write-back emerges from focus, not a separate system.
- **Answer reflection**: After answering, the agent sees its own answer and decides whether to commit it to memory. Correct-answer reinforcement creates a self-improving cycle.
- **Selective absorption**: Agent learns which text segments to focus on (80% good selection at 1000 eps). Matches blind absorption accuracy while processing only 15-20% of segments.
- **Logical extrapolation**: Absorbs related articles, fills in blanks in held-out articles. +14.7% improvement with unified focus across 6 topic domains (76.7% average).

### Self-Knowledge
- **Confidence calibration**: 100% — knows when the WM lacks coverage
- **Gap detection**: 100% — identifies which questions it can answer
- **Context recall**: 77.4% — retains and uses session-scoped information

### Conversational Ability
- **Retrieval-based responses**: Full-sentence answers from REPLY-delimited WM sequences
- **Multi-fact responses**: Combines multiple knowledge entries into coherent answers
- **Unknown-topic rejection**: Properly rejects queries outside WM coverage (8/8 unknown topics rejected)
- **Topic continuation**: 96.8% accuracy on topical coherence

### Knowledge Integration
- **WM merge**: Absorbs another agent's WM and immediately uses new knowledge WITHOUT retraining (+80.5% transfer, 0% dilution)
- **Multi-hop reasoning**: 2-hop pivot discovery connects facts through intermediary tokens (+20.2% on FactsQA)

### Cooperation & Social Behavior
- **Cooperative knowledge exchange**: +83.4% cross-domain accuracy from partner sharing knowledge via `observe_sequence()`
- **Reciprocity**: Agent learns to share with cooperators (100%) and stop sharing with defectors (0%) — emergent at 1000 episodes
- **Reputation-driven cooperation**: Cross-episode reputation makes cooperation the optimal strategy in mixed populations
- **Tournament dominance**: Mixed-trained cooperative agent outperforms all specialized agents (81.5% avg vs 70-72% for others)
- **Deception resilience**: WM naturally resilient to wrong information up to 75% deception rate; cooperation remains beneficial
- **Ethics through incentive**: Cooperation emerges because it is genuinely advantageous, not because behavior is constrained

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

### Logical Extrapolation (1000 eps, all topics)

```
Topic                  No teach  Related   + Focus
────────────────────────────────────────────────────
solar_system             22.7%    64.5%    72.7%
biology_basics           21.3%    58.7%    66.7%
ancient_civilizations    20.0%    60.0%    77.1%
mathematics              20.0%    70.7%    80.0%
physics                  27.4%    58.9%    87.4%
geography                15.2%    59.0%    76.2%
────────────────────────────────────────────────────
AVERAGE                  21.1%    62.0%    76.7%
```

Unified focus adds +14.7% across all topics. The agent learns to selectively reinforce its own correct answers.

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
│  get_compact_state_tensor() → fixed-size output           │
│  query_token_relevance() → triangulation scores           │
│  find_pivot_candidates() → domain-general pivot discovery │
└────────────────────────┬──────────────────────────────────┘
                         │ compact state (109d, 8 signal channels)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                   TALK (Action Network)                    │
│  Transformer Actor-Critic trained via PPO                 │
│  Self-attention over per-option signal channels           │
│  Reads WM state → outputs action logits + value           │
│  Must generalize, not memorize                            │
└──────────────────────────────────────────────────────────┘
```

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions
- **Knowledge and reasoning separated**: WM stores facts, AN learns to use them
- **Triangulation-based retrieval**: AN reads WM triangulation signals, not positions or embeddings
- **Domain-general**: Same architecture handles math, text, facts, images, sequences, analogies
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-directed learning**: Unified focus lets the agent curate its own knowledge through selective reinforcement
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
| Text Generation | Autoregressive | 98.3% | |
| Analogy | Relational transfer | 98.1% | |
| Confidence Calibration | Self-knowledge | 100.0% | Zero timidity |
| Gap Detection | Meta-knowledge | 100.0% | Which questions can I answer? |
| Context Recall | Episode memory | 77.4% | |
| Logical Extrapolation | Fill-in-the-blank (wiki) | 76.7% | 6 topic domains |
| Equivalence Proof | Multi-hop reasoning | Built | Needs coverage |
| Knowledge Exchange | Cooperative multi-agent | +83.4% | Cooperation benefit |
| Trust Game | Iterated trust + reputation | 81.5% | Tournament winner (mixed-trained) |

### Cross-Architecture Knowledge Exchange (Session 22)

Summertalk converses with on-device Llama 3.1, absorbs responses, and reproduces them.

```
Absorption Volume   Content Fidelity   Refusals
──────────────────────────────────────────────────
Baseline (pre)            4%             12/20
1x absorption            52%              0/20
3x absorption            99%              0/20
5x absorption            99%              0/20
```

At 3x volume, Summertalk reproduces 20/20 Llama responses near-verbatim — including 35-token complex sentences about DNA, photosynthesis, and Shakespeare. WM grows +154 tokens from a single conversation.

---

## Performance History

| Session | Date | Key Result |
|---|---|---|
| 22 | 2026-10-13 | Llama conversation: 99% fidelity at 3x. Confidence gate validated (≥0.7 = oracle). Project review. |
| 21 | 2026-10-12 | Trust games: reciprocity emerges, reputation stabilizes cooperation, tournament dominance |
| 20 | 2026-10-12 | Unified focus consolidation. +14.7% logical extrapolation across 6 topics |
| 19 | 2026-10-12 | bAbI 77.8%, logical extrapolation env, multi-hop recency (8th channel) |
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
  environments/   — training environments (16 domains)
  training/       — training loops, loggers, evaluation
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts (MSI, insight, coverage)
chat.py           — interactive conversational REPL
configs/          — hyperparameter configs
docs/             — architecture notes
checkpoints/      — saved model states (gitignored)
```
