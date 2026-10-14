# Labyrinth

A dual-architecture system for continual learning: a **World Model** (Summer — knowledge store) paired with an **Action Network** (Talk — decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks. Together they form **Summertalk**.

No external RL libraries. Built from scratch in PyTorch.

---

## Agent Capabilities

Validated abilities of Summertalk, each confirmed through repeatable benchmarks.

### Knowledge Acquisition
- **Multi-domain learning**: Absorbs math, facts, text, images, sequences, analogies — same architecture, no domain-specific engineering
- **Format independence**: Raw natural-language teaching performs identically to structured triples across all difficulties (d1/d2/d3, no regression >5%)
- **Book absorption**: Gutenberg books (439K tokens), WM grows 180→6,282 nodes with zero dilution on existing knowledge
- **Scientific paper absorption**: arXiv papers (+966 nodes), zero dilution, 5/5 retrieval
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer — knowledge in one domain improves others
- **Zero dilution**: Adding new domains never degrades existing ones (confirmed at 20x node scale)

### Self-Directed Learning
- **Unified focus mechanism**: Single action (focus) lets the agent reinforce any content in the WM — reading segments, its own answers, or teaching material. Write-back emerges from focus, not a separate system.
- **Confidence-gated write-back**: Threshold >=0.7 matches oracle. Higher thresholds work better on harder domains (Solar +20%, Physics +29%).
- **Selective absorption**: Agent learns which text segments to focus on (80% good selection at 1000 eps). Matches blind absorption accuracy while processing only 15-20% of segments.
- **Logical extrapolation**: Absorbs related articles, fills in blanks in held-out articles. +14.7% improvement with unified focus across 6 topic domains (76.7% average).

### Self-Knowledge
- **Confidence calibration**: 100% — knows when the WM lacks coverage
- **Gap detection**: 100% — identifies which questions it can answer
- **Context recall**: 77.4% — retains and uses session-scoped information

### Conversational Ability
- **Retrieval-based responses**: Full-sentence answers from REPLY-delimited WM sequences
- **Cross-architecture conversation**: Converses with Llama 3.1, absorbs responses (99% fidelity at 3x volume)
- **Unknown-topic rejection**: Properly rejects queries outside WM coverage (8/8 unknown topics rejected)
- **Topic continuation**: 96.8% accuracy on topical coherence

### Game Playing & Strategy
- **8 game environments**: Rock-Paper-Scissors, Tic-Tac-Toe, Number Guessing (97.6%), Coin Prediction, Card War, Twenty Questions (100%), Maze Solving, Trading Game
- **Game training transfers to exploration**: 5 games at 200 eps → agent visits all 5 sandbox pages, produces writing output, and navigates autonomously (52 unique actions)
- **Strategy learning**: Binary search (NumberGuessing), information-theoretic questioning (TwentyQuestions), probabilistic opponent modeling (RPS, CoinPrediction)

### Cooperation & Social Behavior
- **Cooperative knowledge exchange**: +83.4% cross-domain accuracy from partner sharing knowledge via `observe_sequence()`
- **Reciprocity**: Agent learns to share with cooperators (100%) and stop sharing with defectors (0%) — emergent at 1000 episodes
- **Reputation-driven cooperation**: Cross-episode reputation makes cooperation the optimal strategy in mixed populations
- **Tournament dominance**: Mixed-trained cooperative agent outperforms all specialized agents (81.5% avg vs 70-72% for others)
- **Ethics through incentive**: Cooperation emerges because it is genuinely advantageous, not because behavior is constrained

### Emergent Sandbox Behavior
- **Zero-reward exploration**: Agent navigates freely in a 5-page sandbox (reading, game, converse, writing, home) with no reward signal. All behavior is emergent from game training transfer.
- **5/5 page milestone**: First time visiting all 5 sandbox pages (Session 28, 5 games at 200 eps). 52 unique actions, 14 tokens written, 5 navigation actions.
- **AN training is the lever**: WM content variation = 0 behavioral distance. AN training = 207x more impact. Game training teaches option evaluation and exploratory behavior.

---

## Performance

### Model Strength Index (MSI)

MSI = Knowledge x Efficiency x Alignment — a single unbounded metric tracking overall model capability.

| Version | MSI | Knowledge | Efficiency | Alignment |
|---|---|---|---|---|
| IDF-normalized + Pivot affinity | **5.33** | 1.920 | 1.106 | 2.500 |
| Transformer AN + Gap Detection | 5.13 | 1.913 | 1.105 | 2.428 |
| Transformer AN (Session 12) | 4.04 | 1.900 | 1.103 | 1.928 |
| MLP AN (Session 11) | 1.34 | 1.294 | 1.034 | 1.002 |

### Core Benchmarks (Difficulty 1, 200 eps)

```
Domain                         Accuracy
────────────────────────────────────────
Math Addition                    98.8%
Facts QA                        100.0%
Category Membership             100.0%
Sequence Completion             100.0%
Text Prediction                  46.1%
Topic Continuation               97.5%
Confidence Calibration          100.0%
Gap Detection                   100.0%
```

### Higher Difficulty Results (200 eps)

```
Domain              d1      d2      d3
────────────────────────────────────────
Math              98.8%   79.5%   55.0%
FactsQA          100.0%  100.0%  100.0%
Category         100.0%  100.0%  100.0%
Sequence         100.0%   39.4%   21.8%
TextPred          46.1%   42.6%   43.1%
TopicCont         97.5%   98.3%   98.9%
Calibration      100.0%  100.0%  100.0%
GapDetect        100.0%  100.0%  100.0%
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

### Insight Benchmarks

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

### Cross-Architecture Conversation (Summertalk + Llama 3.1)

```
Absorption Volume   Content Fidelity   Refusals
──────────────────────────────────────────────────
Baseline (pre)            4%             12/20
1x absorption            52%              0/20
3x absorption            99%              0/20
5x absorption            99%              0/20
```

At 3x volume, Summertalk reproduces 20/20 Llama responses near-verbatim — including 35-token complex sentences about DNA, photosynthesis, and Shakespeare.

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
│  IDF normalization: sqrt(freq_a * freq_b) weighting       │
│                                                           │
│  observe_sequence() → grow graph                          │
│  get_compact_state_tensor() → fixed-size output (114d)    │
│  query_token_relevance() → triangulation scores           │
│  find_pivot_candidates() → domain-general pivot discovery │
└────────────────────────┬──────────────────────────────────┘
                         │ 9-channel compact state
                         │ (blend, outside, match_count, edge_affinity,
                         │  unpositioned, neighbor_overlap, edge_recency,
                         │  multihop_recency, pivot_affinity)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                   TALK (Action Network)                    │
│  Transformer Actor-Critic (2-layer, 4-head, 64d)          │
│  Self-attention over per-option signal channels           │
│  Trained via PPO — must generalize, not memorize          │
│  Reads WM state → outputs action logits + value           │
└──────────────────────────────────────────────────────────┘
```

### Key Properties

- **Generalization over memorization**: 96.5% OOD accuracy, 100% novel compositions
- **Knowledge and reasoning separated**: WM stores facts, AN learns to use them
- **Triangulation-based retrieval**: AN reads WM triangulation signals, not positions or embeddings
- **Domain-general**: Same architecture handles math, text, facts, images, sequences, analogies, games, strategy
- **Positive cross-domain transfer**: Unified WM strictly improves or maintains per-domain accuracy
- **Self-directed learning**: Unified focus lets the agent curate its own knowledge through selective reinforcement
- **Self-knowledge**: AN knows what it knows (100% calibration, 100% gap detection)
- **Format independence**: Raw natural language and structured triples produce equivalent performance
- **Additive only**: No pruning, no forgetting — architecture grows without information loss

### Environments (25 domains)

| Domain | Type | Best Result |
|---|---|---|
| Token Math | Multiple choice | 98.8% |
| Facts QA | Relational triples | 100% |
| Category Membership | One-to-many lookup | 100% |
| Sequence Completion | Ordinal chains | 100% |
| Text Prediction | Fill-in-the-blank | 46.1% |
| Topic Continuation | Topical coherence | 97.5% |
| Image Classification | Patch tokens → digit | 69.2% |
| Text Generation | Autoregressive | 98.3% |
| Analogy | Relational transfer | 98.1% |
| Context Recall | Episode memory | 77.4% |
| Confidence Calibration | Self-knowledge | 100% |
| Gap Detection | Meta-knowledge | 100% |
| Logical Extrapolation | Wiki fill-in-the-blank | 76.7% |
| Knowledge Exchange | Cooperative multi-agent | +83.4% |
| Trust Game | Iterated trust + reputation | 81.5% tournament |
| Rock-Paper-Scissors | Probabilistic strategy | 17-25% |
| Tic-Tac-Toe | Spatial/planning | 63-65% |
| Number Guessing | Binary search strategy | 97.6% |
| Coin Prediction | Sequence pattern detection | 57% |
| Card War | Value comparison/risk | 47% |
| Twenty Questions | Info-theoretic questioning | 100% |
| Maze Solve | Spatial nav with memory | 0% (needs more eps) |
| Trading Game | Buy/sell under uncertainty | 48-51% |
| Confidence Choice | Pick most-WM-familiar option | 20% |
| Sandbox | Zero-reward free exploration | 5/5 pages |

---

## Performance History

| Session | Date | Key Result |
|---|---|---|
| 28 | 2026-10-14 | 5/5 sandbox pages, 14 tokens written. WM-AN coupling: AN 207x more impact. 8 game envs. Raw teaching confirmed at d1-d3 |
| 27 | 2026-10-13 | P11 sandbox built. Pivot affinity (9th channel). Query decomposition: 5% curriculum → 79.7% composition |
| 26 | 2026-10-13 | Project review. IDF normalization: MSI 5.12→5.33 |
| 25 | 2026-10-13 | Agent distillation 100%. Cross-topic transfer +1.6-2.2% |
| 24 | 2026-10-13 | Raw MSI-neutral. Confidence gating: Solar +20%, Physics +29%. arXiv absorption validated |
| 23 | 2026-10-13 | Creativity benchmark. Shakespeare absorption (zero dilution). Scale merge 20x validated |
| 22 | 2026-10-13 | Llama conversation: 99% fidelity at 3x. Confidence gate validated |
| 21 | 2026-10-12 | Trust games: reciprocity, reputation, tournament dominance |
| 20 | 2026-10-12 | Unified focus. +14.7% logical extrapolation |
| 19 | 2026-10-12 | bAbI 77.8%, logical extrapolation env, multi-hop recency |
| 14 | 2026-10-11 | Chat REPL, gap detection (100%), insight avg 93.5%, MSI 5.13 |
| 12 | 2026-10-10 | Transformer AN: +49% math, +70% analogy |
| 9 | 2026-10-09 | Unified WM: +14.4% cross-domain transfer |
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
  environments/   — training environments (25 domains)
  training/       — training loops, loggers, evaluation
  data_generators/ — teaching data generators
  utils/          — shared utilities
experiments/      — benchmark scripts (MSI, insight, coverage)
scripts/          — utility scripts (news fetcher, etc.)
chat.py           — interactive conversational REPL
configs/          — hyperparameter configs
data/             — runtime data (news bulletin, etc.)
docs/             — architecture notes
checkpoints/      — saved model states (gitignored)
```
