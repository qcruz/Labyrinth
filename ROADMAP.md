# Labyrinth — Project Operations

A dual-architecture system for continual learning: a **World Model** (knowledge store) paired with an **Action Network** (decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks.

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

Three WM implementations exist for comparison:
- **v0** (Attention): concept slots + relation matrix + working memory (896d)
- **v1** (Hebbian Graph): self-organizing 32-node graph (2176d)
- **v2** (Token Graph): unbounded co-occurrence graph (73d compact, 80d multi-hop) — **current focus**

---

## Priority 1 — Model Insight (In-Sight)

The core identity of this project: develop the AN's meta-knowledge of its own WM.

### Insight Benchmarks (baseline established, all at random 20%)
- **Context Recall** (18%): Teach facts during episode, query immediately. Tests WM as conversational memory.
- **Topic Continuation** (23%): Pick on-topic response from context clusters. Tests topical coherence.
- **Confidence Calibration** (21%): Mix answerable/unanswerable questions, learn to say "unknown". Tests self-knowledge.

### Next Steps
- Build training data that gives these benchmarks signal (topic-context teaching sets, confidence-differentiated examples)
- Improve WM retrieval so these environments get non-zero triangulation
- **Gap detection env**: "Which of these questions can you answer?" — AN picks questions where WM has coverage
- **Directed learning env**: AN chooses what to learn next from a menu of options, evaluated on downstream task improvement

### AN → WM Write (Insight Loop)
The long-term goal: extend AN action space so it can write sequences to the WM.
- Additive only — AN can deepen/expand WM, never delete
- AN spends "attention" on internal sequences that strengthen areas it finds useful
- Evaluate impact of self-directed attention ("insight") on downstream accuracy
- Internal chain of thought: AN generates reasoning sequences into WM before answering

---

## Priority 2 — Conversational Ability (Incremental)

Build toward conversation through measurable sub-skills, not a monolithic chat interface.

### Sub-Skills to Develop
- **Multi-turn context**: Retain and use information across multiple exchanges
- **Response generation**: Pick coherent next tokens given growing context (TextGenerationEnv: 34% with interleaving)
- **Topic tracking**: Maintain and shift topics coherently
- **Fact integration**: Weave WM knowledge into responses

### Format Generalization
Current bottleneck: WM triangulation is position-locked. AN can't access knowledge when query format differs from teaching format.
- Analogy (19%), Sequence completion (20%) fail despite WM having the knowledge
- Position-invariant retrieval added but AN doesn't learn to use it in 500 episodes
- Need: improve attention processing to extract relevant info regardless of format
- Explore: transformer head, learned query reformulation, or multi-format teaching

### Toward Interactive Chat
- NOT ready yet — build incrementally through benchmarks first
- When insight + context recall + topic continuation all reach B grade (60%+), prototype a REPL
- Chat interface feeds both sides: user messages → WM, AN responses → WM

---

## Priority 3 — Retrieval and Attention

### Position-Invariant Retrieval (in progress)
Added pairwise unpositioned scoring + neighbor overlap + automatic fallback.
- No regression on positional domains (math 95%, facts 81%)
- Fallback signals are discriminative (Berlin=0.6 for analogy) but AN can't learn to use them yet
- Need: better integration into the compact state, or a different approach to format flexibility

### AN Architecture
- **Transformer head**: Attention over relevance vectors (treat each signal channel as a sequence element)
- **Learned query reformulation**: AN constructs its own WM query tokens from raw input
- **Confidence head**: Separate output for "how sure am I?" alongside action logits

### Multi-Hop Improvements
- AN-controlled pivoting: extend action space so AN selects which pivot to use
- Saturate arithmetic teaching for wider operand ranges (equivalence proof coverage)

---

## Priority 4 — Training Data and Teaching

### Conversational Teaching Sets
- Topic-context pairs for TopicContinuationEnv (built, needs scaling)
- Multi-turn dialogue patterns for context recall
- Text generation templates (built, 264 sequences — needs expansion)

### Existing Domain Optimization
- Math Tier 2+: algebraic identities, constraint satisfaction
- Curriculum ordering: does teaching order matter?
- Coverage metrics: auto-detect sparse WM regions

### Multi-Modal (paused)
- Image tokenization validated (69.2% MNIST)
- Audio/physics tokenization deferred until insight benchmarks improve
- Cross-domain transfer confirmed — can resume when ready

---

## Priority 5 — Architecture Evolution

### AN–WM Co-Evolution
Initial failure-driven loop validated (+18.1% vs random). Next:
- AN generates for WM (self-directed learning — ties into insight)
- Scale co-evolution across multiple domains simultaneously

### Experimental Protocol (continuous)
1. Pre-teach WM (no AN involvement)
2. Train AN on tasks using the pre-taught WM
3. Evaluate baseline accuracy
4. Expand WM with more data (no AN retraining)
5. Re-evaluate — improvement without retraining = architecture is working

---

## Priority 6 — Tooling and Scale

### Observability
- Dashboard for v2 token graph visualization
- Live triangulation display during evaluation
- Experiment logging (JSON) for reproducibility

### Performance
- Profile hot paths at scale
- Memory footprint tracking as WM grows
- Sequence index compression for older sequences

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples
- Multi-session training: save/load WM and AN across sessions

### Frontier Model Integration (long-term)
- Token graph as retrieval-augmented memory for LLMs
- Deterministic triangulation as factual consistency checker
- Architecture hybrid: co-occurrence graph augmenting attention's KV cache

---

## Current Results

### v2 Report Card (interleaved, seed 42, rich 89d state)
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
Previous (73d state): 76.3% B average. Rich state +13.4% across all domains.
Image classification: first multi-modal domain. 3x3 patch grid, 5 stroke-density bins, 5-digit MNIST.

### Multi-Hop Cross-Domain (seed 42)
```
Domain              Single-hop   Multi-hop    Delta
──────────────────────────────────────────────────────
TokenMath (d1)        31.2%       32.4%      +1.2%
FactsQA               59.0%       79.1%     +20.2%
TextPrediction         44.4%       44.8%      +0.4%
EquivProof (d2)        20.6%       21.1%      +0.5%
──────────────────────────────────────────────────────
No regressions. Multi-hop is safely additive.
```

### Cross-Domain Unified WM (seed 42, standard tier)
```
Domain       Baseline   Unified   Uni+AllExp   Delta(U)  Delta(UAE)
──────────────────────────────────────────────────────────────────
Math           62.9%     95.3%      66.5%      +32.4%     +3.5%
Facts          58.0%     81.1%      80.7%      +23.1%    +22.7%
Text           48.0%     49.5%      47.9%       +1.5%     -0.1%
Image          34.3%     34.8%      47.4%       +0.5%    +13.1%
──────────────────────────────────────────────────────────────────
AVERAGE        50.8%     65.2%      60.6%      +14.4%     +9.8%
```
Unified WM (374 nodes, 7400 edges) is strictly >= all baselines. No dilution.
Math 95.3% is the highest single-domain score ever achieved.

### Key Insights
- Positional sequence inverted index is the breakthrough data structure
- Interleaved training is essential — initial training alone plateaus at ~20%
- OOD/novel accuracy exceeds in-distribution — confirms generalization (96.5% OOD, 100% novel)
- **Unified WM provides strong positive transfer**: math +32.4%, facts +23.1% vs single-domain
- **No cross-domain dilution**: graph sizes additive, no interference on any domain
- **Cross-modal transfer**: all-domain expansion gives image +13.1%
- Co-evolution outperforms random expansion by +18.1% — targeted data beats bulk data
- Math needs 2000+ training eps and fresh expansion data (not just library reruns)
- WM triangulation is fundamentally single-hop — multi-hop extends it via pivot discovery
- Multi-hop state is safely additive: +20.2% FactsQA, no single-hop regressions
- Shuffled WM test passed: AN relies on triangulation (zero relevance → 20.3% collapse), NOT slot positions or embeddings
- Domain-general pivot discovery works: math (7+3→10), facts (France→Paris), text (cat→[verbs])
- Rich state (89d) broke 80% ceiling: +15.5% math, +20.8% text, all A grade (89.7% avg)
- Image tokenization works: 3x3 patch grid with stroke density produces 211 unique patterns, WM triangulation gives perfect signal, AN reaches 69.2% on 5-digit MNIST
- **Position-invariant fallback**: WM triangulation falls back to pairwise unpositioned scoring when positional matching fails. No regression on existing domains.
- **Format generalization gap**: Analogy (19%), Sequence (20%) fail despite WM having knowledge — query format doesn't match teaching format. Core architectural challenge for conversational ability.

### New Task Benchmarks (seed 42, unified WM)
```
Task              Cold   Interleaved   Grade
──────────────────────────────────────────────
Category          80.3%     80.8%        A     (positional match works)
TextGen           33.8%     34.5%        D     (autoregressive generation)
Analogy           18.9%     20.1%        F     (format mismatch)
Sequence          19.5%     18.5%        F     (format mismatch)
```

### Insight Benchmarks (seed 42, baseline — all at floor)
```
Benchmark                Accuracy   Grade
──────────────────────────────────────────
Context Recall            18.3%      F
Topic Continuation        23.1%      F
Confidence Calibration    21.0%      F
──────────────────────────────────────────
Random baseline: 20%
```
These establish the floor for tracking incremental progress toward
conversational ability and model self-knowledge.

---

## Current Environments
| Domain | Type | Status | WM |
|---|---|---|---|
| Token Math | Multiple choice | 95.3% (unified) | v2 |
| Facts QA | Relational triples | 81.1% (unified) | v2 |
| Text Prediction | Fill-in-the-blank | 49.5% | v2 |
| Image Classification | Patch tokens → digit | 47.4% (all-expand) | v2 |
| Category Membership | One-to-many lookup | 80.3% | v2 |
| Text Generation | Autoregressive | 34.5% | v2 |
| Analogy | Relational transfer | 20.1% | v2 |
| Sequence Completion | Ordinal chains | 18.5% | v2 |
| Context Recall | Episode memory | 18.3% | v2 |
| Topic Continuation | Topical coherence | 23.1% | v2 |
| Confidence Calibration | Self-knowledge | 21.0% | v2 |
| Equivalence Proof | Multi-hop reasoning | Built, needs coverage | v2 |

---

## Technical Stack
- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch
- **Repo:** github.com/qcruz/Labyrinth
