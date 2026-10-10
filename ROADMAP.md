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

## Priority 1 — Breaking the 80% Ceiling

### Richer WM State Representation
Current compact state is 73d (or 80d multi-hop): 2×32d embeddings + 4d meta + 5d relevance. The AN plateau at ~80% suggests the state doesn't carry enough signal. Explore:
- **Positional relevance breakdown**: Instead of a single score per option, include per-position match counts (where in matching sequences does the option appear?)
- **Confidence-weighted relevance**: Weight scores by how many matching sequences exist (high-match-count scores are more reliable)
- **Neighbor structure features**: For each option, include how many WM neighbors it shares with the context tokens (structural similarity beyond co-occurrence)
- **Edge weight statistics**: Min/max/mean edge weights between context and option tokens

### AN Architecture — Transformer Head
Replace or augment the MLP backbone with a small transformer for sequential/text tasks:
- 2-layer transformer head alongside existing MLP, switchable per task type
- Attention over the multi-hop relevance vectors (treat each hop's scores as a sequence element)
- Could also attend over WM-derived pivot candidates as a set
- Start with shared backbone + modular heads, compare against pure MLP

### Multi-Hop Coverage Gap
Multi-hop architecture works (FactsQA +20.2%) but equivalence proofs still at random. Root cause: sparse WM coverage for hop 0 at wider operand ranges. Solutions:
- Saturate arithmetic teaching for the operand range the env actually uses
- Validate multi-hop on difficulty 1 where hop 0 triangulation already works (~70%)
- AN-controlled pivoting: extend action space so AN selects which pivot to use instead of automatic argmax

### Experimental Protocol (continuous)
The 5-step validation remains the core loop. Run on each new domain/feature:
1. Pre-teach WM (no AN involvement)
2. Train AN on tasks using the pre-taught WM
3. Evaluate baseline accuracy
4. Expand WM with more data (no AN retraining)
5. Re-evaluate — improvement without retraining = architecture is working

Interleaved training (alternate WM expansion and AN training) is the target workflow.

---

## Priority 2 — Multi-Modal Tokenization

### Image Tokenization — DONE (69.2%)
MNIST tokenized with 3x3 patch grid, stroke density binning (5 levels, threshold=30). 10-token sequences: `[r0c0:bin, ..., r2c2:bin, digit:label]`. WM triangulation produces perfect signal. AN reaches 69.2% on 5-digit classification (random=20%) after interleaved training.
- **Next**: Push to higher accuracy with comprehensive tier, more interleaved rounds, or richer tokenization (edge directions, multi-scale)
- **Next**: Difficulty 2 (all 10 digits), cross-domain test with image+math+facts in same WM
- **Next**: CIFAR-10 or other datasets — test whether the same tokenization approach generalizes

### Audio Tokenization
Tokenize audio for speech/sound recognition:
- **Spectrogram patches**: Divide mel spectrogram into time-frequency tiles, quantize to tokens
- **Phoneme sequences**: Use existing phoneme recognizer to produce token sequences, teach WM word-phoneme associations
- **Start simple**: Spoken digit recognition (10 classes, small vocab)

### Spatial/Physics Tokenization
Tokenize continuous observations from physics/spatial environments:
- **Binned state tokens**: `pos_x:3.2 → pos_x:3`, `vel_y:-1.7 → vel_y:-2` — coarse discretization
- **Event tokens**: `collision:ball_wall`, `bounce:floor`, `launch:angle_45`
- **Sequence**: `[pos_x:3, pos_y:5, vel_x:1, vel_y:0, event:bounce, pos_x:4, pos_y:4, vel_y:-1]`
- **Test**: Can the WM learn physics dynamics from observation sequences? Can the AN predict next state?

---

## Priority 3 — Multi-Domain Training

### Current Environments
| Domain | Type | Status | WM Version |
|---|---|---|---|
| Racing | Continuous control | Trained | v0, v1 |
| Dodge | Reactive avoidance | Trained | v0, v1 |
| Math Game | Multiple choice (tensor) | Trained | v0, v1 |
| Token Math | Multiple choice (tokens) | Trained (77%) | v2 |
| Text Prediction | Fill-in-the-blank (corpus) | Trained (78%) | v2 |
| Facts QA | Relational triples | Trained (79%) | v2 |
| Image Classification | Patch tokens → digit (5-choice) | Trained (69%) | v2 |
| Equivalence Proof | Multi-hop reasoning | Built, needs coverage | v2 |
| Sequence Memory | Working memory recall | Built, untrained | v0, v1 |
| Navigation | Grid exploration | Built, untrained | v0, v1 |
| Pattern Match | Visual pattern ID | Built, untrained | v0, v1 |

### Planned Environments
- **Self-adversarial games**: Two ANs competing (tag, territory control). Tests opponent modeling.
- **Physics sim**: Bouncing balls, pendulum. Tests whether WM captures dynamics.
- **Strategy/planning**: Multi-step puzzles (Sokoban-style). Tests planning with WM knowledge.

### Cross-Domain Experiments — VALIDATED
Unified WM (math+facts+text+image) tested. Results:
- Math +32.4%, Facts +23.1%, Text +1.5%, Image +0.5% vs single-domain baselines
- No dilution: graph sizes additive (374 unified vs ~396 sum of singles)
- All-domain expansion gives image +13.1% (cross-modal transfer)

Remaining:
- Investigate WHY math/facts benefit so much (shared token overlap? structural similarity?)
- Test with difficulty 2+ across domains in unified WM
- Curriculum ordering: does teaching order matter (math-first vs facts-first vs shuffled)?
- Scale: comprehensive tier unified WM — does the advantage grow with data?

---

## Priority 4 — Teaching Set Optimization

### Data Generators — Next Tiers
- **Math Tier 2 — Algebraic identities**: `a^2 - b^2 = (a+b)(a-b)`, distributive property. Concrete instantiations.
- **Math Tier 3 — Properties and constraints**: Even/odd, divisibility, primes, factors as relational triples.
- **Math Tier 4 — Multi-step**: Constraint satisfaction (`if x+3=10 then x=7`), equation solving.
- **Spatial/physics generator**: Tokenized object interactions, trajectories, collisions.
- **Game state generator**: Board positions, move sequences, outcome labels.

### Crawlers
- **News crawler**: Live headlines/articles → tokens → WM. Tests continuously changing information.
- **Code crawler**: Source code patterns — function signatures, idioms, error patterns.

### Teaching Strategy
- **Curriculum design**: Measure how teaching order affects AN performance.
- **Negative examples**: Does teaching "7+3≠11" alongside "7+3=10" help or hurt?
- **Coverage metrics**: Track what the WM knows and what gaps remain. Auto-detect sparse regions.

---

## Priority 5 — Architecture Evolution

### AN–WM Co-Evolution — Next Steps
Initial failure-driven loop validated (79.1% vs 61.0% random). Remaining:
- **AN generates for WM**: AN produces synthetic data (confidence-weighted) to deepen WM. Continual self-play.
- **Scale co-evolution**: More rounds, larger corpora, multiple domains simultaneously.

### Hybrid Traversal
Learned traversal depth:
- High-confidence nodes: fewer hops
- Sparse/young nodes: more hops for exploration
- AN learns to adjust depth based on task demands

### Meta-Learning
AN learns to learn — adapts quickly to new WM structures without full retraining.

---

## Priority 6 — Tooling and Observability

### Dashboard Evolution
- Integrate v2 (Token Graph) into the pygame dashboard alongside v0 and v1
- Graph visualization: node sizes by frequency, edge widths by weight
- Live triangulation display: which WM nodes activate and how they connect to options
- Multi-hop visualization: show pivot candidates and hop chain

### Report Card (continuous)
- Automated cross-architecture comparison (v0 vs v1 vs v2 on same tasks)
- Generalization metrics (held-out accuracy, transfer scores)
- Training efficiency: episodes to threshold per architecture

### Experiment Logging
- Structured experiment logs (JSON) for reproducibility
- Comparison plots across runs

---

## Priority 7 — Scale and Robustness

### Performance
- Profile and optimize hot paths (edge lookups, sequence intersection, embedding updates)
- Memory footprint tracking as WM grows (sequence index is the biggest concern)
- Benchmark `find_pivot_candidates` and `query_with_pivot` at scale

### WM Maintenance
- Edge pruning: remove weak, stale edges
- Node equivalence: detect and merge tokens with identical contexts
- Sequence index compression: summarize older sequences

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples — does accuracy keep improving?
- Graph size vs retrieval quality — diminishing returns point?
- Multi-session training: save/load WM and AN, continue across sessions

### Frontier Model Integration
- **As external memory**: Token graph as retrieval-augmented memory for LLMs, triangulation replacing vector DB retrieval
- **As knowledge verifier**: Deterministic triangulation cross-checks LLM outputs for factual consistency
- **Architecture hybrid**: Token co-occurrence graph replacing or augmenting attention's KV cache
- **Distillation target**: Train small WM+AN, distill retrieval strategies into larger model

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

---

## Technical Stack
- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch
- **Repo:** github.com/qcruz/Labyrinth
