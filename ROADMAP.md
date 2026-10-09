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
- **v2** (Token Graph): unbounded co-occurrence graph (73d compact) — **current focus**

---

## Priority 1 — Core Architecture Integrity

### Multi-Hop WM Traversal
**Key finding**: WM triangulation is single-hop co-occurrence lookup — it cannot chain reasoning. For equivalence proofs like `7 + 3 = 2 * ?`, the answer must appear in a teaching sequence alongside the exact context tokens at matching positions. Even 20K proof sequences only produced 4/20 problems with any triangulation signal. Multi-hop traversal (AN makes multiple WM queries, chaining results) is required for reasoning tasks. Three approaches:
1. **Multi-hop traversal** (recommended): AN queries WM iteratively, each hop's result becomes next query's context
2. **Computation-aware WM**: WM learns to evaluate expressions internally
3. **Massive systematic coverage**: Generate every possible proof combination (brute force, doesn't scale)

### Experimental Protocol (continuous)
The 5-step validation remains the core loop. Run on each new domain/feature:
1. Pre-teach WM (no AN involvement)
2. Train AN on tasks using the pre-taught WM
3. Evaluate baseline accuracy
4. Expand WM with more data (no AN retraining)
5. Re-evaluate — improvement without retraining = architecture is working

Interleaved training (alternate WM expansion and AN training) is the target workflow.

---

## Priority 2 — Multi-Domain Training

### Current Environments
| Domain | Type | Status | WM Version |
|---|---|---|---|
| Racing | Continuous control | Trained | v0, v1 |
| Dodge | Reactive avoidance | Trained | v0, v1 |
| Math Game | Multiple choice (tensor) | Trained | v0, v1 |
| Token Math | Multiple choice (tokens) | Trained | v2 |
| Text Prediction | Fill-in-the-blank (corpus) | Trained (80%) | v2 |
| Facts QA | Relational triples | Trained (80.4%) | v2 |
| Sequence Memory | Working memory recall | Built, untrained | v0, v1 |
| Navigation | Grid exploration | Built, untrained | v0, v1 |
| Equivalence Proof | Multi-hop reasoning | Built, blocked on multi-hop | v2 |
| Pattern Match | Visual pattern ID | Built, untrained | v0, v1 |

### Planned Environments
- **Self-adversarial games**: Two ANs competing (e.g., tag, territory control). Tests whether WM captures opponent modeling.
- **Image classification**: Tokenize image patches, pre-teach WM with labeled examples, train AN to classify. Tests multi-modal tokenization.
- **Physics sim**: Simple 2D physics (bouncing balls, pendulum). Tests whether WM captures dynamics from observation sequences.
- **Strategy/planning**: Multi-step puzzles where the AN must plan ahead using WM knowledge (e.g., Sokoban-style).

### Cross-Domain Experiments
- Train AN on racing, swap in a math-trained WM — what happens?
- Build a single WM trained on ALL domains, train domain-specific ANs — measure transfer
- Address cross-domain dilution: small domains lose signal when combined with larger ones. Need balanced representation or curriculum ordering.

---

## Priority 3 — Teaching Set Optimization

### Data Generators — Next Tiers
- **Math generator Tier 2 — Algebraic identities**: `a^2 - b^2 = (a+b)(a-b)`, `(a+b)^2 = a^2 + 2ab + b^2`, distributive property. Each instantiated with many concrete values.
- **Math generator Tier 3 — Properties and constraints**: Even/odd rules, divisibility, primes, factors, multiples as relational triples.
- **Math generator Tier 4 — Multi-step / adversarial**: Constraint satisfaction (`if x+3=10 then x=7`), equation solving (`solve 2x=14 answer 7`), near-miss adversarial equivalencies.
- **Spatial/physics generator**: Tokenized descriptions of object interactions, trajectories, collisions.
- **Game state generator**: Board positions, move sequences, outcome labels from strategy games.

### Crawlers
- **News crawler**: Pull latest headlines/articles, tokenize, feed to WM. Tests continuously changing information.
- **Code crawler**: Tokenized source code patterns — function signatures, common idioms, error patterns.

### Teaching Strategy
- **Curriculum design**: Measure how teaching order affects AN performance.
- **Redundancy vs novelty**: Find the sweet spot between reinforcing knowledge and wasting compute.
- **Negative examples**: Does teaching "7+3≠11" alongside "7+3=10" help or hurt?
- **Coverage metrics**: Track what the WM knows and what gaps remain.

---

## Priority 4 — Architecture Evolution

### Action Net Improvements
- **Domain focus (open problem)**: AN needs a way to weight relevance scores vs embeddings based on context. Component attention and gating both regressed core math — any added parameters disrupt learning at current training scale. May need more training budget or a non-parametric approach.
- **Transformer architecture for text**: Replace or augment the MLP backbone with a small transformer for text prediction tasks. Start with a small 2-layer transformer head alongside the existing MLP, switchable per task type.
- **Modular heads**: Shared backbone with swappable task heads. Train backbone on all domains, specialize heads per task.
- **Meta-learning**: AN learns to learn — adapts quickly to new WM structures without full retraining.

### AN–WM Co-Evolution — Next Steps
Initial failure-driven loop built and validated (79.1% vs 77.5% baseline). Remaining work:
- **AN generates for WM**: AN produces synthetic data (probabilistic, confidence-weighted, with enough randomness for novelty) that deepens the WM over time. A continual self-play loop.
- **Dual AN perspective**: The AN has two roles — (1) accurately mapping the WM and discovering meta-patterns for efficient compression, and (2) applying the WM to real tasks. These may warrant separate training signals or architectural separation.
- **Scale co-evolution**: Test with more rounds, larger corpora, multiple domains simultaneously.

### Hybrid Traversal
Learned traversal with reasonable defaults:
- High-confidence, highly-developed nodes: small number of hops
- Young, sparsely-connected nodes: more hops for exploration
- The AN learns to adjust traversal depth based on task demands

---

## Priority 5 — Tooling and Observability

### Dashboard Evolution
- Integrate v2 (Token Graph) into the pygame dashboard alongside v0 and v1
- Graph visualization: render the token graph with node sizes by frequency, edge widths by weight
- Live triangulation display: show which WM nodes activate for each input and how they connect to options

### Report Card (continuous)
- Automated cross-architecture comparison (v0 vs v1 vs v2 on same tasks)
- Generalization metrics (not just accuracy — held-out accuracy, transfer scores)
- Training efficiency: episodes to threshold performance per architecture

### Experiment Logging
- Structured experiment logs (JSON) for reproducibility
- Comparison plots across runs (accuracy curves, WM growth, training efficiency)

---

## Priority 6 — Scale and Robustness

### Performance
- Profile and optimize hot paths (edge lookups, sequence intersection, embedding updates)
- Memory footprint tracking as WM grows (sequence index is the biggest concern at scale)

### WM Maintenance
- Edge pruning: remove weak, stale edges that add noise without signal
- Node equivalence: detect and merge tokens that always appear in identical contexts
- Sequence index compression: older sequences can be summarized rather than stored individually

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples — does accuracy keep improving?
- Graph size vs retrieval quality — is there a point of diminishing returns?
- Multi-session training: save/load WM and AN, continue training across sessions

### Frontier Model Integration
Periodic review of how this architecture could integrate into or augment existing frontier LLMs:
- **As external memory**: Token graph as retrieval-augmented memory, triangulation replacing vector DB retrieval
- **As a fine-tuning signal**: WM edge patterns inform which knowledge to reinforce/update
- **As a knowledge verifier**: Deterministic triangulation cross-checks LLM outputs for factual consistency
- **Architecture hybrid**: Token co-occurrence graph replacing or augmenting attention's key-value cache
- **Distillation target**: Train small WM+AN, distill retrieval strategies into larger model

---

## Current Results

### v2 Report Card (interleaved, seed 42)
```
Domain                         Accuracy   Grade
────────────────────────────────────────────────
Math Add+Sub                     77.2%      B
Facts QA                         79.6%      B
Text Prediction (Wiki)           78.3%      B
Math Addition                    70.1%      B
────────────────────────────────────────────────
Average                          76.3%      B
```

### Key Insights
- Positional sequence inverted index is the breakthrough data structure
- Interleaved training is essential — initial training alone plateaus at ~20%
- OOD/novel accuracy exceeds in-distribution — confirms generalization (96.5% OOD, 100% novel)
- Cross-domain pre-teaching provides positive transfer without interference
- Corpus-mode text prediction: position-preserving context gives perfect triangulation
- Co-evolution outperforms random expansion by +18.1% — targeted data beats bulk data
- Math needs 2000+ training eps and fresh expansion data (not just library reruns)
- All four domains now at B grade (70-80%) with proper training budget
- WM triangulation is fundamentally single-hop — multi-hop reasoning requires architectural extension
- Equivalence chains don't help basic math but don't hurt when interleaved (-0.8% vs baseline)
- Shuffled WM test passed: AN relies on triangulation (zero relevance → 20.3% collapse), NOT slot positions (shuffle → 69.4%) or embeddings (randomize → 69.5%)

---

## Technical Stack
- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch
- **Repo:** github.com/qcruz/Labyrinth
