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
- **v2** (Token Graph): unbounded co-occurrence graph (73d compact)

---

## Priority 1 — Core Architecture Integrity

These are the foundation. Nothing else matters if these aren't right.

### World Model: No Filtering, Natural Weighting
The WM must not ignore or filter any part of its input. Every token observed goes into the graph. The triangulation signal must emerge from the graph structure itself — not from heuristics that mask out "unhelpful" tokens. If an input operand also appears as an answer option, the graph's edge weights and sequence patterns should naturally produce correct relative scoring. Current workaround (filtering input tokens from relevance scores) must be replaced with structural solutions:
- Edge weights that encode positional/role context (operand vs result)
- Sequence-aware co-occurrence that distinguishes "7 as operand" from "7 as result"
- Relevance normalization that doesn't require knowing which tokens are "inputs"

### Action Net: Generalization Over Memorization
The action net must demonstrate it is reasoning with the WM, not acting as a lookup table. Validation:
- **Held-out test sets**: Train on problems with operands 0-15, test on 16-25
- **Shuffled WM**: Permute node IDs or add noise to embeddings — accuracy should degrade gracefully, not collapse
- **Novel compositions**: If WM knows "7+3=10" and "10+5=15", can AN solve "7+8=?" by traversal?
- **Cross-domain transfer**: Does math pre-teaching help (or hurt) performance on pattern matching?

### Experimental Protocol
The 5-step validation remains the core loop:
1. Pre-teach WM (no AN involvement)
2. Train AN on tasks using the pre-taught WM
3. Evaluate baseline accuracy
4. Expand WM with more data (no AN retraining)
5. Re-evaluate — improvement without retraining = architecture is working

Interleaved training (alternate WM expansion and AN training) is the target workflow.

---

## Priority 2 — Multi-Domain Training

The system must work across fundamentally different domains. Each domain exercises different aspects of the WM-AN interface.

### Current Environments
| Domain | Type | Status | WM Version |
|---|---|---|---|
| Racing | Continuous control | Trained (v0, v1) | v0, v1 |
| Dodge | Reactive avoidance | Trained (v0, v1) | v0, v1 |
| Math Game | Multiple choice (tensor) | Trained (v0, v1) | v0, v1 |
| Token Math | Multiple choice (tokens) | Trained (v2) | v2 |
| Sequence Memory | Working memory recall | Built, untrained | v0, v1 |
| Navigation | Grid exploration | Built, untrained | v0, v1 |
| Pattern Match | Visual pattern ID | Built, untrained | v0, v1 |

### Planned Environments
- **Text prediction**: Given a partial sentence as tokens, predict the next token. Tests WM's language modeling capability. Uses weighted correctness scoring — same-category alternatives get partial reward (0.3), cross-category distractors get zero.
- **Self-adversarial games**: Two ANs competing (e.g., tag, territory control). Tests whether WM captures opponent modeling.
- **Image classification**: Tokenize image patches, pre-teach WM with labeled examples, train AN to classify. Tests multi-modal tokenization.
- **Physics sim**: Simple 2D physics (bouncing balls, pendulum). Tests whether WM captures dynamics from observation sequences.
- **Strategy/planning**: Multi-step puzzles where the AN must plan ahead using WM knowledge (e.g., Sokoban-style).

### Cross-Domain Experiments
- Pre-teach WM on math AND text, train AN on math only — does text knowledge help or hurt?
- Train AN on racing, swap in a math-trained WM — what happens?
- Build a single WM trained on ALL domains, train domain-specific ANs — measure transfer

---

## Priority 3 — Teaching Set Optimization

The world model is only as good as the data it's taught. This priority focuses on building, curating, and continuously generating optimal training data across domains.

### Starter Libraries
Pre-built data sets that give the WM a solid foundation before any AN training begins. Different tiers for different testing needs:
- **Minimal**: Small, curated sets for fast iteration and debugging (hundreds of sequences)
- **Standard**: Broad coverage for general training runs (thousands of sequences)
- **Comprehensive**: Deep coverage for scale testing and production use (tens of thousands+)

Each domain should have its own starter library with known coverage characteristics (e.g., "all addition/subtraction pairs 0-50" or "1000 most common English sentence patterns").

### Data Generators
Processes that continuously produce new training data for the WM:
- **Math generator (tiered complexity)**:
  - *Tier 1 — Arithmetic*: Addition, subtraction, multiplication, division with commutative/inverse representations (DONE)
  - *Tier 2 — Algebraic identities*: `a^2 - b^2 = (a+b)(a-b)`, `(a+b)^2 = a^2 + 2ab + b^2`, distributive property. Each instantiated with many concrete values.
  - *Tier 3 — Properties and constraints*: Even/odd rules, divisibility, primes, factors, multiples as relational triples.
  - *Tier 4 — Multi-step / adversarial*: Constraint satisfaction (`if x+3=10 then x=7`), equation solving (`solve 2x=14 answer 7`), near-miss adversarial equivalencies. The WM sees patterns across many instances; the AN learns to cross-apply.
  - Each tier builds on the previous — the same graph accumulates arithmetic, algebra, and properties. Over time the AN should cross-apply patterns from lower tiers to solve higher-tier problems.
- **Text/language generator**: Feed in articles, books, conversation transcripts. The WM should absorb vocabulary, grammar patterns, and factual associations.
- **Facts generator**: Geography, science, taxonomy, temporal relational triples (DONE)
- **Spatial/physics generator**: Tokenized descriptions of object interactions, trajectories, collisions — builds intuition about physical dynamics.
- **Game state generator**: Board positions, move sequences, outcome labels from strategy games.

### Crawlers
Automated pipelines that fetch real-world data and tokenize it for the WM:
- **News crawler**: Pull latest headlines/articles, tokenize, feed to WM. Tests whether the WM can absorb continuously changing information.
- **Knowledge base crawler**: Structured facts from wikis, databases — "Paris is_capital_of France", "water boils_at 100C".
- **Code crawler**: Tokenized source code patterns — function signatures, common idioms, error patterns.

### Teaching Strategy
- **Curriculum design**: Order matters. Start with simple, high-frequency patterns before introducing rare or complex ones. Measure how teaching order affects AN performance.
- **Redundancy vs novelty**: How many times should the WM see "7+3=10" before moving on? Find the sweet spot between reinforcing knowledge and wasting compute on already-strong edges.
- **Negative examples**: Does teaching "7+3≠11" alongside "7+3=10" help or hurt? Experiment with explicit counter-examples.
- **Coverage metrics**: Track what the WM knows and what gaps remain. A teaching set is "complete" for a domain when AN accuracy plateaus regardless of additional pre-teaching.

---

## Priority 4 — Architecture Evolution

### Action Net Improvements
- **Domain focus (open problem)**: AN needs a way to weight relevance scores vs embeddings based on context. Component attention and gating both regressed core math — any added parameters disrupt learning at current training scale. May need more training budget or a non-parametric approach.
- **Transformer architecture for text**: Replace or augment the MLP backbone with a small transformer for text prediction tasks. The WM provides token-level context; a transformer head can learn sequential attention patterns that MLPs cannot. Start with a small 2-layer transformer head alongside the existing MLP, switchable per task type.
- **Modular heads**: Shared backbone with swappable task heads. Train backbone on all domains, specialize heads per task.
- **Meta-learning**: AN learns to learn — adapts quickly to new WM structures without full retraining.

### AN–WM Co-Evolution
Post-training loop where the AN and WM improve each other iteratively:
- **AN tests WM**: AN performance on tasks reveals WM knowledge gaps. Semi-adversarial: the AN's failures point to what the WM should learn next.
- **AN generates for WM**: AN produces synthetic data (probabilistic, confidence-weighted, with enough randomness for novelty) that deepens the WM over time. A continual self-play loop.
- **Dual AN perspective**: The AN has two roles — (1) accurately mapping the WM and discovering meta-patterns for efficient compression, and (2) applying the WM to real tasks. These may warrant separate training signals or architectural separation.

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

### Report Card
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
- Benchmark: pre-teaching throughput (sequences/sec), training throughput (episodes/sec)
- Memory footprint tracking as WM grows (sequence index is the biggest concern at scale)

### WM Maintenance
- Edge pruning: remove weak, stale edges that add noise without signal
- Node equivalence: detect and merge tokens that always appear in identical contexts
- Sequence index compression: older sequences can be summarized rather than stored individually

### Scale Testing
- 10K, 100K, 1M pre-teaching examples — does accuracy keep improving?
- Graph size vs retrieval quality — is there a point of diminishing returns?
- Multi-session training: save/load WM and AN, continue training across sessions

### Frontier Model Integration
Periodic review of how this architecture could integrate into or augment existing frontier LLMs:
- **As external memory**: Could a token graph serve as a retrieval-augmented memory that an LLM queries during inference? The WM's triangulation could replace or supplement vector DB retrieval.
- **As a fine-tuning signal**: Could WM edge patterns inform which knowledge an LLM should reinforce or update, enabling targeted continual learning without catastrophic forgetting?
- **As a knowledge verifier**: The WM's deterministic triangulation could cross-check LLM outputs for factual consistency — if the WM's graph doesn't support a claim, flag it.
- **Architecture hybrid**: Could the token co-occurrence graph replace or augment attention's key-value cache with a persistent, growing knowledge structure?
- **Distillation target**: Train a small WM+AN system, then distill its retrieval strategies into a larger model's weights.

---

## Current Results

### v2 Token Graph — Addition (difficulty 1)
```
Phase                        Accuracy
──────────────────────────────────────
Random baseline              20.0%
Interleaved (5 rounds)       69.7%
OOD generalization           96.5%
Novel compositions          100.0%
```

### v2 Token Graph — Addition + Subtraction (difficulty 2)
```
Phase                        Accuracy
──────────────────────────────────────
Random baseline              20.0%
Interleaved (5 rounds)       81.8%
OOD generalization           98.0%
Novel compositions          100.0%
```

### Cross-Domain (math + text)
```
Condition                    Accuracy   vs Baseline
────────────────────────────────────────────────────
Math WM -> Math              20.2%      —
Math+Text WM -> Math         32.2%      +12.0%
Text WM -> Text              21.4%      —
Math+Text WM -> Text         21.3%      -0.1%
```

### v2 Report Card (1000 eps, interleaved, seed 42)
```
Domain                         Accuracy   Grade
────────────────────────────────────────────────
Facts QA                         80.4%      A
Text Prediction (Wiki)           80.0%      B
Math Addition                    29.4%      D
Math Add+Sub                     20.5%      F
────────────────────────────────────────────────
Average                          52.6%      C
```

### Co-Evolution (failure-driven WM expansion)
```
Condition                              Accuracy
────────────────────────────────────────────────
Baseline (no expansion)                  77.5%
Random expansion                         61.0%
Co-evolution (failure-driven)            79.1%
```

### Key Insights
- Positional sequence inverted index is the breakthrough data structure
- Interleaved training is essential — initial training alone plateaus at ~20%
- OOD/novel accuracy exceeds in-distribution — confirms generalization
- Cross-domain pre-teaching provides positive transfer without interference
- Corpus-mode text prediction: position-preserving context gives perfect triangulation
- Co-evolution outperforms random expansion by +18.1% — targeted data beats bulk data
- Text and facts domains reach 80%+ reliably; math is more variance-sensitive

---

## Technical Stack
- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch
- **Repo:** github.com/qcruz/Labyrinth
