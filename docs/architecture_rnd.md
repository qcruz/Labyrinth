# World Model Architecture R&D

Working document for exploring architectural improvements to the world model.
Updated as experiments reveal what works and what doesn't.

## Core Architecture Vision (v2 — Token Graph)

### The World Model is a Dictionary

The world model is a co-occurrence graph over discrete tokens. Every unique
token ever observed gets a permanent node. The only thing that changes over
time is connection weights between nodes.

A fully pre-taught world model converges toward a fixed structure: all
possible tokens as nodes, with edge weights reflecting how often and how
closely tokens appear together. It is NOT a neural network that processes
information — it is a knowledge store that the action network reads from.

```
Pre-teaching: "7 + 3 = 10", "7 + 5 = 12", "3 + 3 = 6", ...

After many examples, the graph contains:
  '7' ←→ '+' (strong: often adjacent)
  '7' ←→ '3' (moderate: often in same expression)
  '+' ←→ '=' (strong: always 2 apart in addition)
  '7' ←→ '10' (moderate: 7+3=10)
  '7' ←→ '12' (moderate: 7+5=12)
  '7' ←→ '14' (strong: 7+7=14, 7*2=14)
  '7' ←→ 'seven' (strong: same contexts)
  '7' ←→ 'VII' (strong: same contexts)
```

### The Action Network is the Brain

The action network learns to navigate the world model graph to solve tasks.
It doesn't see the entire graph — it starts from input tokens, follows
connections, pulls data, and assembles answers.

Training process:
1. Action net receives input tokens (e.g., '7', '+', '3')
2. These tokens map to specific world model node IDs (stable, permanent)
3. Action net selects which connected nodes to pull from
4. If pulling from a node helps solve the task → reinforce that path
5. If it doesn't help → don't reinforce, try different nodes
6. Over time, the action net builds reliable retrieval strategies

Key property: node IDs are stable. If the action net learns that node 1255
('+') is useful for addition problems, that reference stays valid even as
the world model grows. New nodes added later are reachable through existing
connections, so the action net gains access to new knowledge automatically.

### The Experimental Protocol

This is how we validate the architecture:

1. **Pre-teach world model**: Feed it token sequences (math examples,
   text, etc.). No action net involvement. The graph builds up.
2. **Train action net**: Train it to use the pre-taught world model to
   solve tasks. Measure accuracy on a test set.
3. **Expand world model**: Feed MORE token sequences to the world model.
   Do NOT retrain the action net.
4. **Re-test action net**: Run the same action net on the same test set.
   If accuracy IMPROVES, the architecture is working — the action net
   can benefit from world model knowledge it wasn't trained on.
5. **Interleaved training**: Alternate between world model updates and
   action net training. The action net learns to adapt to an evolving
   world model. Frequent world model updates with continued action net
   training is the target workflow.

### How the Action Net Uses the Graph

The action net performs graph traversal, not a fixed forward pass.

```
Input: "7 + 3 = ?" with options [10, 8, 13, 5, 12]

Step 1: Input tokens activate their nodes
  '7' → node 42
  '+' → node 1255
  '3' → node 18

Step 2: Action net follows connections from activated nodes
  node 42 ('7') has strong edges to: node 1255 ('+'), node 85 ('='),
    node 55 ('10'), node 60 ('12'), node 70 ('14'), ...
  node 1255 ('+') has strong edges to: node 85 ('='), all number nodes
  node 18 ('3') has strong edges to: node 55 ('10'), node 33 ('6'), ...

Step 3: Triangulation — nodes reachable from BOTH '7' and '3' via '+'
  node 55 ('10') is strongly connected to both '7' and '3' in addition context
  This signal is stronger than node 60 ('12') which connects to '7' but not '3'

Step 4: Action net maps the retrieved token '10' to the matching option index
  Options [10, 8, 13, 5, 12] → '10' matches index 0 → output action 0
```

The action net learns this traversal strategy through PPO. It doesn't need
to understand math — it needs to learn that following strong mutual
connections from input tokens leads to correct answers.

### World Model Implementation

```python
class TokenGraphWorldModel:
    # Vocabulary: token_string → node_id (grows unbounded)
    vocab: dict[str, int]

    # Node data (indexed by node_id)
    node_embedding: Tensor  # fixed-dim embedding per token
    node_frequency: Tensor  # total observation count
    node_recency: Tensor    # last observed timestamp

    # Edges (sparse)
    edge_weight: dict[(int,int), float]  # co-occurrence strength
    edge_distance: dict[(int,int), float]  # avg sequence distance

    def observe_sequence(self, tokens: list[str]):
        """Feed a sequence of tokens. Build/strengthen nodes and edges."""
        for i, token in enumerate(tokens):
            node_id = self.get_or_create(token)
            self.node_frequency[node_id] += 1
            self.node_recency[node_id] = self.timestamp

            # Connect to nearby tokens in the sequence
            for j in range(max(0, i - window), min(len(tokens), i + window)):
                if i != j:
                    other_id = self.get_or_create(tokens[j])
                    distance = abs(i - j)
                    weight = 1.0 / distance  # closer = stronger
                    self.strengthen_edge(node_id, other_id, weight)

    def get_subgraph(self, token_ids: list[int], hops: int = 2) -> Tensor:
        """Retrieve the local subgraph around the given tokens.
        Returns a fixed-size tensor the action net can read."""
        activated = set(token_ids)
        # Spread activation: follow top edges for N hops
        for _ in range(hops):
            for node in list(activated):
                neighbors = self.top_k_neighbors(node, k=8)
                activated.update(neighbors)
        # Flatten activated subgraph to fixed-size tensor
        return self.flatten_subgraph(activated, max_nodes=K)
```

### Fixed Output Size with Growing Graph

The graph grows unbounded, but the action net needs fixed input size.
Solution: the state tensor is always a fixed-size WINDOW into the graph.

For each input, we:
1. Look up input token node IDs
2. Spread activation outward N hops, collecting the top-K most relevant nodes
3. Flatten those K nodes' embeddings + their mutual edge weights + metadata
4. This produces a fixed-size tensor regardless of total graph size

The action net's learned weights reference specific POSITIONS in this window
(e.g., "the node at position 3 in the activated subgraph"), but the world
model determines WHICH nodes fill those positions based on the input.

## Previous Architectures (for comparison)

### v0 — Attention (baseline)
16 concept slots (nn.Parameters) + relation matrix + working memory.
Self-attention over concept slots. Trained via backprop.
Output: 896 dims. Concept similarity: 1.000 (no specialization).

### v1 — Hebbian Graph
32 concept nodes with Hebbian learning + competitive allocation.
No backprop through the graph, only the input encoder.
Output: 2176 dims. Concept similarity: 0.01-0.04 (good specialization).

### v2 — Token Graph (current)
Unbounded token nodes with co-occurrence edges.
No backprop, no parameters. Pure data structure.
Output: fixed window into activated subgraph.

## World Model Maintenance

### Edge Decay and Normalization
- Edges that haven't been reinforced recently decay slowly
- Total edge weight per node is normalized to prevent hubs from dominating
- Very weak edges get pruned periodically to save memory

### Node Equivalence Discovery
Over time, tokens appearing in identical contexts should merge or link:
- '7' and 'seven' always neighbor the same tokens → strong mutual edge
- This emerges naturally from co-occurrence, no explicit rule needed
- The action net treats them as interchangeable because their neighborhoods match

### Confidence Metadata
Each node tracks:
- **Frequency**: total times observed (higher = more established)
- **Recency**: when last observed (for decay)
- **Connectivity**: number of edges (isolated nodes are unreliable)
- **Stability**: how much edge weights have changed recently

## Experiment Results

### v2 Proof of Concept — Addition (2024-10-04)

**Run 1**: Random pre-teaching, input-token filtering
```
Phase                        Accuracy   Notes
─────────────────────────────────────────────────────────
Random baseline              20.0%      5 options
After 1000 ep training       51.9%      AN learned triangulation signal
After WM expansion           51.9%      No degradation (WM growth is safe)
Interleaved (10 rounds)      54.2%      +2.3% from evolving WM + training
```

**Run 2**: Standard teaching set (multi-representation), no filtering,
structural position-aware relevance, entropy_coeff=0.05
```
Phase                        Accuracy   Notes
─────────────────────────────────────────────────────────
Random baseline              20.0%      5 options
After 1000 ep training       20.8%      Slow initial learning (noisier signal)
After WM expansion           18.4%      Slight disruption from graph growth
Interleaved (5 rounds)       69.7%      +48.9% — breakthrough with evolving WM
```

**Generalization test (Run 2, after interleaved training)**:
```
Category                    Before     After      Delta
─────────────────────────────────────────────────────────
In-distribution (0-10)      18.5%      70.0%     +51.5%
Out-of-distribution (15-30) 20.5%      96.5%     +76.0%
Novel compositions          18.5%     100.0%     +81.5%
```

Key findings:
- **The AN generalizes, not memorizes**: OOD accuracy (96.5%) and novel
  compositions (100%) EXCEED in-distribution accuracy (70%). The AN is
  reading the WM's knowledge, not replaying trained examples.
- **Multi-representation teaching is critical**: The standard teaching set
  (inverses, commutativity, equivalences) produces far better results than
  random examples. Same fact in multiple forms strengthens WM edges.
- **No-filter structural relevance works**: Position-aware sequence matching
  naturally handles the "operand as answer" edge case without any heuristic
  filtering. Correct answers score ~0.85-1.0, operands ~0.2, wrong ~0.0.
- **Interleaved training is the key workflow**: Initial training plateau
  breaks through once WM expansion and AN training alternate.
- **WM expansion is safe**: Doubling the graph (76→140 nodes) doesn't
  degrade performance.
- **Interleaved training improves performance**: Alternating WM expansion and
  AN training pushes accuracy above the initial training plateau.

Critical implementation detail: The compact state tensor (73 dims) with
per-option triangulation scores is essential. The full state tensor (6400+
dims) provides too little signal-to-noise for the AN to learn from.

### Multi-Operation Math — Addition + Subtraction (2026-10-04)

**Difficulty 2**: Standard teaching set, 1000 training episodes, 5 interleaved rounds
```
Phase                        Accuracy   Notes
─────────────────────────────────────────────────────────
Random baseline              20.0%      5 options
After 1000 ep training       20.3%      No learning without interleaving
After WM expansion           18.8%      -1.5% (noise, not regression)
Interleaved (5 rounds)       81.8%      +61.5% — breakthrough confirmed
```

**Generalization test (after interleaved training)**:
```
Category                    Before     After      Delta
─────────────────────────────────────────────────────────
In-distribution (0-10)      20.0%      64.5%     +44.5%
Out-of-distribution (15-30) 21.0%      98.0%     +77.0%
Novel compositions          24.0%     100.0%     +76.0%
```

Key finding: The same pattern from addition-only holds for multi-operation
math. Interleaved training is essential, and OOD/novel accuracy exceeds
in-distribution — confirming generalization, not memorization.

### Cross-Domain Experiment (2026-10-04)

Tests whether pre-teaching on multiple domains helps, hurts, or is neutral.
300 training episodes per condition, interleaved data within each.

```
Condition                                  Accuracy
────────────────────────────────────────────────────
[A] Math WM → Math task (baseline)           20.2%
[B] Text WM → Text task (baseline)           21.4%
[C] Math+Text WM → Math task                 32.2%
[D] Math+Text WM → Text task                 21.3%
────────────────────────────────────────────────────
Cross-domain effect on math: +12.0%
Cross-domain effect on text: -0.1%
```

Key findings:
- **Positive transfer detected**: Math+Text WM improved math accuracy by
  +12% over math-only WM. The text domain adds structural richness (177
  nodes vs 76) that helps AN traversal strategies.
- **No interference**: Text performance was unchanged by adding math data.
  Domains coexist without competing.
- **Graph size matters**: Combined graph (177 nodes, 5391 edges) vs
  math-only (76 nodes, 1622 edges). More structure = better signal.
- Note: This was without full interleaved training protocol — results would
  likely improve significantly with it.

### 3-Domain Cross-Domain — Math + Text + Facts (2026-10-04)

Added factual knowledge (geography, science, taxonomy, temporal) as third domain.
300 training episodes per condition, interleaved data within each.

```
Condition                                  Accuracy   vs Baseline
─────────────────────────────────────────────────────────────────
[A] Math WM → Math task (baseline)           20.4%      —
[B] Text WM → Text task (baseline)           21.5%      —
[E] Facts WM → Facts task (baseline)         61.8%      —
[C] All-domain WM → Math task                34.1%     +13.7%
[D] All-domain WM → Text task                17.6%      -3.9%
[F] All-domain WM → Facts task               41.4%     -20.4%
```

Key findings:
- **Facts domain learns fast**: 61.8% baseline — relational triples
  (entity-relation-entity) are a clean triangulation signal.
- **Math still benefits from cross-domain**: +13.7%, consistent across runs.
- **Small domains get diluted**: Facts had only 331 sequences vs 5660 from
  math+text. Combined graph drowned out the facts signal (-20.4%).
- **Proportional representation matters**: Teaching sets need balanced
  domain sizes or the minority domain suffers interference.

### Lessons Learned

1. **Pairwise co-occurrence is insufficient** for capturing multi-token
   relationships. Raw edge weights can't distinguish "7+3=10" from "7+5=12"
   because both create similar pairwise connections.

2. **Positional sequence index is the key data structure**. By tracking which
   sequences each (token, position) pair appears in, we can intersect to find
   sequences matching a full input pattern. This gives near-perfect retrieval.

3. **Input operand contamination (solved)**: When an answer option is also an
   input token, it trivially matches all context sequences. Solved with
   structural position-aware relevance (`0.8 * precision_outside + 0.2 *
   precision_any`) — no filtering needed. The positional inverted index
   naturally scores correct answers higher than operand coincidences.

4. **PMI normalization failed** because edge weights and frequencies operate on
   different scales. The simpler approach of sequence intersection + precision
   scoring works much better.

5. **Cross-domain dilution is an open problem**. Small domains (facts: 331 seqs)
   lose accuracy when combined with larger domains (math+text: 5660 seqs).
   The triangulation signal itself stays perfect — the regression comes from
   embedding components of the compact state tensor shifting geometry when
   trained on more data. Attempted fixes that all regressed core math:
   - Component attention (Q/K over semantic splits): too many parameters,
     AN couldn't learn within training budget
   - Component gating (sigmoid gates per split): even lightweight gates
     disrupted the gradient landscape enough to prevent interleaved breakthrough
   - L2 normalization of embeddings: destroyed magnitude information the AN
     relies on for learning
   The embedding magnitudes carry signal. Future approaches should either
   make the AN more sample-efficient or address this at the data level
   (more facts data, balanced batching, or curriculum ordering).

## Experiments to Run

### Immediate (v2 proof of concept)
- [x] Build TokenGraphWorldModel
- [x] Build token-native math environment (character-level: "7+3=10")
- [x] Pre-teach world model with arithmetic examples
- [x] Train action net, measure accuracy
- [x] Expand world model, re-test action net (the key experiment)
- [x] Interleaved training (frequent WM updates + AN training)
- [x] Build text prediction environment
- [x] Test with subtraction and multiplication (multi-operation pre-teaching)

### Medium-term
- [x] Cross-domain pre-teaching (math + text + facts)
- [x] Handle operand-as-answer edge case — solved with structural position-aware relevance
- [x] Text prediction environment (corpus-mode, fill-in-the-blank)
- [x] Facts QA environment (relational triples)
- [x] AN–WM co-evolution loop (failure-driven WM expansion)
- [x] Report card v2 support (multi-domain eval)
- [x] read_only eval optimization (3.1x speedup)
- [ ] Scale testing (10K, 100K, 1M token pre-teaching examples)
- [ ] Compare v0 vs v1 vs v2 on same tasks

### Long-term
- [ ] World model inspector (visualize the token graph)
- [ ] Autonomous maintenance (edge pruning, node equivalence)
- [ ] Multi-modal tokens (spatial observations tokenized alongside text)
- [ ] Meta-learning: action net learns to learn from new world model structure
- [ ] Image tokenization (patch quantization → WM → AN classifies)
- [ ] Audio tokenization (spectrogram patches or phoneme sequences)
- [ ] Transformer AN head for sequential tasks
- [ ] Richer WM state representation (positional breakdown, confidence weighting)
- [ ] LLM integration: token graph as RAG replacement or fact-checking layer

## Multi-Hop Traversal (2026-10-09)

### Architecture
Multi-hop reasoning chains through intermediate values using the WM's own
knowledge graph. Domain-agnostic pivot discovery finds intermediate tokens
without requiring task-specific logic.

```
Problem: 7 + 3 = 2 * ?

Hop 0: Positional triangulation
  Context [7, +, 3] → find_pivot_candidates() → "10" (score 0.67)
  WM finds sequences where 7 is at pos 0, + at pos 1, 3 at pos 2
  Token "10" appears at pos 4 in those sequences → candidate pivot

Hop 1: Unpositioned filter with pivot
  Filter [2, *, 10] → query_with_pivot() → scores options
  WM finds sequences containing ALL of {2, *, 10}
  Token "5" appears in those sequences → answer candidate

State tensor: [embeddings(64) + meta(4) + hop0_relevance(5) + hop1_relevance(5) + hop_meta(2)] = 80d
```

### Key Methods
- `find_pivot_candidates(context, k)`: Uses activated nodes + neighbor expansion
  to find tokens most associated with context at non-context positions.
  Domain-general: math (7+3→10), facts (France has_capital→Paris),
  text (the cat→[verbs]).
- `query_with_pivot(filter_tokens, options)`: Unpositioned sequence intersection.
  Finds sequences containing ALL filter tokens, scores options by frequency.
- `get_multi_hop_compact_state_tensor(options, hop_contexts, max_hops)`:
  Assembles multi-hop state. Hop 0 uses positional triangulation, hop 1+
  uses pivot-filtered queries. Pivot selected automatically from WM knowledge.

### Cross-Domain Results
```
Domain              Single-hop   Multi-hop    Delta
──────────────────────────────────────────────────────
TokenMath (d1)        31.2%       32.4%      +1.2%   (no regression)
FactsQA               59.0%       79.1%     +20.2%   (major improvement)
TextPrediction         44.4%       44.8%      +0.4%   (no regression)
EquivProof (d2)        20.6%       21.1%      +0.5%   (blocked by coverage)
```

### Lessons
1. **Multi-hop is safely additive**: No single-hop domain regressed. The extra
   state dimensions (hop 1 relevance + hop metadata) carry signal for domains
   that benefit and are ~zero for domains that don't.
2. **FactsQA benefits unexpectedly**: Even without explicit multi-hop contexts,
   the richer state (pivot candidates, hop 1 scores) gives the AN more signal
   for relational fact retrieval.
3. **Coverage is the bottleneck, not architecture**: Equivalence proofs stay at
   random because hop 0 can't reliably find the intermediate value for large
   operand ranges. The pivot mechanism works when it has signal.
4. **WM-derived pivots > answer-option pivots**: Using `find_pivot_candidates`
   (which searches the WM's own knowledge) finds the correct intermediate even
   when it's not among the answer options.

## Shuffled WM Test (2026-10-09)

Validates that the AN reads WM structure, not memorized positions.

```
Perturbation                   Accuracy    Delta     Verdict
──────────────────────────────────────────────────────────────
Baseline (no perturbation)      69.2%      +0.0%     ─
Shuffle slots                   69.4%      +0.1%     RESILIENT
Embedding noise (0.3)           69.1%      -0.1%     RESILIENT
Embedding noise (1.0)           59.5%      -9.8%     MILD DROP
Zero relevance                  20.3%     -49.0%     COLLAPSED
Random embeddings               69.5%      +0.3%     RESILIENT
Shuffle + noise (0.3)           68.4%      -0.8%     RESILIENT
```

**Diagnosis**: AN primarily relies on triangulation (relevance scores). Zeroing
relevance collapses to random (20.3%), while shuffling slots, randomizing
embeddings, or adding noise barely affects performance. This is the intended
behavior — the AN reads the WM's knowledge signal, not slot positions or
embedding patterns.
