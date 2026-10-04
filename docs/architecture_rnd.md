# World Model Architecture R&D

Working document for exploring architectural improvements to the world model.
Updated as experiments reveal what works and what doesn't.

## Current Problem (v1 Graph)

The world model stores 32 flat concept nodes. All nodes are peers — no hierarchy,
no structure, no typed relationships. The action network sees all nodes equally
and must learn from scratch which ones matter for each task.

This fails on math because:
- The network must COMPUTE answers, not RECOGNIZE patterns
- There's no way to store factual knowledge (7+3=10) that persists and compounds
- Nodes don't form meaningful subgraphs the action net can selectively activate
- No mechanism for the action net to "query" the world model for specific info

## Vision: Hierarchical Knowledge Graph

The world model should develop structured knowledge that the action network
can selectively pull from based on context.

### Concept Hierarchy (emergent, not hardcoded)

Through exposure to math problems, the world model should self-organize into
something resembling:

```
[math] ─── strength: high, stability: high
  ├── [addition] ─── activated by op_type==add
  │     ├── [small_sums] ─── 1+1=2, 2+3=5, etc. (consolidated)
  │     ├── [carry_patterns] ─── 7+8=15, 9+6=15, etc.
  │     └── [identity] ─── x+0=x
  ├── [subtraction]
  │     ├── [complements] ─── 10-3=7, 10-7=3
  │     └── [negative_results] ─── when op2 > op1
  └── [multiplication]
        ├── [times_tables] ─── compressed lookup
        └── [scaling_patterns] ─── x*2 ≈ x+x
```

The key insight: individual fact nodes (7+3=10) may exist early in training,
but over time should CONSOLIDATE into pattern nodes (small sums cluster,
carry patterns cluster) that represent compressed knowledge.

### How the Action Network Uses This

Current: action net sees flat 2176-dim vector, must learn everything from position.

Goal: action net ACTIVATES relevant subgraphs based on input context.

```
Input: "7 + 3 = ?" with options [10, 8, 13, 5, 12]
  ↓
Input activates [math] → [addition] → [small_sums]
  ↓
Action net receives AMPLIFIED signal from relevant nodes,
DAMPENED signal from irrelevant nodes (multiplication facts, spatial concepts)
  ↓
Triangulation: multiple activated nodes all point toward "10"
  ↓
Action net maps that convergent signal to option index 0
```

### Architectural Ideas to Explore

#### 1. Input-Gated Attention
Instead of the action net seeing all nodes equally, the INPUT determines which
nodes get amplified. The observation is used as a query against node content,
and only high-similarity nodes pass their full content through.

```python
# Pseudocode
query = encode(observation)
relevance = cosine_similarity(query, all_nodes)  # which nodes match this input?
gated_output = node_content * softmax(relevance * temperature)
# Action net sees gated_output — relevant nodes are loud, others are quiet
```

This means the action net on a math problem mainly sees math-related nodes,
while on a dodge problem it mainly sees spatial nodes. The world model does
the RETRIEVAL; the action net does the DECISION.

#### 2. Hierarchical Node Structure
Allow nodes to have parent-child relationships. When a parent activates,
its children are primed. When children consistently co-activate, they
strengthen their shared parent.

Could implement as: each node has a `parent_idx` field. Edge types include
"is_child_of" in addition to "co_activates_with". The graph traversal
during observe() follows parent→child links to prime related nodes.

#### 3. Fact Encoding and Consolidation
For domains like math, the world model needs to store FACTS, not just
pattern vectors. A fact is a structured relationship: (operand, operation, operand, result).

Early training: many specific fact nodes (7+3=10, 8+2=10, 5+5=10)
Later training: consolidation into pattern nodes ("things that sum to 10")
This mirrors how human memory works — episodic → semantic.

Consolidation triggers:
- N nodes with high mutual similarity → merge into one + metadata
- Node with very high fire_count → promote to "stable knowledge"
- Node with low fire_count + low recency → candidate for recycling

#### 4. Multi-Scale Memory
- Fast memory: last few observations (current working context)
- Medium memory: recently active nodes (this episode's context)
- Slow memory: stable nodes (persistent knowledge across episodes)

The action net should see all three scales with different weights.
Fast memory answers "what's happening now?"
Slow memory answers "what do I know about situations like this?"

#### 5. Predictive Nodes
Some nodes should predict WHAT COMES NEXT rather than encoding what IS.
When a prediction matches reality, that node gains confidence.
When it doesn't, the prediction error drives learning.

For math: a predictive node might learn "when I see addition of small numbers,
the answer is usually between op1 and op1+20" — this narrows the search space
for the action net.

## World Model Maintenance / Cleanup

### Node Lifecycle
1. BIRTH: competitive allocation creates node from novel input
2. GROWTH: repeated activation refines content, builds edges
3. MATURITY: high stability, many edges, frequently useful
4. CONSOLIDATION: similar mature nodes merge (compress knowledge)
5. DECAY: unused nodes gradually lose activation priority
6. RECYCLING: dead nodes reallocated to new patterns

### Maintenance Operations (run periodically, not every step)
- **Merge**: two nodes with cosine_sim > 0.9 and both stable → combine
  content (average), sum fire counts, union edges
- **Split**: one node with high fire_count but low stability (encodes
  too many different things) → split into 2 specialized nodes
- **Prune edges**: edges with strength < threshold and low cofire → remove
- **Rebalance**: if utilization is skewed (few nodes doing all the work),
  redistribute by splitting overloaded nodes

### Confidence / Relevance / Persistence Metadata
Each node should track:
- **Confidence**: how consistently this node's activation correlates with
  positive outcomes (reward). High confidence = reliable knowledge.
- **Relevance**: how often this node is part of the top-K activated set.
  Computed as exponential moving average of activation frequency.
- **Persistence**: how long this node has existed without major content
  changes. High persistence = settled, foundational knowledge.
- **Utility**: does activating this node correlate with better action net
  performance? Track reward-weighted activation history.

## Experiments to Run

### Immediate
- [ ] Add input-gated attention to v1 graph (idea #1 above)
- [ ] Test on math with improved observation encoding
- [ ] Build text prediction sim to test sequential pattern storage
- [ ] Compare node utilization patterns across domains

### Medium-term
- [ ] Implement node consolidation (merge similar stable nodes)
- [ ] Add hierarchical edges (parent-child relationships)
- [ ] Test cross-domain transfer with gated attention
- [ ] Build a "world model inspector" visualization

### Long-term
- [ ] Predictive nodes with error-driven learning
- [ ] Multi-scale memory (fast/medium/slow)
- [ ] Autonomous maintenance system
- [ ] Architecture search: compare flat vs hierarchical vs predictive

## Simulation Gaps

### Text Prediction (not yet built)
The agent sees a sequence of characters/tokens and must predict the next one.
Tests: sequential pattern storage, language-like structure learning,
long-range dependencies.

Would stress-test:
- Working memory (recent token context)
- Node specialization (letter bigrams, common words, syntax patterns)
- Hierarchical structure (characters → words → phrases)

### Multi-Step Reasoning (not yet built)
Present a chain of logical steps. Agent must follow the chain to reach
a conclusion. Tests whether the world model can store and traverse
inference paths.
