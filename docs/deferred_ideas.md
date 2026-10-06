# Deferred Ideas

Ideas considered but not currently implementing. Kept for reference.

---

### Role-Aware Edges (WM)
Edges would encode whether tokens co-occur as peers or in specific roles (operand vs result, modifier vs head noun). Options considered:
- Positional roles (first=subject, last=result) — brittle, only works for fixed-format sequences
- Relative position encoding — separate weights per distance
- Directional edges — forward (A→B) vs backward (B→A) with separate weights

**Why deferred:** The AN should learn to infer roles from the WM's existing positional structure, not have them baked into the graph. Adding role info to edges would duplicate what the positional inverted index already provides and reduce the AN's need to generalize.

---

### Hierarchical Tokens (WM)
Composite tokens representing recurring patterns ("7+3=10" as a single high-level token). Would enable compression and faster retrieval.

**Why deferred:** Premature optimization. The current flat token graph is working well. Hierarchical compression adds complexity without a clear bottleneck to solve yet.

---

### Confidence-Weighted Traversal (WM)
High-confidence nodes (many observations, stable edges) need fewer hops. Young nodes need more exploration.

**Why deferred:** Currently sketched but not implemented. No evidence that fixed hop count is limiting performance.

---

### Edge Decay Tuning (WM)
Current decay rates are arbitrary. Need experiments to find optimal decay that preserves important knowledge while pruning noise.

**Why deferred:** Not currently a bottleneck. Can revisit when scale testing reveals memory/performance issues.
