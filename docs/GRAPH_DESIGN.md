# Graph-Only Model — Design Notes

**Updated 25 December 2026**

## What it is

A byte-level compression model. Every byte the agent observes flows through
a directed graph. Recurring byte patterns form compound nodes (chunks).
Chunks that co-occur form association edges. Over time the graph builds a
hierarchy: bytes → bigrams → longer chunks → cross-chunk associations.

The graph is simultaneously the world model and the action selector. There
is no separate neural network — selection emerges from activation dynamics.

## Core loop

```
read prompt bytes → activate nodes → select (control or byte) → fire → repeat
```

Each `activate()` call ticks the clock, decays all activations, creates edges
from recent sources to the new node, and updates forward potential.

`select()` scores every registered node and picks the winner. The score
combines five normalized [0,1] signals:

```
score = forward * (1 + backward) - activation + inverse_freq + noise
```

- **Forward**: edge-count potential. How many incoming edges have sources
  whose current activation matches the edge's learned center. Normalized
  via `1 - exp(-active_count / avg_active_count)`.
- **Backward**: pull from downstream unvisited nodes. Controls that gate
  access to old, unexplored territory get stronger pull.
- **Activation**: decaying trace (set to 1.0 on fire, decays per tick).
  Penalizes recently-fired nodes.
- **Inverse frequency**: `1 / (1 + fire_freq)` where fire_freq is a
  decaying counter (+1 per fire, decays 0.99^gap). Penalizes nodes that
  fire frequently, boosts rare ones.
- **Noise**: uniform [0.01, 1.0]. Sole exploration mechanism. Can
  occasionally beat any signal, giving cold nodes a chance.

## Compression dynamics

1. **Byte pairs**: when two bytes co-occur during external input, a bigram
   node is created (e.g., `th`, `he`). These are the first compression step.

2. **Chunk growth**: during sleep, edges with weight >= threshold between
   adjacent chunks/bytes form new, longer chunks. `th` + `e` → `the`.

3. **Edge formation**: every `activate()` creates edges from recent sources
   to the current node, with lag = clock difference. Edges store the
   source's activation level as `activation_center`.

4. **Edge reinforcement**: edges have `connection_strength` (_EC) that
   increments when the edge correctly predicts the next activation
   (confirmed prediction via cross-tick pending dict).

5. **Activation-center matching**: an edge is "active" only when the
   source's current activation matches the edge's learned center within
   ±1% relative tolerance. This means edges fire precisely when the
   temporal pattern they learned recurs.

## Trimming — connection-strength-based retention

The goal: reliable recurring patterns should be reinforced and never trimmed.
Longer pattern chunks occur less frequently but encode more structure. A
node's value is measured by its connection strength — how often it has
actually predicted its connections correctly.

### Node trimming (sleep)

Nodes are eligible for removal if they are learned (not raw bytes/controls)
and not referenced by live associations. The trimming criterion should
prioritize keeping nodes that:

- Have high total connection strength (sum of _EC across all edges)
- Have high average connection strength (total _EC / edge count)
- Are highly connected (many edges = many contexts where they participate)

Current: sorted by `use[i]` (activation count). This should evolve toward
connection-strength-weighted retention: `total_EC + edge_count * bonus`.

### Edge trimming (sleep)

Each source node loses its weakest edges (bottom sleep_trim% per cycle).
Edge strength = `_EW + _EC` (co-occurrence weight + confirmed predictions).
Stale edges that never fire naturally fall to the bottom and get trimmed.

Edges that survive trimming are the ones that consistently predict
correctly — they are the compression model's learned temporal patterns.

## Novelty search agent

The agent operates as a novelty search agent. It randomly tests controls
until consistent patterns emerge that move it toward discovering new node
and byte combinations:

1. **Exploration via noise**: every node gets random noise [0.01, 1.0] each
   tick. This occasionally selects cold controls, producing novel outputs.

2. **New patterns form new nodes**: when novel byte sequences appear in
   output, they form edges. Recurring sequences exceed the formation
   threshold and create new chunk nodes.

3. **New nodes form new connections**: chunk nodes participate in edges
   with their context. These edges accumulate connection strength when
   they predict correctly.

4. **Connection strength prevents trimming**: well-connected nodes with
   high _EC survive sleep trimming. The compression model retains what
   works and discards what doesn't.

5. **Activation potential drives recall**: when a learned pattern recurs
   in input, the edges activate (source activation matches learned center),
   generating forward potential on the destination. This scores the
   appropriate control tokens higher, causing the learned sequence of
   actions to replay.

## What success looks like

- Early: random control firing, occasional accidental correct submissions
- Mid: forward signal develops on controls that follow common byte patterns.
  The same control sequences fire reliably after similar inputs.
- Late: the agent learns multi-step workflows (read → decompose → isolate
  target → append → submit) as reinforced edge chains. New questions
  activate the same workflow via matching activation centers.

## Current status (Dec 2026)

- 20 active controls, organized in 4 groups (Broad, Sequence, Byte, Buffer)
- Scoring: `fwd * (1 + backward) - act + inv_freq + noise`
- Edge fields: [weight, activation_center, connection_strength, edge_activation]
- Sleep trims bottom 1.5% of nodes by use count, bottom 1.5% of edges per
  source by weight+cs. Fanout cap per source node.
- Activation-center matching at 1% relative tolerance
- Inverse frequency via decaying fire counter (0.99^gap decay)
- 42% attempt accuracy observed on pool questions (early run)
