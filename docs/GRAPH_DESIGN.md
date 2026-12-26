# Graph-Only Model — Design Notes

**Updated 26 December 2026**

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

The graph scores registered nodes. Only raw bytes and the 20 active
controls compete for selection. The graph clips the deterministic score at
zero and divides it by the maximum before adding exploration noise.

```
score = normalize(forward * (1 + backward) - activation + inverse_freq) + noise
```

- **Forward**: edge-count potential. How many incoming edges have sources
  whose current activation matches the edge's learned center. Normalized
  via `1 - exp(-reliability_weighted_support / avg_active_count)`.
- **Backward**: pull from downstream unvisited nodes. Controls that gate
  access to old, unexplored territory get stronger pull.
- **Activation**: decaying trace (set to 1.0 on fire, decays per tick).
  Penalizes recently-fired nodes.
- **Inverse frequency**: `1 / (1 + fire_freq)` where fire_freq is a
  decaying counter (+1 per fire, decays 0.99^gap). Penalizes nodes that
  fire frequently, boosts rare ones.
- **Noise**: uniform [0.01, 1.0]. Some controls also sample internally. Noise can
  occasionally beat any signal, giving cold nodes a chance.

## Control execution and timing

At tick `t`, a source last observed at `s` predicts the next tick using lag
`t + 1 - s`. A source firing now can therefore predict its immediate
successor. Pending edge confirmations use the next actual activation.

With activation memory enabled, ranked writes and selection share a cached
noise-free score vector for each tick. `writeTop` ranks literals,
`writeSequence` prefers compounds and `selectRandom` samples one byte.
`writeText` stages a focused or recent literal. Zero half-life retains
the optional lag-only scoring path.

`gate` suppresses below-average active literals. `spread` recalls up to
eight literal neighbors of four strong sources. `promoteRandom` recalls
one active literal. `decompose` recalls distinct constituent bytes together.
`isolate` suppresses other constituents and recalls the selected byte.
Recall shares the action tick and never appends bytes by itself.

Two observations accompany the last tick before each decision. They report
`bufferEmpty` or `bufferNonempty` and `stagedEmpty` or `stagedNonempty`.
These four permanent nodes can learn edges and participate in associations.
They never execute or enter the text buffer. A full older graph makes space
once on load by removing up to four low-ranked, learned nodes.

The dashboard retains the last five successful sequences per tier or sandbox
page in the checkpoint. Each step records the chosen control, its rank before
noise, the staged bytes and a buffer preview. Previews are limited to 48 bytes.
These records are diagnostic only.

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

### Hierarchical recognition

The matcher starts with the current byte or control, the longest matched
literal, and any state or recalled literals. It looks up associations by
destination and checks their recorded lag against earlier source activations.
New matches can be destinations of higher associations on the same tick.
At most eight associations activate per tick, preferring shallow matches
and shorter lags. The limit bounds the added work per observation.

A matched compound becomes a source of predictions for subsequent ticks.
A learned link to a control contributes to its forward potential. Only
individual controls can execute. Association recognition never queues
actions, replays controls or advances the graph clock.

For each resolved edge forecast, record one trial and, if correct, one hit.
Literal forecasts wait for the full sequence before checking the suffix.
The reliability factor is `2 * (hits + 1) / (trials + 2)`. Unmeasured links
start at 1. Historical confirmations stay in strength and are excluded from
the new hit ratio because earlier checkpoints did not count misses.
The dashboard shows the observed ratios without smoothing under Graph
records → Compound activation and prediction. A hit predicts an activation,
which may occur even when the answer is incorrect.

## Retention by activity over the lifetime of a node or edge

Age is measured in graph ticks. A smoothing term of 128 ticks limits the
initial advantage of a new observation. Checkpoints preserve creation times
independently of last activation. When loading an older checkpoint, existing
learned nodes and edges receive an estimated age of 2,048 ticks or the graph
age, whichever is smaller. This estimate is used once and persisted.

### Nodes

Sleep protects the fixed byte, control and internal state nodes. Every
learned node competes independently, including constituents of other nodes.
If a constituent retires, any dependent associations become dormant without
a cascade of deletions. They keep their IDs and compete at future sleeps.
New nodes cannot reuse retired IDs. The score is
`outgoing_reliability * (activation count + incident confirmations) / (age + 128)`.
Outgoing reliability pools measured hits and trials over surviving outgoing edges.
Older nodes lose ties. The trim budget still uses the configured percentage
of learned nodes.

### Edges

All recent sources for a destination contribute before its incoming cap is
applied. Reinforced and proposed links compete together. Both incoming
capacity enforcement and outgoing sleep trimming use
`reliability * (co-occurrences + confirmed predictions) / ((age + 128) * sqrt(lag))`.
Shorter lags win ties, then lower node IDs. Sleep rounds the per-source
percentage to the nearest whole edge and enforces the outgoing cap.
Sparse sources can retain their sole edge.

Worker counters distinguish proposed links (`edge_candidates`), proposals
discarded on their creation tick (`edge_rejected`), older links displaced
by the incoming limit (`edge_displaced`) and nodes removed on their first
sleep (`first_sleep_removed`). These counters do not influence selection.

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

4. **Retention**. Confirmed links improve survival odds. Every learned node
   still competes for space, including highly connected compounds.

5. **Recall**. Recognized patterns can increase control potential. A useful
   sequence must win one decision at a time. Repeated failures can also
   become predictable, so task outcomes must be checked independently.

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
- Edge fields: [weight, activation_center, connection_strength, edge_activation, created_tick, optional trials and hits]
- Sleep uses a configurable trim fraction for learned nodes and for edges
  per source. New edges are subject to an incoming limit per destination.
- Activation-center matching at 1% relative tolerance
- Inverse frequency via decaying fire counter (0.99^gap decay)
- 42% attempt accuracy observed on pool questions (early run)


## Reading Graph only

Graph only opens first. Use Environment to choose a standalone run or
enable Auto sandbox to interleave bounded visits with training. Each visit
uses the same graph. The training draft stays paused until the visit ends.
Sandbox observations include the page and the exact offered commands.
Only a submitted command matching a current offer navigates. A raw byte
ends the draft and rereads the current page. A training byte exit instead
selects a previous question when available.

Selection and outcomes compares the highest eligible score before exploration
noise with the action actually selected. Both use the same tiny tie-break.
A matched choice can still involve randomness inside the control. With
half-life zero, selections are reported as unmeasured.

- Random choice divides changed selections by all paired selections.
- A round is changed if any choice changed. Each completed round contributes
  one outcome, attributed to its starting stage or page. Rounds missing
  any comparison appear separately.
- Success means an accepted training response or a valid sandbox command.
  Success per round includes byte exits as misses. Success per submit excludes
  byte exits. Both include forced submits at the control step limit.
- History separates training and sandbox totals. Counts start with the
  updated worker. Only the last 12 completed traces per environment are kept.
  A partial round is visible while active and contributes to action windows,
  but enters outcome metrics only on completion.

Compare similar stages and round lengths. Longer rounds have more chances
to change. This comparison cannot establish the success rate of a separate
noise-free run.
