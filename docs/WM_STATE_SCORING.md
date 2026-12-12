# WM-State Scoring — Context as World Model State

## Current scoring path · Session 88

The [architecture spec](ARCHITECTURE_SPEC.md#action-network) and [band reference](WM_SIGNALS.md) describe the current implementation. The policy compares candidate controls through activation differences. A separate content network compares offered choices and stored drafts at submission. For a phrase, the scorer pools ordered word features with increasing positional weights. [Option slots](CONTROL_TOKENS.md#shared-option-slots) carry text between actions.

The experimental shutter keeps whole-token readback while adding chunk activations to this graph. Its eight-chunk direct activation window is separate from the eight graph bands. Neither quantity limits the total number of nodes.

## Historical Phase 1 design (S64)

The remainder records the earlier channel experiment and its original test plan.

### Phase 1 Results (S64)
- **Implementation complete**: 13 activation-relative channels, no context iteration
- **WordRel D1 A/B test**: 2.2x faster, ~15pp accuracy gap vs 27-ch structured
- **Strong channels**: max_nb_activation, seq_cooccurrence, activated_overlap, emb_cosine
- **Speed scaling**: 6.5x faster at 4 ctx tokens, 14.1x at 22 ctx tokens
- **Full-domain training**: Started, all domains at D1 with activated scoring

## Problem

Current scoring computes 26 WM channels per option, where 15 of those iterate
over every context token doing graph lookups. Cost scales with context length:
```
WikiComp (25 ctx tokens): 5 steps/s
FactsQA  (3 ctx tokens):  37 steps/s   — 7x faster
```
Real-world input will be unbounded. This architecture cannot scale.

## Core Insight

The context buffer is a redundant intermediary. The WM already stores
everything the agent has ever seen. Context tokens should be absorbed into
the WM on arrival, modifying node activation state. At scoring time, the
option's relationship to the WM state IS the signal — no per-context-token
iteration needed.

The 15 "context-dependent" channels all answer one question: **how connected
is this option to what the agent is currently thinking about?** If "currently
thinking about" is encoded in the WM activation state, each channel becomes
a direct property of the option node relative to that state.

## Activation Model — No K Limit, Infinite Context

Context tokens are absorbed in sequence. Each absorption updates node-level
properties using long-tail decay so temporal order is preserved in the values:

```
Token A arrives:  A.recency = 1.0,  A.activations += 1
Token B arrives:  B.recency = 1.0,  A.recency = 0.99999 (decay)
Token C arrives:  C.recency = 1.0,  B.recency = 0.99999,  A.recency = 0.99998
...
Token Z arrives:  Z.recency = 1.0,  A.recency = long_tail_decay(25 steps)
```

Key properties updated per node on activation:
- **recency**: Set to 1.0, decays via long-tail algo. Encodes temporal position.
- **activation_count**: Incremented. Soft-capped via long-tail. Encodes frequency.
- **edge weights to co-activated nodes**: Incremented. Encodes co-occurrence.
- **neighbor activation spreading**: Neighbors get partial activation proportional
  to edge weight. "France" activating → "Paris" partially activated.

The objective: **the MLP learns to read minute differences in these values as
compressed data**. A.recency=0.99998 vs B.recency=0.99999 encodes "A came
before B." The MLP doesn't need the raw token list — it has the information
encoded in the activation state.

## Per-Option Feature Vector (from WM state, no context iteration)

For each option token, read directly from WM node state:

### Direct node properties (already stored):
1. `node_recency` — when was this option last seen/activated
2. `node_frequency` — how many times activated total
3. `node_stability` — embedding convergence
4. `neighbor_count` — total neighbors (normalized)
5. `node_familiarity` — avg edge weight (overall connectivity)
6. `option_coverage` — is this token in WM vocab at all

### Activation-relative properties (new, computed per option):
7. `activated_edge_sum` — sum of edge weights from option to ALL currently-activated nodes, weighted by their activation level. This replaces edge_affinity, absolute_affinity, and recency_weighted_affinity — but computed as `sum(edge_weight(opt, n) * n.activation for n in activated_nodes)` instead of iterating context tokens.
8. `activated_neighbor_overlap` — fraction of option's neighbors that are currently activated. Replaces neighbor_overlap.
9. `activated_edge_recency` — max/avg edge recency between option and activated nodes. Replaces edge_recency.
10. `activated_multihop` — sum through 2-hop paths to activated nodes. Replaces multihop.
11. `sequence_activation_score` — does the option appear in stored sequences near activated tokens. Replaces sequence_cooccurrence and sliding window signals.
12. `activation_embedding_cosine` — cosine similarity between option's embedding and centroid of activated embeddings. Replaces embedding_cosine.
13. `activation_distance` — graph distance to nearest strongly-activated node. Replaces edge_distance.

### Why this works:
The context-dependent channels currently compute `f(option, context_tokens)` by
iterating context tokens. The proposed channels compute `f(option, activated_state)`
by reading the activation values of the option's neighbors — which ALREADY ENCODE
the context because context tokens set those activation values.

`edge_affinity(option, ["France", "capital", "?"])` iterates 3 tokens.
`activated_edge_sum(option)` reads the same edges but from activation values.
Same information, O(neighbors) instead of O(context × neighbors).

## Control Tokens as Activation Patterns

Control tokens stop editing a flat token buffer. They shape the WM activation:

- **retrieve**: Re-activate a token (recency → 1.0) + spread activation to its
  neighbors. Equivalent to "think harder about this" — boosts the option scoring
  signal for related concepts.
- **review**: Attenuate weakly-activated nodes below a threshold. Noise filter on
  the active mental state. Changes which nodes contribute to scoring.
- **absorb**: Strengthen edges between activated nodes (commit current context
  associations to long-term memory). Doesn't change scoring directly but improves
  future recall.
- **decompose**: Expand activation radius — 2-hop spreading from a target node.
  Brings in distant associations.
- **generate**: TextGen generates tokens which get absorbed into activation state.
  The generated content becomes part of the active context.
- **optionState**: Pull environment-provided options into evaluation. Each option
  gets its feature vector computed against the current activation state.
- **submit**: Score each option's feature vector through MLP, pass scores to AN.

## MLP/AN Structure Question

The central design question: how should the MLP and AN be structured to best
extract signal from activation-encoded WM state?

### Current structure:
```
option_tensor[N, 27] → scoring_head MLP(27→32→1) per option → scores[N]
scores → AN transformer (with context embedding) → policy over N options
```

### Proposed options:

**A. Same MLP, different inputs:**
Replace the 27 channels with the ~13 activation-relative features above.
MLP(13→32→1) per option. Simplest test — does activation encoding carry signal?

**B. Comparative MLP:**
Instead of scoring each option independently, score pairs or compute
relative features. `score(opt_i) = MLP(features_i - mean(features_all))`.
Forces the MLP to learn "this option is MORE connected than average."

**C. Attention over activated neighborhood:**
For each option, gather its top-K activated neighbors (by edge weight × activation).
Feed as a small set to an attention layer. Richer than scalar summaries but
still bounded (K neighbors, not context length).

**D. Two-stage: WM state → context embedding → option scoring:**
First, compute a fixed-size "activation summary" vector from the WM state
(e.g., mean/max/std of activated node embeddings). This IS the context.
Then score each option as `MLP(option_embedding, activation_summary)`.
This most cleanly separates "understanding context" from "scoring options."

### Recommendation for initial test: A then D
Start with A (swap channel sources, keep MLP shape). If signal holds,
move to D (proper separation of context embedding and option scoring).

## Test Plan

### Phase 1: Activation-based channel replacement
1. Add per-node `activation` field (float, decays like recency but separate)
2. When context is set, absorb tokens via `observe_tokens(read_only=True)` and
   set their activation to 1.0 with ordered decay
3. Implement `get_compact_state_activated(option_tokens)` — computes the ~13
   activation-relative features per option, no context_tokens parameter
4. Wire into existing MLP (resize scoring_head to match new channel count)
5. Test on TokenMath D1: compare accuracy and speed vs current approach
6. If accuracy holds: expand to all domains, measure speedup

### Phase 2: Control tokens modify activation
1. retrieve → set target node activation to 1.0, spread to neighbors
2. review → attenuate nodes below threshold
3. Remove context buffer from ControlEnv
4. All context manipulation goes through WM activation state

### Phase 3: Continuous perception
1. Input tokens automatically absorbed on arrival (no explicit absorb step)
2. Scoring reads activation state directly
3. Context length has zero effect on scoring cost
4. The WM IS the agent's active working memory

## What the MLP Must Learn

The minute differences in activation values encode:
- **Temporal order**: A.recency=0.99998 < B.recency=0.99999 → A came before B
- **Frequency**: A.activation_count=3 vs B.activation_count=1 → A appeared 3x
- **Relevance**: option.activated_edge_sum=0.8 vs 0.1 → option strongly connected to active context
- **Association depth**: option.activated_multihop=0.5 → reachable through 2 hops from active nodes
- **Novelty**: option.activation=0.0 and option.activated_edge_sum=0.0 → completely unrelated to current context

The MLP must learn that higher activated_edge_sum generally means "this option
is related to what we're thinking about" — but the AN must learn WHEN that
means "correct answer" vs "distractor that happens to be related." That's the
policy learning, and it already works with the current 27 channels.

## Risks and Mitigations

1. **Permanent WM modification**: Context absorption creates edges.
   Mitigation: `read_only=True` in observe_tokens — updates recency/frequency
   but doesn't create new edges. Only explicit `absorb` creates edges.

2. **Activation noise in large WMs**: With 27K nodes, spreading activation
   could activate too many nodes.
   Mitigation: Activation only spreads to direct neighbors (1-hop default).
   Decay ensures only recent/frequent activations persist.

3. **Loss of positional information**: Raw context encodes word order.
   Mitigation: Recency values encode temporal order with arbitrary precision.
   Additionally, sequence_cooccurrence channel already captures sequential
   patterns stored in the WM.

4. **MLP capacity**: 13 features may need a slightly larger MLP to learn the
   compressed encoding.
   Mitigation: Start with same size, expand if needed. The features are
   actually LESS noisy than the current 27 (no redundant channels).
