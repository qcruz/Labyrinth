# Signal Audit Protocol

Regular review of WM channel signals to ensure they discriminate correctly across domains and WM scales.

## When to Run

- After any WM channel changes
- When a domain stalls (stuck at random accuracy)
- After WM size changes significantly (new corpus data, leading WM rebuild)
- Periodically during long training runs (every ~200 epochs)

## What to Check

### 1. Per-Domain Channel Discrimination

For each domain under test, generate 30+ questions and compute per-channel:
- **Correct mean**: average channel value for the correct option
- **Wrong mean**: average channel value for wrong options
- **Delta**: correct - wrong (positive = PRO, negative = ANTI)
- **Rank1 rate**: how often the correct option has the highest value for this channel

A channel with rank1 >= 20/30 and delta > +0.05 is a strong discriminator. A learnable signal.

### 2. Scale Invariance

Run the same analysis on:
- **Fresh WM** (~900 nodes, enrichment only)
- **Large WM** (38K+ nodes, full corpus)

If a channel works on fresh but fails on large, the signal isn't scale-invariant. Investigate why — common causes:
- Common tokens appearing at too many positions (drowns out specific matches)
- Auto-spread adding noise tokens that interfere with ordered matching
- Placeholder tokens (like `?`) blocking positional algorithms

### 3. Scoring AN Learning

Collect submit samples during a training episode and check:
- Does the scoring AN accuracy exceed random on these samples?
- If strong channels exist but scoring AN is at random, the AN isn't seeing the signal — check activation freshness and data pipeline.

### 4. Activation Freshness

Verify that WM activation is re-set for each new question:
- `info["new_question"]` must be emitted after every round advance
- Training loop must call `wm.clear_context_activation()` + `wm.activate_context(new_ctx)` on new questions
- Check activated node count at submit time — should match the current question, not accumulate across rounds

## How to Run

Template diagnostic script: `scripts/diag_tokenmath_signals.py`

Quick single-domain check:
```python
for q in range(30):
    env._on_reset()
    context = env.context_tokens
    options, correct_idx = env._get_content_options()
    wm.clear_context_activation()
    wm.activate_context(context)
    opt_tokens = [[t] for t in options]
    ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)
    # Compare opt_t[correct_idx, ch] vs opt_t[wrong_idx, ch] per channel
```

## Known Issues Found by Audit

### S70: new_question never emitted
`info["new_question"]` was never set after round advances in `control_env.py`. All domains had stale activation across rounds — scoring AN trained on wrong signals. Fix: emit `info["new_question"] = True` after round reset.

### S70: seq_chain_match broken by placeholder tokens
Chain walk broke on first non-matching context token. `?` in math contexts (`4 + 8 = ?`) isn't in teaching sequences (`[4, +, 8, =, 12]`), so chain=0 on every question. Fix: skip non-matching context tokens instead of breaking. TokenMath D2 rank1: 3/30 -> 25/30 on 38K-node WM.

### S69: Flat/anti-correlated channels at scale
Five channels (activated_multihop, rec_affinity, dist_affinity, seq_cooc_max, seq_cooc_count) were flat or anti-correlated on the large WM. Replaced with pairwise_cooc, harmonic_overlap, pair_convergence, activation_exclusion, seq_chain_match.

## Channel Reference

Current 29 data channels (see `get_compact_state_activated`):

| Ch | Name | What it measures |
|----|------|-----------------|
| 0 | act_edge_sum | Sum of edge weights between option and activated nodes |
| 1 | act_overlap | Jaccard overlap of option's neighbors with activated set |
| 2 | act_edge_rec | Recency-weighted edge activation |
| 3 | pairwise_cooc | Fraction of activated nodes sharing a sequence with option |
| 4 | emb_cosine | Cosine similarity of option embedding to context mean |
| 5 | seq_cooc | Sequence co-occurrence (any shared sequence) |
| 6 | opt_activation | Whether option is directly activated |
| 7 | max_nb_act | Max activation weight among option's neighbors |
| 8 | node_freq | Option node frequency (normalized) |
| 9 | node_rec | Option node recency |
| 10 | node_stab | Option node stability |
| 11 | familiarity | Option familiarity (freq * recency) |
| 12 | act_count | Number of activated neighbors |
| 13 | opt_coverage | Fraction of option's neighbors that are activated |
| 14 | nb_ratio | Ratio of activated neighbors to total neighbors |
| 15 | act_edge_cnt | Count of edges to activated nodes (normalized) |
| 16 | seq_cooc_fwd | Forward sequence co-occurrence |
| 17 | seq_cooc_bwd | Backward sequence co-occurrence |
| 18 | seq_chain_match | Consecutive positional chain match (context -> option) |
| 19 | harmonic_ovlp | Fraction of option's top-K strongest neighbors that are activated |
| 20 | edge_distance | Minimum edge distance to activated set |
| 21 | pivot_aff | Pivot affinity (shared sequence paths) |
| 22 | wt_per_ct | Weight per connection (edge quality) |
| 23 | pair_converge | Triangulation — pairs of activated nodes independently connected to option |
| 24 | act_exclusion | Fraction of activated set the option is connected to |
| 25 | peak_fwd | Peak forward sequence signal |
| 26 | peak_bwd | Peak backward sequence signal |
| 27 | signed_dir | Signed directional sequence signal |
| 28 | ctx_member | Whether option is a context member |
