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

Cross-domain audit: `scripts/diag_all_signals.py` (18 MC domains x 20 questions)
Single-domain: `scripts/diag_wikicomp_signals.py` (template)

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

### S71: AdvMath anti-correlated — distractor co-occurrence
AdvMath D1 had 10PRO/11ANTI with best channel nb_ratio at **-0.188**. Distractors were numbers close to operands (e.g., answer=25, distractors 22-28), sharing WM co-occurrence patterns with the same sequences. Fix: generate distractors far from operands (offset +/-5-8, avoid numbers within 1 of operands). Result: nb_ratio flipped to **+0.222**, 18PRO/6ANTI.

### S71: Comedy inherently anti-correlated
Comedy pun answers are common words ("field", "banana") with strong generic WM connections. Distractors ("work", "job") are also common but slightly less connected. 19 ANTI channels before fix. Added `anti_familiarity` channel (1-familiarity) which helps — domain went from 2PRO/19ANTI to 15PRO/8ANTI. Comedy remains the hardest domain for WM-based discrimination due to the nature of humor (the unexpected word is correct).

### S71: New channels added
Three new data channels (rank_pair_converge, context_exclusivity, anti_familiarity) + split-WM bagged activation summary (8 channels). `rank_pair_converge` immediately became top-1 in 3 domains and top-3 in 6. See audit results below.

### S70: new_question never emitted
`info["new_question"]` was never set after round advances in `control_env.py`. All domains had stale activation across rounds — scoring AN trained on wrong signals. Fix: emit `info["new_question"] = True` after round reset.

### S70: seq_chain_match broken by placeholder tokens
Chain walk broke on first non-matching context token. `?` in math contexts (`4 + 8 = ?`) isn't in teaching sequences (`[4, +, 8, =, 12]`), so chain=0 on every question. Fix: skip non-matching context tokens instead of breaking. TokenMath D2 rank1: 3/30 -> 25/30 on 38K-node WM.

### S69: Flat/anti-correlated channels at scale
Five channels (activated_multihop, rec_affinity, dist_affinity, seq_cooc_max, seq_cooc_count) were flat or anti-correlated on the large WM. Replaced with pairwise_cooc, harmonic_overlap, pair_convergence, activation_exclusion, seq_chain_match.

## S71 Cross-Domain Audit Results (32 data channels, 45K-node WM)

### Per-Domain Summary

| Domain | Q | PRO | ANTI | Strong | Top Channel | Delta | R1 | #2 Channel | Delta | R1 |
|--------|---|-----|------|--------|-------------|-------|----|------------|-------|----|
| FactsQA | 20 | 23 | 3 | 25 | pair_converge | +0.975 | 20/20 | rank_pair_conv | +0.609 | 19/20 |
| Category | 20 | 15 | 4 | 20 | pair_converge | +0.988 | 20/20 | rank_pair_conv | +0.625 | 20/20 |
| Sequence | 20 | 18 | 5 | 16 | seq_cooc_fwd | +0.875 | 20/20 | peak_fwd | +0.875 | 20/20 |
| TokenMath | 20 | 19 | 5 | 14 | seq_chain_match | +0.169 | 19/20 | ctx_member | +0.100 | 13/20 |
| Equiv | 20 | 18 | 6 | 14 | seq_chain_match | +0.201 | 20/20 | node_freq | +0.146 | 4/20 |
| Kinship | 20 | 26 | 1 | 10 | opt_activation | +0.500 | 20/20 | ctx_member | +0.500 | 20/20 |
| GapDetect | 20 | 18 | 2 | 10 | anti_familiar | +0.354 | 13/20 | edge_distance | +0.241 | 10/20 |
| Memory | 20 | 16 | 3 | 18 | seq_cooc_bwd | +0.625 | 18/20 | peak_bwd | +0.625 | 18/20 |
| AdvMath | 20 | 18 | 6 | 14 | nb_ratio | +0.222 | 9/20 | act_edge_cnt | +0.072 | 16/20 |
| Logic | 20 | 20 | 3 | 15 | pairwise_cooc | +0.287 | 13/20 | nb_ratio | +0.245 | 6/20 |
| WikiComp | 20 | 26 | 1 | 19 | pair_converge | +0.451 | 15/20 | rank_pair_conv | +0.359 | 15/20 |
| WordRel | 20 | 20 | 4 | 17 | rank_pair_conv | +0.297 | 10/20 | pair_converge | +0.125 | 17/20 |
| ReadComp | 20 | 27 | 2 | 28 | ctx_member | +0.700 | 20/20 | opt_activation | +0.700 | 20/20 |
| ConfCal | 20 | 26 | 1 | 25 | act_edge_cnt | +0.450 | 18/20 | pair_converge | +0.425 | 20/20 |
| EpiRecall | 20 | 23 | 5 | 22 | seq_cooc_fwd | +0.988 | 20/20 | pairwise_cooc | +0.963 | 20/20 |
| SignalRec | 20 | 13 | 9 | 13 | rank_pair_conv | +0.188 | 9/20 | anti_familiar | +0.173 | 11/20 |
| Comedy | 20 | 15 | 8 | 12 | signed_dir | -0.203 | 1/20 | peak_bwd | +0.177 | 13/20 |
| Analogy | 20 | 14 | 5 | 15 | rank_pair_conv | +0.500 | 13/20 | ctx_exclusivity | +0.354 | 11/20 |

### Per-Channel Cross-Domain Rankings

| Channel | Top-1 | Top-3 |
|---------|-------|-------|
| pair_converge | 3 | 7 |
| rank_pair_conv | 3 | 6 |
| seq_cooc_fwd | 2 | 5 |
| seq_chain_match | 2 | 2 |
| pairwise_cooc | 1 | 5 |
| seq_cooc_bwd | 1 | 3 |
| ctx_member | 1 | 3 |
| opt_activation | 1 | 2 |
| nb_ratio | 1 | 2 |
| act_edge_cnt | 1 | 2 |
| signed_dir | 1 | 2 |
| anti_familiar | 1 | 2 |
| peak_bwd | 0 | 3 |
| ctx_exclusivity | 0 | 1 |

### Before/After Comparison (S70 29ch vs S71 32ch)

| Domain | Before PRO/ANTI | After PRO/ANTI | Before Best | After Best |
|--------|----------------|----------------|-------------|------------|
| AdvMath | 10/11 | **18/6** | nb_ratio -0.188 | nb_ratio **+0.222** |
| Comedy | 2/19 | **15/8** | peak_fwd -0.225 | signed_dir -0.203 |
| WordRel | 7/14 | **20/4** | pair_converge +0.338 | rank_pair_conv +0.297 |
| GapDetect | 17/2 | **18/2** | edge_distance +0.200 | anti_familiar **+0.354** |
| SignalRec | 14/5 | 13/9 | familiarity +0.114 | rank_pair_conv **+0.188** |
| Analogy | 18/5 | 14/5 | pairwise_cooc +0.228 | rank_pair_conv **+0.500** |

## Channel Reference

Current 32 data channels + 16 summary + 1 ctrl_id = 49 total (see `get_compact_state_activated`):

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
| 29 | rank_pair_conv | Rank-normalized pair_converge (1.0=best, 0.0=worst). Scale-immune. |
| 30 | ctx_exclusivity | Fraction of context tokens uniquely connected to this option only |
| 31 | anti_familiar | 1.0 - familiarity. Helps anti-correlated domains (Comedy, GapDetect) |
| 32-39 | activation_summary | 8 WM activation state features (full WM, same for all options) |
| 40-47 | half_wm_summary | 8 WM activation features (even-indexed nodes only, bagged view) |
| 48 | ctrl_id | Control token ID |
