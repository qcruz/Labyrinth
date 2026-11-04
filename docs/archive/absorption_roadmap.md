# Absorption Learning — Development Plan

Sub-plan for P7 (Agario). Referenced from main ROADMAP.md.

---

## Core Concept

The model learns **structural patterns** (grammar, concept organization, reasoning, sentence construction) by absorbing well-structured conversation outputs from other models. This is NOT factual teaching — factual data comes from web scraping and direct data sources separately.

The AN has a **focus action** that lets it selectively reinforce text segments by re-observing them in the WM. This is "self-thought" — the AN curates its own knowledge by choosing what to deeply learn. The reward comes from downstream task accuracy: reinforcing useful patterns leads to better scores.

---

## What's Built

| Component | File | Status |
|-----------|------|--------|
| FocusEnv | `src/environments/focus.py` | Working, +7.3% FactsQA with separate focus AN |
| ReadingWrapper | `src/environments/reading_wrapper.py` | Working, unified AN learns task + reading simultaneously |
| Unified focus test | `experiments/unified_focus_test.py` | **Selective focus beats blind absorption** (67.3% vs 64.9%) |
| Focus test (separate AN) | `experiments/focus_test.py` | Focus AN learns selectivity over rounds (48%→60% good) |
| ResponseQualityEnv | `src/environments/response_quality.py` | 56.3% at 500 eps — superseded by focus approach |
| ConversationAbsorber | `src/environments/conversation_absorber.py` | Pipeline works, may be superseded by focus approach |
| Wikipedia crawler | `src/data_generators/wiki_crawler.py` | Working, 48 seed articles, disk cache, link discovery |
| Continuous reading | `experiments/continuous_reading.py` | Wikipedia-fed pipeline: WM 52→1088 nodes from 15 articles |
| Coherence benchmark | `experiments/coherence_benchmark.py` | Bigram/order/coverage/discrimination metrics |
| Natural text generator | `src/data_generators/natural_text_generator.py` | Natural sentences replace relational triples |
| Absorption test | `experiments/absorption_test.py` | Early results |
| WM Merge benchmark | `experiments/wm_merge_benchmark.py` | Validated: +80.5% transfer, 0% dilution |

### Key Results
- **Unified AN** (ReadingWrapper): 67.3% vs 64.9% blind absorption vs 58.1% task-only
- AN focused on only **2 out of 80** segments (both Llama output), beating blind absorption by +2.4%
- Focus selectivity improves over training rounds (48%→60% preference for good text)
- Transformer AN supports extra actions (focus) via context-derived logits
- Llama 3.1 (local) provides usable structural patterns despite weak content quality
- **Session 18 (7-channel state)**: Selectivity scales with training budget:
  - 200 eps: 57% good selectivity, 23.7% focus rate
  - 500 eps: 75% good selectivity, 15.1% focus rate — matches blind absorption
  - 1000 eps: **80% good selectivity**, 20.4% focus rate
  - Compounding effect: above-random selectivity should self-reinforce over time as WM quality improves

---

## Development Sequence

### Phase A: Self-Directed Focus (VALIDATED)

~~The AN must reliably distinguish good structure from bad before we can trust it to gate absorption.~~

**Superseded by focus approach.** Instead of a separate quality scorer, the AN has a focus action that selectively reinforces text segments. Task accuracy provides the reward signal. Results:
- Unified AN (ReadingWrapper) beats blind absorption: 67.3% vs 64.9%
- Focus selectivity improves over training: 48%→60% preference for good text
- AN focused on only 2/80 segments and outperformed absorbing everything

Remaining work in this phase:
- **A1. Scale focus training**: More episodes, more diverse text pools
- **A2. Multi-domain focus**: Test focus on math/science/taxonomy text simultaneously
- **A3. Focus action analysis**: Log exactly which segments the AN focuses on and why (WM state analysis)

### Phase B: Behavioral Benchmarks

Measure structural improvement from focus-driven absorption.

**B1. Sentence structure coherence test**
- WM has `score_sequence_coherence()` — measures bigram matches and positional order
- Compare coherence scores before/after focus sessions
- Does the AN's focused text improve WM structural quality more than random text?

**B2. Concept clustering quality**
- Do semantically related tokens cluster in the WM graph?
- Measure: average path length between tokens in the same category vs different categories
- Focus should tighten within-category clustering

**B3. Cross-domain structural transfer**
- Focus on well-structured text about domain X
- Test: does task accuracy improve on domain Y?
- Validates structural learning transfers (not just memorizing domain-specific patterns)

### Phase C: External Model Integration

~~Connect the absorber to real model outputs for structural learning.~~ **Llama integration validated** — local Llama 3.1 produces segments the AN selectively focuses on, improving scores.

**C1. Scale Llama integration**
- More prompts, covering all WM domains
- Track which Llama segments get focused on across many runs
- Local Llama 3.1 (8B) is useful for structural patterns despite weak content
- Options for higher-quality sources:
  - Larger open-source models via API (Llama 3.1 70B/405B via together.ai, fireworks.ai, etc.)
  - Pre-generated conversation datasets (ShareGPT, LMSYS-Chat, OpenAssistant — check licenses)
  - Curated open-source model outputs from HuggingFace datasets
- Must be fully open-source — no Claude/GPT/proprietary model outputs

**C2. Continuous reading pipeline**
- Script that generates prompts from the model's existing WM knowledge
- Sends prompts to the external model
- Collects responses as raw text
- Feeds text through ConversationAbsorber
- Logs what was absorbed vs rejected with quality scores

**C3. Offline corpus mode**
- Download pre-generated conversation datasets
- Filter for high-quality exchanges (length, structure, relevance)
- Run through absorber in batch mode
- This doesn't require a live model connection — good for initial testing

**C4. Incremental absorption protocol**
- Absorb in small batches, benchmark after each batch
- Track: WM size growth, behavioral benchmark scores, ResponseQualityEnv accuracy
- Identify diminishing returns / saturation point
- Detect and prevent WM pollution (bad patterns degrading performance)

### Phase D: Adversarial Learning from Conversations

Treat conversation as a structured learning opportunity where the model improves its own filtering capability over time.

**D1. Quality gate improvement loop**
- After absorption, retrain ResponseQualityEnv on the enriched WM
- The AN should get better at evaluating quality as the WM gains more structural patterns
- Measure: does quality gate accuracy improve after each absorption round?

**D2. Novelty detection**
- AN learns to identify conversations that contain patterns NOT already in the WM
- Novel + high-quality = highest absorption priority
- Redundant + high-quality = skip (already known)
- Novel + low-quality = skip (not worth absorbing)

**D3. Stochastic exploration**
- `absorption_rate` parameter controls how aggressively the model absorbs
- Start conservative (low rate), increase as quality gate improves
- Epsilon-greedy style: occasionally absorb borderline segments to explore

**D4. Self-evaluation after absorption**
- After absorbing a batch, test whether the model's own outputs improved
- Use ResponseQualityEnv or behavioral benchmarks as the test
- If performance drops, flag the batch and consider rollback (WM checkpoint)

---

## Immediate Next Steps (Priority Order)

1. **A1** — Scale focus training with larger/noisier text pools: the current 26-segment pool is too clean for selectivity to matter. Use Wikipedia (100+ segments) where blind absorption ingests real noise, making selectivity decisive
2. **B1** — Coherence benchmark tracking: measure structural improvement from focus across rounds (discrimination dropped from 87%→73% after absorbing 1000+ new tokens — investigate)
3. **C3** — Offline corpus mode: use `build_wiki_library()` to cache large article sets for batch absorption
4. **D1** — Quality gate improvement loop: does focus selectivity improve after each round?
5. **Focus selectivity tuning** — AN only focused on 7-10% of Wikipedia segments. Investigate if this is optimal selectivity or under-exploration (adjust focus_cost, reading_frequency)

---

## Key Principles

- **Self-directed learning**: The AN decides what to reinforce. No external quality scorer.
- **Structural, not factual**: Focus-driven absorption teaches grammar, concept organization, reasoning patterns. Factual data comes from separate sources.
- **Task accuracy as reward**: The only reward signal for focus decisions is downstream task performance.
- **Measure before and after**: Every focus session must show measurable benchmark delta.
- **Open-source only**: No proprietary model outputs. Llama, Mistral, Falcon, etc. or their derivatives.
- **Incremental**: Small batches with benchmarking between each. Detect pollution early.
