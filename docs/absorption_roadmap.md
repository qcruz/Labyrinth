# Absorption Learning — Development Plan

Sub-plan for P7 (Agario). Referenced from main ROADMAP.md.

---

## Core Concept

The model learns **structural patterns** (grammar, concept organization, reasoning, sentence construction) by absorbing well-structured conversation outputs from other models. This is NOT factual teaching — factual data comes from web scraping and direct data sources separately.

The AN evaluates conversation quality and gates what enters the WM. Over time, the WM accumulates high-quality structural patterns that the AN references for its own decision-making, creating a virtuous cycle.

---

## What's Built

| Component | File | Status |
|-----------|------|--------|
| ResponseQualityEnv | `src/environments/response_quality.py` | Working, 56.3% at 500 eps (needs improvement) |
| ConversationAbsorber | `src/environments/conversation_absorber.py` | Pipeline works end-to-end |
| Absorption test | `experiments/absorption_test.py` | Early results, needs refinement |
| WM Merge benchmark | `experiments/wm_merge_benchmark.py` | Validated: +80.5% transfer, 0% dilution |

---

## Development Sequence

### Phase A: Strengthen the Quality Gate

The AN must reliably distinguish good structure from bad before we can trust it to gate absorption. Currently at 56.3% (barely above 20% random for 5-choice).

**A1. Increase ResponseQualityEnv training budget**
- Run at 1000, 2000 episodes and track accuracy curve
- Try transformer AN (may converge faster like other domains)
- Target: 80%+ accuracy before moving to Phase B

**A2. Paired comparison evaluation**
- New environment variant: present 2 responses, pick the better one (50% random baseline)
- Simpler signal for the AN to learn — binary choice vs 5-way
- Quality dimensions to compare: completeness, word order, relevance, richness
- This may be more practical than pick-best-of-5 for real absorption scenarios

**A3. Richer quality training data**
- Expand `_generate_quality_set()` with more domains and quality gradations
- Add quality level 2.5: correct and well-structured but missing detail
- Add quality level 1.5: mostly correct but awkward phrasing
- More diverse "bad" examples beyond word salad

### Phase B: Behavioral Benchmarks

Before connecting to external models, we need benchmarks that measure whether absorption actually improves structural capabilities. Without these, we can't tell if absorption is working.

**B1. Sentence structure coherence test**
- Given a set of tokens, does the WM's co-occurrence graph reflect natural word order?
- Measure: for known good sentences, do adjacent token pairs have higher edge weights than random pairs?
- Compare before/after absorption

**B2. Concept clustering quality**
- Do semantically related tokens cluster in the WM graph?
- Measure: average path length between tokens in the same category vs different categories
- Absorption of well-structured text should tighten within-category clustering

**B3. Response completeness score**
- Given a prompt, how many relevant tokens does the WM's REPLY retrieval return?
- Measure: average response length and token coverage for known prompts
- Absorption should increase response completeness

**B4. Cross-domain structural transfer**
- Absorb well-structured text about domain X
- Test: does ResponseQualityEnv accuracy improve on domain Y?
- This validates that structural learning transfers (not just memorizing domain-specific patterns)

### Phase C: External Model Integration

Connect the absorber to real model outputs for structural learning.

**C1. Research model output sources**
- Local Llama 3.1 (ollama) — available but outputs likely too weak for learning
- Options to investigate:
  - Larger open-source models via API (Llama 3.1 70B/405B via together.ai, fireworks.ai, etc.)
  - Pre-generated conversation datasets (ShareGPT, LMSYS-Chat, OpenAssistant — check licenses)
  - Curated open-source model outputs from HuggingFace datasets
  - Fine-tuned variants that may produce better structure than base Llama
- Key criteria: outputs must be well-structured enough that absorbing them provides real signal
- Must be fully open-source — no Claude/GPT/proprietary model outputs

**C2. Conversation generation pipeline**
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

1. **A1** — Push ResponseQualityEnv to 80%+ with more training budget and transformer AN
2. **A2** — Build paired comparison environment (simpler signal, more practical)
3. **B1-B3** — Build at least one behavioral benchmark to measure structural improvement
4. **C1** — Research viable open-source model output sources (local Llama likely too weak)
5. **C3** — Try offline corpus mode with a curated conversation dataset

---

## Key Principles

- **Structural, not factual**: Conversations teach grammar, concept organization, reasoning patterns. Factual data comes from separate sources.
- **AN gates everything**: The quality evaluation network decides what enters the WM. No blind absorption.
- **Measure before and after**: Every absorption round must show measurable improvement on behavioral benchmarks.
- **Open-source only**: No proprietary model outputs. Llama, Mistral, Falcon, etc. or their derivatives.
- **Incremental**: Small batches with benchmarking between each. Detect pollution early.
