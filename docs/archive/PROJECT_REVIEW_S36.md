# Project Review — Session 36

**Date:** 2026-10-16
**Sessions completed:** 36
**Priority cycles completed:** ~3 full (P1-P11)

---

## 1. Progress Evaluation

### What We've Built

The Labyrinth project has grown from a concept into a functional three-component continual learning agent with 39 environments, validated CL properties, and a persistent growing model.

**Component maturity:**
| Component | Status | Key metric |
|-----------|--------|------------|
| WM (Summer) | Production-ready | 4998 nodes, zero dilution, 99% fidelity |
| AN (Talk) | Trained, multi-domain | MSI 2.29, CLS +57 pp, 24 domains |
| TextGen | Functional, quality-limited | PPL ~5.5 (loss 1.71), 171K token corpus |

**Training infrastructure:**
- Interleaved training across 24 domains (was 13 in Session 29)
- Full training completes in ~22 min (lite) with progress monitoring
- TextFidelity 4-phase curriculum integrated into main loop
- Variable-width options (2-10+) handled automatically

**Architecture validations:**
- Continual learning confirmed: 5/7 STRONG CL, additive-only WM, zero forgetting by design
- Cross-domain transfer: +14.4% average, unified WM benefits all domains
- Cooperation dominant: 81.5% tournament, ethics through incentive
- Self-directed learning: confidence gating >= 0.7 matches oracle
- Emergent behavior: writing, absorption, multi-mode sandbox strategies

### Benchmark Scorecard

| Domain | Score | Training? | Trend |
|--------|-------|-----------|-------|
| FactsQA | 100% | Yes | Stable |
| TokenMath | 98.3% | Yes | Stable |
| Category | 100% | Yes | Stable |
| Sequence | 100% | Yes | Stable |
| Calibration | 49.3% | Yes | Stuck |
| GapDetect | 70.9% | Yes | Improving |
| TextPred | 26.5% | **NEW** (S36) | Unknown |
| TopicCont | 22.2% | **NEW** (S36) | Unknown |
| Audio (all) | ~19% | New (S35) | Untrained baseline |
| TextFidelity | 30% exact | Yes (S34) | New |

### What's Working Well

1. **Additive-only WM** — The co-occurrence graph scales without forgetting. Every observation enriches, nothing is lost. This is the project's strongest differentiator.

2. **Interleaved training** — Fixed the catastrophic forgetting crisis of Session 32. All domains maintain performance simultaneously.

3. **Scaffold reduction** — The principle that AN must learn one new control behavior at a time was hard-won (5 failed iterations) and now guides all new environment design.

4. **Three-component synergy** — TextGen training caused spontaneous sandbox behavioral shifts. WM enrichment from Llama conversations transfers to unrelated domains.

5. **Internal tools pattern** — AN as decision-maker calling internal tools (TextGen, AudioTool) is generalized and extensible.

### What's Struggling

1. **TextPred and TopicCont** — Both near-random because they weren't in training. Just added in Session 36 — need post-training benchmark run to verify.

2. **Calibration stuck at ~49%** — Moderate CL but can't cross 50%. May need dedicated calibration curriculum.

3. **TextGen quality ceiling** — 171K tokens, loss 1.71. Corpus size is the dominant lever, but growth is slow (manual Llama/wiki collection).

4. **AN has zero base competency** — At empty WM, all domains score random (19.7%). The AN is entirely dependent on WM signals. Open question: is this a feature or a limitation?

5. **Graph traversal cost** — WM >300 nodes gets slow for interactive use. Blocking WM expansion to full scale.

---

## 2. Lessons Learned

### Technical

- **Infinite loops in procedural generation are invisible killers.** The AdvancedMathEnv distractor loop ran for 50+ minutes before we identified it. Every `while` loop generating content needs an attempt cap.

- **Output buffering in background processes is deceptive.** Python's `-u` flag and `flush=True` are insufficient when stdout is piped. Direct file writes (open/write/close pattern) are the only reliable way to get real-time progress from background training.

- **The AN can't discover behaviors it hasn't been rewarded for.** Control tokens with 0 reward get ignored. New behaviors must be introduced one at a time through explicit reward signal. This is fundamental to how PPO works with our architecture.

- **Historical benchmarks can be misleading.** MSI 5.30 (per-domain fresh ANs) vs 2.29 (honest multi-domain) — a 2.3x gap. Always measure the actual deployed model.

### Process

- **The priority cycle works but needs discipline.** When we skip ahead or bundle priorities, gaps accumulate (TextPred/TopicCont sat unaddressed for 4+ sessions). The hard rule to work every tier in sequence exists for a reason.

- **Runtime estimation before experiments is critical.** Multiple sessions lost time to runs that took longer than expected. The CLAUDE.md rule to estimate and flag >10 min runs should be strictly followed.

- **Bug hunts benefit from binary search, not brute force.** The AdvMathEnv discovery was efficient once we tested each env individually instead of trying output buffering fixes.

---

## 3. Project Hygiene Assessment

### What Needs Cleanup

1. **ROADMAP.md is 543 lines and growing.** It mixes strategic direction, detailed validated results, identified gaps from specific sessions, and next steps. This makes it hard to quickly find actionable items.

2. **SESSION_LOG.md grows unboundedly.** 250+ lines for 7 sessions (30-36). Older sessions are still useful reference but slow to scan.

3. **Scattered experiment scripts.** `experiments/` has benchmark scripts, one-off tests, and reusable tools mixed together.

4. **No regression test suite.** Changes to WM, AN, or environments have no automated check. We rely on manual MSI/CLS runs.

5. **Duplicate/stale information across docs.** CLAUDE.md, MEMORY.md, ROADMAP.md, and docs/ all contain overlapping architecture descriptions.

### Proposed Reorganization

**ROADMAP.md — slim down to actionable items only:**
- Remove all "Validated" sections (those belong in SESSION_LOG)
- Keep: Architecture diagram, current scores, strategic direction, priority tiers with next steps only
- Target: <200 lines

**New: MILESTONES.md — clear goalposts:**
- Define concrete milestones with measurable criteria (see Section 5)
- Each milestone has: target metrics, required environments, estimated sessions

**New: experiments/README.md — experiment index:**
- Which scripts are benchmarks vs one-offs
- How to run the standard evaluation suite
- Expected outputs and baselines

**SESSION_LOG.md — archive older sessions:**
- Keep last 10 sessions in main file
- Move sessions 1-26 to `docs/session_archive.md`

---

## 4. Strategic Path Assessment

### Primary Goals Alignment

| Goal | Progress | Status |
|------|----------|--------|
| 1. Continual Learning | CLS +57 pp, zero forgetting, additive WM | On track |
| 2. Autonomous Domain-General Agent | 24 domains, 3 modalities (text/game/audio) | On track, needs scaling |
| 3. Architectural Generalization | Same AN handles all domains, variable-width | Strong |
| 4. Ethical Foundation | Cooperation 81.5%, reputation stabilizes | Validated, needs expansion |

### Bottlenecks to Address

1. **WM scaling** — The graph traversal cost is the single biggest technical blocker. Without faster traversal, we can't use the full 4998-node leading WM for training, and interactive use is impractical. This should be elevated to P1.

2. **Corpus growth** — TextGen quality is gated by corpus size. 171K tokens is too small for generalization. Need automated pipeline (not manual session-by-session collection).

3. **AN base competency** — Zero independent reasoning limits the agent's floor. Even modest base competency (30-40% at empty WM) would make the system more robust.

### What We Should Stop Doing

- Adding more environments before existing ones are fully trained and benchmarked. We have 39 domains but only 24 in training. Quality over quantity.
- Deferred running MSI/CLS after changes. These should be mandatory after every training run, not optional.
- Spending sessions on infrastructure instead of capability. The progress log fix, output buffering battle, etc. consumed significant time.

### What We Should Start Doing

- Automated regression checks after every training run
- Corpus growth automation (scheduled Llama/wiki collection)
- Regular full training runs (not just lite) — the lite model is useful for testing but doesn't represent actual capability

---

## 5. Milestone Plan

### Milestone 1: Baseline Consolidation (Target: Session 38)
- [ ] Run full training `--eps 200` (not lite) with all 24 domains
- [ ] MSI + CLS on trained checkpoint — establish new baselines
- [ ] TextPred and TopicCont above 40% (now in training)
- [ ] Audio domains above random (any measurable learning)
- [ ] All benchmark scripts verified working
- [ ] ROADMAP slimmed to <200 lines

### Milestone 2: Full Loop Proof (Target: Session 42)
- [ ] AN completes the full decision cycle: observe → retrieve → prompt TextGen → review → accept/edit → output
- [ ] At least one benchmark that tests the full WM+AN+TextGen pipeline end-to-end
- [ ] TextGen corpus at 300K+ tokens
- [ ] Calibration above 60%

### Milestone 3: Conversational Agent (Target: Session 48)
- [ ] Human chat interface in sandbox (text input → AN response)
- [ ] AN controls submit, generate, absorb in live conversation
- [ ] Llama conversation grades consistently 3.5+/5
- [ ] Transcript logging and behavioral analysis

### Milestone 4: Scale & Speed (Target: Session 55)
- [ ] WM traversal optimized: 1000+ nodes in <5s/domain
- [ ] Full training with leading WM (not lite) completes in <30 min
- [ ] Automated regression suite runs after every commit
- [ ] TextGen corpus at 500K+ tokens

### Milestone 5: Cross-Modal Integration (Target: Session 62)
- [ ] Audio Lullaby benchmark shows measurable improvement across all 5 tests
- [ ] Cross-modal transfer: audio exposure improves text performance (or vice versa)
- [ ] Image domain revival: beyond 69.2% MNIST
- [ ] Agent handles text + audio + image in unified sessions

---

## 6. Creative Vision & Intrinsic Motivation

### The Core Aspiration

Labyrinth isn't building a chatbot or a benchmark-chaser. It's exploring whether a small, self-contained agent can develop genuine insight — the ability to understand what it knows, what it doesn't, and what to do about the gap.

The three components map to cognitive functions:
- **WM (Summer)** = Memory and knowledge — everything the agent has ever experienced
- **AN (Talk)** = Attention and decision — what to focus on, what to do next
- **TextGen** = Expression — the ability to articulate knowledge

### Creative Domains to Explore

**Storytelling & Narrative:**
The agent could learn to construct narratives — not just predict next tokens, but maintain character consistency, plot progression, and thematic coherence. A StoryEnv where the AN builds a story token by token, with WM tracking characters and events, and TextGen providing vocabulary. Quality measured by narrative structure, not just token accuracy.

**Musical Composition:**
The audio infrastructure (AudioTool, 16-token quantization) already supports tonal patterns. A CompositionEnv where the AN constructs melodies — learning rhythm, repetition, variation, and resolution. The WM would store musical patterns; the AN would learn what sounds "good" through self-evaluation and human feedback. Start with simple scales, progress to original melodies.

**Visual Art (Abstract):**
Extend the image domain beyond classification. A CanvasEnv where the AN places colored patches on a grid, building abstract compositions. WM stores visual patterns (symmetry, contrast, balance). No "correct answer" — reward based on complexity metrics (entropy, edge density, color harmony). Pure intrinsic motivation.

**Problem Invention:**
Instead of solving problems, the AN creates them. A PuzzleGenEnv where it generates math problems, logic puzzles, or trivia questions, then tests whether another agent (or itself) can solve them. This inverts the typical training setup and tests whether the agent understands the structure of its domains deeply enough to create valid challenges.

**Self-Directed Exploration:**
The sandbox already shows emergent behavioral modes. Extend it: let the agent choose its own training curriculum. A MetaLearningEnv where the AN picks which domain to practice, how long, and when to switch. Reward: overall improvement across all domains. The agent must develop a learning strategy — prioritize weak areas, maintain strong ones, balance exploration and exploitation.

### Intrinsic Motivation Architecture

The current reward structure is entirely extrinsic (correct/incorrect from environments). For creative and self-directed domains, we need intrinsic reward signals:

1. **Novelty reward** — WM can measure how "new" a token or sequence is. Never-seen tokens get higher intrinsic reward. This drives exploration.

2. **Competence reward** — The confidence head already outputs P(correct). Self-improvement in confidence over time could be rewarded. "I'm getting better at this" as a signal.

3. **Curiosity reward** — The gap between predicted and actual outcomes. Large prediction errors indicate something interesting that deserves attention.

4. **Aesthetic reward** — For creative domains, measurable properties of the output: symmetry, rhythm, contrast, coherence. Not "is this correct?" but "is this interesting?"

These signals already have partial infrastructure in the WM (novelty via node existence, gap detection via coverage signals) and AN (confidence head). The architecture is ready for intrinsic motivation — it just needs environments that use these signals as reward.

### The Long View

The ideal endpoint: an agent that wakes up in the sandbox, decides what to learn today, practices until it's satisfied, creates something novel, and remembers everything for tomorrow. Not because it was told to, but because learning and creating are intrinsically rewarding.

Every session moves us closer. The WM grows, the AN learns new behaviors, TextGen improves. The question isn't whether the architecture can support this — it's whether we can design environments and reward signals that let it emerge naturally.

---

## 7. Session 36 Changes Summary

| Change | File | Impact |
|--------|------|--------|
| Added TextPredictionEnv + TopicContinuationEnv to training | `train_leading_model.py` | 22 → 24 domains |
| Added topic continuation WM teaching data | `train_leading_model.py` | Better WM support for TopicCont |
| Fixed TextFidelity under-writing (cutoff 0.3→0.5 + write reward) | `text_fidelity.py` | Encourages longer predictions |
| Fixed AdvancedMathEnv infinite loop in distractor generation | `advanced_math.py` | Training no longer hangs |
| Added progress logging (direct file write) | `train_leading_model.py`, `text_gen.py` | Real-time training visibility |
| Built StreamingQA environment + benchmark | `streaming_qa.py`, `streaming_qa_benchmark.py` | Public benchmark prototype |
| Added TextGen progress with ETA | `text_gen.py` | Per-epoch timing and estimates |

---

*This document should be reviewed and discussed before the next working session. Key decisions needed: roadmap reorganization, milestone acceptance, creative domain prioritization.*
