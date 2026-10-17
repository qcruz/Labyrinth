# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 2.29** | Facts 100% | Math 98.3% | Category 100% | Sequence 100% | Calibration 49.3% | GapDetect 70.9% | TextPred 26.5% | TopicCont 22.2%

**CLS: +57 pp** | 5/7 STRONG CL | TextPred NEGATIVE (WM noise)

**Training:** 26 domains, interleaved, lite 22 min. TextGen corpus: 201K tokens (5595 seqs).

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- Add factual training data to TextGen corpus (WM content as training sequences) — key lever for closing 67pp generation gap
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — critical blocker. 300+ nodes = 30s+. Must fix before scaling.
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.

### Known Gaps
- **Generation gap: 67pp** (100% option selection vs 33% text generation). TextGen doesn't produce answer tokens — generates statistical continuations instead.
- TextReview: AN never learned accept/reject (0% decision accuracy). Needs explicit training.
- AN has zero base competency at empty WM (19.7% = random). Is this fundamental?
- TextPred regresses with large WM (noise from unstructured text). Signal quality needed.
- Calibration stuck below 50%. May need dedicated curriculum.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

### Next Steps
- Error correction through reinforcement: write correct version more times
- Medium-difficulty compounding test: re-test at scale on logical extrapolation (60-80% baseline)
- TextReview confidence signal: wired in (S37), needs training run to validate. Confidence quantized to low/med/high context tokens.

---

## Priority 3 — Conversational Ability & Text Generation

### Next Steps
- **Grow TextGen corpus** (CONTINUOUS): Each session add Llama texts + wiki articles. Target 500K+.
- Review/edit environment: train AN to evaluate TextGen output and re-prompt
- **Human chat interface**: Sandbox page, text I/O, transcripts saved
- Llama chat as sandbox option
- Retrieval discrimination: blocked by compact state limitations

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Measured through benchmarks.

### Next Steps
- TextPred improvement: now in training (S36), richer WM text should help
- **CL Robustness tracking**: measure insight at fixed AN budget across growing WM sizes
- Calibration + GapDetect: added to training domains (S37, 24→26 domains). Were benchmark-only — never trained. Needs training run to validate.

---

## Priority 5 — Multimodal & Domain Expansion

### Audio — Lullaby Progression
Phase 1 (current): Simple waveforms. Phase 2: Musical patterns. Phase 3: Speech. Phase 4: Word recognition. Phase 5: Creative audio. Phase 6: Cross-modal transfer.

### Next Steps
- Run full training `--eps 200` with audio domains, re-run Lullaby benchmark
- Audio difficulty progression: bump to d=2 once d=1 shows improvement
- Phase 3 prep: source phoneme/letter audio samples (Common Voice, LibriSpeech)
- Update environments to offer variable option counts (not all hardcoded to 5)
- Image domain: richer visual tokens, multi-class tasks, image→text via TextGen

### New Domains
- Coding domain: expression evaluation, code completion
- Game library expansion (CONTINUOUS)

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- Run MSI + CLS after every training run (mandatory, not optional)
- Expand MSI to include TextGen quality metrics
- Automated regression suite: run after every commit
- Experiment runner with config files
- Corpus growth automation (scheduled Llama/wiki collection)
- Scale testing: 10K, 100K, 1M pre-teaching, memory footprint tracking
- **CL Robustness experiment**: train AN once at 50 eps, grow WM incrementally, measure performance at each WM size

---

## Priority 7 — Multi-Agent & Control Tokens

### Next Steps
- Validate TextFidelity under-writing fix (cutoff 0.5 + write reward) in full training run
- Apply scaffold reduction to Llama conversation: learn submit first, then add controls
- Live Llama validation: confirm offline grades translate to live improvement
- Shared world building: multiple agents contributing to shared WM
- Multi-agent targets (Mistral, Gemma, Phi via ollama)

---

## Priority 8 — Public Benchmarks

### Next Steps
- **StreamingQA**: baselined (S37) — 83.3% final accuracy, zero forgetting (BWT=0%), +2.2% forward transfer
- CLUTRR: improve 2-hop (68%) and 3-hop (64%)
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

---

## Priority 9 — Cooperation & Integrity

### Next Steps
- Shared world building: multiple agents contributing to shared WM
- Cooperative knowledge acquisition from external LLM
- Reputation-based partner selection in more complex scenarios

---

## Priority 10 — External Research & Integration

Track published research: continual learning, graph neural networks, sparse retrieval, neuro-symbolic integration, cooperative multi-agent learning. Key 2026 papers: UNIT (graph CL), Knowledge Retention for MBRL, World Action Models.

---

## Priority 11 — Integration & Sandbox

### Next Steps
- **Human user chat interface**: sandbox page, same architecture as Llama interaction
- Sandbox transcript logging: all interactions saved with timestamps and AN decisions
- Variable-width sandbox options: expand beyond 5 per page
- Periodic sandbox observation: re-run after every few sessions
- Richer WM content: ingest books, articles for signal variety

---

## Creative Domains (Cross-Priority)

Creative environments are worked through the normal priority cycle but serve a cross-cutting goal: **self-directed experiences that enrich WM in ways structured training cannot**. Evaluation is NOT output quality — it's exploration breadth and cross-domain transfer.

### Planned
- **StoryEnv** (P3/P11): narrative construction, transfer to TopicCont/TextPred
- **CompositionEnv** (P5): audio pattern creation, transfer to AudioListen/AudioMorse
- **CanvasEnv** (P5): visual composition, transfer to image classification
- **PuzzleGenEnv** (P1/P4): problem creation, transfer to problem solving
- **MetaLearningEnv** (P4/P6): self-directed curriculum selection

### Intrinsic Motivation Signals
- Novelty (WM node existence), Competence (confidence trajectory), Curiosity (prediction error), Coverage (WM expansion)
- Infrastructure exists in WM + AN confidence head. Needs environments that use these as reward.

---

## Anticipated Hard Challenges

| Challenge | Severity | Status |
|-----------|----------|--------|
| WM graph traversal cost (300+ nodes = slow) | **BLOCKING** | Needs optimization |
| Sequence index growth (unbounded) | High | Needs compression |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| Retrieved candidate comparison | Medium | Architecture blocker for P3 |
| Contradictory information | Medium | Recency partially addresses |
| Token granularity (multi-word, homonyms) | Medium | Unaddressed |
| AN base competency (zero at empty WM) | Medium | Under investigation |
| Domain dilution (more domains = less per-domain impact) | Medium | Scale eps or weight domains |

---

## Continuous Items
- Grow TextGen corpus toward 500K+ tokens
- Game library expansion
- Periodic sandbox observation
- MSI + CLS after every significant change
- CL Robustness tracking: fixed AN budget + growing WM
- Benchmark/reward audit after adding new environments
