# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 1.64** (S42, pre-scale-fix) | Math 98.5% | Facts 0.2% | Category 0.2% | Sequence 50.0% | TextPred 0.2% | TopicCont 96.7% | Calibration 4.2% | GapDetect 51.4%

**CLS: +16.3 pp** | 2 STRONG CL, 1 WEAK, 4 NEGATIVE | 3/7 domains show CL benefit

**Previous best MSI: 4.41** (pre-optionState migration). MC envs regressed due to interface change — AN needs retraining on optionState workflow.

**WM scale fix (S43):** TokenMath 100% at 2K+ nodes (was 0%). Three bugs fixed: query placeholder poisoning, recency-biased pivot selection, activation-polluted candidate pools. Channel 13 (seq_cooc) added. Need full training run + MSI/CLS to confirm at 45K leading WM.

**Training:** 30 domains, phased curriculum (core-only first half, all domains second half). Minimal training WM (~242 nodes). Full leading WM (45K nodes, 2.8M edges) for benchmarks. TextGen corpus: 2.56M tokens (78K seqs, incl. 18 books). New envs (ReadComp, LitUnd, Signal) untrained.

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- **Full training run with scale fixes**: Retrain leading model with 13-channel WM + all S43 fixes. Run MSI+CLS to confirm MC envs work at 45K leading WM. This is the validation step for the scale fix.
- **Investigate 50% cap at moderate WM in multi-domain training**: FactsQA/Category/Sequence showed 50% at moderate WM (420 nodes) in S43 full multi-domain training, but 100% in isolation tests. May be domain interference.
- **Benchmark performance on leading WM**: TextPred/CLS very slow despite batch decay + thinning. Investigate whether thinning is actually applied during benchmark eval, profile hot paths.
- **Increase difficulty/variety** for Calibration and TextPred (prepared but untested)
- **Migrate remaining old-style envs**: GapDetect, TopicCont still use flat `Environment` base. Consider ControlEnv migration.
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — batch decay implemented (S39, 4.8x speedup), probabilistic thinning (S41, 7-12x). Further: lazy decay on read.
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.
- **Research & evaluate new control tokens** (CONTINUOUS): Maintain candidate list. Current candidates: `selfAssess`, `textOutput`, `audioOutput`, `imageOutput`, `rankOptions`.

### Known Gaps
- **MC envs scale fix needs full training validation**: S43 fixed TokenMath at 2K nodes (100%) and control token zeroing fix gives 100% at 45K on existing checkpoint. Need full retrain + MSI+CLS to confirm all domains.
- **Generation gap: 67pp**: TextGen generates statistical continuations, not answers.
- **AN zero base competency**: 16.3% at empty WM = random. Signal recognition (P4) aims to fix.
- **Calibration/GapDetect inconsistent**: 33-73% across variants. Migrated to ControlEnv (S41), untested.
- GapDetect, TopicCont still use old flat `Environment` base — migration candidates.

### Validated
- **WM scale fix** (S43): Four bugs fixed — (1) query placeholder poisoning in `_positional_intersect`, (2) recency-biased pivot selection in `compute_multihop_edge_recency`, (3) activation-polluted candidate pool in `find_pivot_candidates`, (4) control tokens never registered on WM (zeroing never fired at 45K where "retrieve" is a vocab word). Channel 13 (seq_cooc) added. TokenMath 0%→100% at all WM scales. FactsQA/Category/Sequence 100% at 45K leading WM (was 0%).
- **Progressive control scaffold** (S43): 4-phase control introduction (optionState → +retrieve → +generate/submit → all). 4-tier domain expansion. 2x faster training (9.6min vs 19.1min).
- **Phased curriculum** (S41): Core domains first half, all domains second half. Default for training.
- **Decoupled WM** (S41): Minimal training WM (~242 nodes) for speed. Full leading WM for benchmarks.
- **Probabilistic neighbor thinning** (S41): 7-12x speedup on large WM operations.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

### Next Steps
- Medium-difficulty compounding test: re-test at scale on logical extrapolation (60-80% baseline)
- TextReview confidence signal: wired in (S37), needs training run to validate
- Error correction via AN control token: AN learns `absorb` action to reinforce correct answers into WM

---

## Priority 3 — Conversational Ability & Text Generation

### Next Steps
- **Dialogue corpus**: Conversation-heavy texts (plays, dialogue-rich novels) for conversational ability.
- **TextGen corpus expansion** (continued): 8 books added (S42, 2.56M tokens). Add remaining Gutenberg titles as needed. Target 5M+ tokens.
- **TextGen architecture scaling** (future): Current 2L/4h/128d → evaluate 4L/8h/256d. Benchmark PPL on held-out fiction.
- **TextGen buildout phases**: 1) Corpus expansion, 2) Architecture evaluation, 3) Full retrain, 4) Dialogue/narrative fine-tuning, 5) Generation quality evaluation.
- Review/edit environment: train AN to evaluate TextGen output and re-prompt
- **Human chat interface**: built (S39). Baseline: incoherent (untrained on conversation).
- Llama chat as sandbox option

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Measured through benchmarks.

### Next Steps
- **Train AN on SignalRecognitionEnv**: Include in training domains. Measure empty-WM accuracy after training — target >30% (currently 19%, random=20%). Track cross-domain transfer.
- **Novelty search training**: Train AN to seek and engage with novel content. Low confidence = novelty signal. Pairs with reading curriculum — AN should *want* new content because it's novel.
- **Bootstrap test**: Can a signal-trained AN build a useful WM from scratch by choosing what to absorb?
- **Binary comparison architecture**: AN retrieves WM profile for token/sequence A, retrieves for B, and gets a differential signal — enabling equivalence checking, transitivity, analogy. Two options to test independently:
  - **Option A — `compare` control token**: AN picks `compare`, selects token A, selects token B. WM returns comparison vector (shared neighbors, edge weight differential, sequence overlap). 3 steps per comparison. Generalizes to any pair. Test: build ComparisonEnv with equivalence/ordering tasks, train AN to use `compare`, measure accuracy vs baseline (no compare token).
  - **Option C — Reference-anchored comparison**: AN uses `retrieve` to pull a reference token into a comparison buffer. All subsequent option scoring includes differential channels vs the reference (ref_blended, ref_match_cnt, ref_seq_cooc). 1 extra step, reuses existing retrieve. Test: add reference buffer to ControlEnv, add 3 differential channels to compact state, train on same tasks, compare accuracy and step efficiency vs Option A.
  - **Test plan**: (1) Build ComparisonEnv with equivalence tasks (is 3+3 = 6? is Paris capital of France?), (2) Test Option A and Option C independently at small and large WM, (3) Compare accuracy, step count, and whether comparison transfers to existing benchmarks (TokenMath, FactsQA).
- **Equivalence chaining** (builds on binary comparison): Once comparison works, chain comparisons to verify multi-step equivalences (3+3=6, 3+6=9, therefore 3+3+3=9). Evaluate whether this emerges from multi-retrieve loops or needs explicit architectural support.
- **Measure**: AN base competency at empty WM should rise above random (currently 19% on signal tasks).
- TextPred improvement: now in training, richer WM text should help
- **CL Robustness tracking**: measure insight at fixed AN budget across growing WM sizes

### Validated
- **SignalRecognitionEnv** (S42): Built. 9 pattern types × 3 difficulty levels. Baseline: ~20% (random). Empty WM = Full WM confirms pure AN task.

---

## Priority 5 — Multimodal & Domain Expansion

Audio and visual suites should match the depth of text buildout.

### Audio — Lullaby Progression
Phase 1 (current): Simple waveforms. Phase 2: Musical patterns. Phase 3: Speech. Phase 4: Word recognition. Phase 5: Creative audio. Phase 6: Cross-modal transfer.

### Next Steps
- Audio difficulty progression: bump to d=2 once d=1 shows improvement
- Phase 3 prep: source phoneme/letter audio samples (Common Voice, LibriSpeech)
- Image domain: richer visual tokens, multi-class tasks, image→text via TextGen
- Match text domain depth: multiple difficulty levels, curriculum progression, benchmark tracking

### New Domains
- Coding domain: expression evaluation, code completion
- Game library expansion (see P11)

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- **WM compression — bloom filter for sequence index** (Phase 1): Replace `_token_pos_sequences` set[int] values with bloom filters. Expected ~10-20x memory reduction on sequence index. Preserves all query patterns (positional intersection, co-occurrence). Trade-off: ~1% false positive rate (negligible impact on channel accuracy), can't enumerate members (need candidate-based intersection). Test plan: (1) Profile current memory usage of sequence index at 45K nodes, (2) Implement bloom filter variant of `_token_pos_sequences`, (3) Compare memory, query speed, and channel accuracy at multiple WM scales, (4) Validate MSI/CLS unchanged. Consider cuckoo filter alternative (supports deletion, better space efficiency). Hybrid approach: keep `_token_sequences` (unpositioned) as exact sets for candidate generation, compress only positional index.
- **WM compression — modular architecture** (Phase 2, after bloom filter validated): Split WM into domain modules (math, language, facts, fiction, etc.) loadable on demand. Reduces active memory, enables parallel growth. Design questions: module boundary detection (topic clustering vs manual), cross-module query (meta-index of shared tokens), module selection during inference (AN-directed or automatic). Discuss architecture in detail before implementation.
- Expand MSI to include TextGen quality metrics
- Automated regression suite: run after every commit
- Experiment runner with config files
- Corpus growth automation (scheduled Gutenberg/wiki collection)
- Scale testing: 10K, 100K, 1M pre-teaching, memory footprint tracking
- **Game score tracking system**: Persistent score logs per game type, trend visualization across sessions
- **CL Robustness experiment**: train AN once at 50 eps, grow WM incrementally, measure performance at each WM size

### Validated
- **MSI+CLS automation** (S40): Both benchmarks run automatically after every training run.

---

## Priority 7 — Multi-Agent & Self-Play

### Next Steps
- **Self-play arena**: Two AN instances competing in games. Score tracking, strategy emergence.
- Validate TextFidelity under-writing fix in full training run
- Live Llama validation: confirm offline grades translate to live improvement
- Shared world building: multiple agents contributing to shared WM
- Multi-agent targets (Mistral, Gemma, Phi via ollama)

### Validated
- **Scaffold reduction for Llama conversation** (S40): 4-phase curriculum. `--with-llama` flag.

---

## Priority 8 — Public Benchmarks

### Next Steps
- **StreamingQA**: baselined (S37) — 83.3% final accuracy, zero forgetting (BWT=0%)
- CLUTRR: re-measure after training run with Kinship in training domains
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

### Validated
- **CLUTRR training integration** (S40): KinshipReasoningEnv(d=3) added to training domains.

---

## Priority 9 — Cooperation & Integrity

### Next Steps
- Phase 3: Self-play with two AN instances at different WM levels
- Phase 5: Symmetric self-play — nuanced competency detection
- Reputation-based partner selection in more complex scenarios

### Validated
- CooperativeAcquisitionEnv, SourceEvaluationEnv, confidence-weighted absorption (S38-40).

---

## Priority 10 — External Research & Integration

### Key Papers (reviewed S39)
- **DRIFT** (Sun et al., 2026): Task-free continual graph learning. Validates Labyrinth's approach.
- **NeSyBiCL** (Banayeeanzade & Rostami, 2025): System 1/2 split validates WM+AN architecture.
- **CCKS** (2026): Cautious knowledge sharing for multi-agent RL.
- **Knowledge Graphs as Grounded World Models** (2026): Direct parallel to WM token graph.

---

## Priority 11 — Integration & Sandbox

### Next Steps
- **Cross-domain transfer tracking**: Does reading fiction improve TextPred, TopicCont, or other benchmarks? Measure after training with literary envs.
- **Game expansion (continued)**: Crosswords, constraint satisfaction, Othello, resource management, cooperative games, creative games. Multiple difficulty levels per game.
- Variable-width sandbox options: expand beyond 5 per page
- Periodic sandbox observation: re-run after every few sessions
- **Train on ReadingComprehension + LiteraryUnderstanding**: Include in training domains. Track accuracy improvement and WM-advantage delta.

### Validated
- **Human chat interface** (S39): `scripts/chat_sandbox.py`. Interactive REPL, transcript logging.
- **Book library** (S42): 25 fiction titles from Gutenberg, chapter-segmented JSON. 3.1M tokens, 854 chapters, 10 genres. `scripts/fetch_gutenberg.py`.
- **Literary curriculum** (S42): ReadingComprehensionEnv (recall) + LiteraryUnderstandingEnv (inference). Baseline: ReadComp 36% guided, LitUnd ~20%.
- **Sandbox library page** (S42): Browse books chapter by chapter, absorb to WM. Position persists.
- **Sandbox game menu** (S42): 9 game types (math, facts, sudoku, scramble, pattern, oddoneout, connect4, snake, tamagotchi). Paginated menu, per-game score tracking.

---

## Creative Domains (Cross-Priority)

Creative environments serve a cross-cutting goal: **self-directed experiences that enrich WM in ways structured training cannot**. Evaluation is exploration breadth and cross-domain transfer, NOT output quality.

### Planned
- **StoryEnv** (P3/P11): narrative construction, transfer to TopicCont/TextPred
- **CompositionEnv** (P5): audio pattern creation, transfer to AudioListen/AudioMorse
- **CanvasEnv** (P5): visual composition, transfer to image classification
- **PuzzleGenEnv** (P4): problem creation, transfer to problem solving
- **MetaLearningEnv** (P4/P6): self-directed curriculum selection

### Intrinsic Motivation Signals
- Novelty (WM node existence), Competence (confidence trajectory), Curiosity (prediction error), Coverage (WM expansion)
- Infrastructure exists in WM + AN confidence head. Needs environments that use these as reward.

---

## Anticipated Hard Challenges

| Challenge | Severity | Status |
|-----------|----------|--------|
| WM graph traversal cost (45K nodes) | High | Probabilistic thinning (7-12x). Training decoupled. |
| Sequence index growth (unbounded) | High | Bloom filter compression planned (P6) |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| Retrieved candidate comparison | Medium | Binary comparison architecture planned (P4) |
| Contradictory information | Medium | Recency partially addresses |
| Token granularity (multi-word, homonyms) | Medium | Unaddressed |
| AN base competency (zero at empty WM) | Medium | P4 signal recognition planned |
| Domain dilution (more domains = less impact) | Medium | Phased curriculum helps |

---

## Continuous Items
- Grow TextGen corpus toward 5M+ tokens (fiction focus)
- Game library expansion
- Periodic sandbox observation
- MSI + CLS after every significant change
- Game score tracking across sessions
- CL Robustness tracking: fixed AN budget + growing WM
- Benchmark/reward audit after adding new environments
