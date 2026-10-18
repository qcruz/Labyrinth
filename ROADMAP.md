# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 1.81** (post-migration, needs retraining) | Math 97.6% | Facts 45.3% | Category 48.8% | Sequence 50.0% | TextPred 55.2% | TopicCont 97.4% | Calibration 49.3% | GapDetect 44.8%

**CLS: +62.0 pp** | 4 STRONG CL, 3 MODERATE CL | 7/7 domains show CL benefit | 7/7 above 50% at leading WM

**Previous best MSI: 4.41** (pre-optionState migration). MC envs regressed due to interface change — AN needs retraining on optionState workflow.

**Training:** 30 domains, phased curriculum (core-only first half, all domains second half). Minimal training WM (~242 nodes). Full leading WM (45K nodes, 2.8M edges) for benchmarks. TextGen corpus: 1.68M tokens (43K seqs, incl. 10 books).

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- **Full training run + MSI/CLS** to validate optionState migration (MC envs regressed to ~50% — need retraining on new interface)
- **Increase difficulty/variety** for Calibration and TextPred (prepared but untested)
- **Migrate remaining old-style envs**: GapDetect, TopicCont still use flat `Environment` base. Consider ControlEnv migration.
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — batch decay implemented (S39, 4.8x speedup), probabilistic thinning (S41, 7-12x). Further: lazy decay on read.
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.
- **Research & evaluate new control tokens** (CONTINUOUS): Maintain candidate list. Current candidates: `selfAssess`, `textOutput`, `audioOutput`, `imageOutput`, `rankOptions`.

### Known Gaps
- **MC env regression post-optionState**: FactsQA/Category/Sequence at ~50% on MSI (were 100%). Needs retraining.
- **Training WM vs Leading WM accuracy gap**: Small WM gives 100%, large WM drops to 80-86%. Retrieval noise.
- **Generation gap: 67pp**: TextGen generates statistical continuations, not answers.
- **AN zero base competency**: 16.3% at empty WM = random. Signal recognition (P4) aims to fix.
- **Calibration/GapDetect inconsistent**: 33-73% across variants. Migrated to ControlEnv (S41), untested.
- GapDetect, TopicCont still use old flat `Environment` base — migration candidates.

### Validated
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
- **TextGen corpus expansion** (fiction focus): 20+ Gutenberg novels, chapter-segmented, target 5M+ tokens. Diverse eras/styles (classic, gothic, adventure, romance, sci-fi, humor, fable, myth).
- **Dialogue corpus**: Conversation-heavy texts (plays, dialogue-rich novels) for conversational ability.
- **TextGen architecture scaling** (future): Current 2L/4h/128d → evaluate 4L/8h/256d. Benchmark PPL on held-out fiction.
- **TextGen buildout phases**: 1) Corpus expansion, 2) Architecture evaluation, 3) Full retrain, 4) Dialogue/narrative fine-tuning, 5) Generation quality evaluation.
- Review/edit environment: train AN to evaluate TextGen output and re-prompt
- **Human chat interface**: built (S39). Baseline: incoherent (untrained on conversation).
- Llama chat as sandbox option

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Measured through benchmarks.

### Next Steps
- **AN signal recognition environment**: Present raw token sequences with embedded patterns (repetition, arithmetic progressions, symmetry, anomalies, outliers). AN identifies signal vs noise. No WM needed — pure AN pattern detection. Particularly powerful as a general transferable capability.
- **Novelty search training**: Train AN to seek and engage with novel content. Low confidence = novelty signal. Pairs with reading curriculum — AN should *want* new content because it's novel.
- **Pattern types**: Repetition detection, sequence prediction (without WM), symmetry/asymmetry, statistical anomaly, temporal patterns.
- **Bootstrap test**: Can a signal-trained AN build a useful WM from scratch by choosing what to absorb?
- **Measure**: AN base competency at empty WM should rise above random (currently 16.3%).
- TextPred improvement: now in training, richer WM text should help
- **CL Robustness tracking**: measure insight at fixed AN budget across growing WM sizes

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
- **Literary curriculum & reading room**: Agent browses books chapter by chapter. Each chapter read permanently updates leading WM. Agent decides: next_chapter / switch_book / go_home via optionState. Track book/genre preferences.
- **Reading comprehension environment**: After reading, test recall — character names, plot events, relationships, settings. MC format via optionState.
- **Literary understanding environment**: Inference questions — why did X happen, what follows, what would character do. Deeper comprehension.
- **Book library**: 20+ fiction titles from Gutenberg, chapter-segmented. Diverse eras/styles.
- **Game expansion**: Logic puzzles (sudoku, crosswords, constraint satisfaction), strategy games (Connect 4, Othello, resource management), cooperative games (shared-goal puzzles), creative games (pattern design, open-ended construction). Multiple difficulty levels per game.
- **Sandbox game menu**: Expand game page into sub-categories. Agent picks game type, plays. Track top scores per game over time.
- **Cross-domain transfer tracking**: Does reading fiction improve TextPred, TopicCont, or other benchmarks?
- Variable-width sandbox options: expand beyond 5 per page
- Periodic sandbox observation: re-run after every few sessions

### Validated
- **Human chat interface** (S39): `scripts/chat_sandbox.py`. Interactive REPL, transcript logging.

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
| Sequence index growth (unbounded) | High | Needs compression |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| Retrieved candidate comparison | Medium | Architecture blocker for P3 |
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
