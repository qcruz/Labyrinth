# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 1.81** (post-migration, needs retraining) | Math 97.6% | Facts 45.3% | Category 48.8% | Sequence 50.0% | TextPred 55.2% | TopicCont 97.4% | Calibration 49.3% | GapDetect 44.8%

**CLS: +62.0 pp** | 4 STRONG CL, 3 MODERATE CL | 7/7 domains show CL benefit | 7/7 above 50% at leading WM

**Previous best MSI: 4.41** (pre-optionState migration). MC envs regressed due to interface change — AN needs retraining on optionState workflow.

**Training:** 30 domains, phased curriculum (core-only first half, all domains second half). Minimal training WM (~242 nodes). Full leading WM (45K nodes, 2.8M edges) for benchmarks. TextGen corpus: 1.68M tokens (43K seqs, incl. 10 books).

---

## Priority 1 — Literary Curriculum & Reading

Build a literature-based education, training, and evaluation pipeline. Fiction focus — diverse eras, styles, genres to stimulate creative development.

### Next Steps
- **Reading comprehension environment**: After reading a book/chapter, test recall — character names, plot events, relationships, settings. MC format via optionState.
- **Literary understanding environment**: Inference questions — why did X happen, what follows from Y, what would character do. Tests deeper comprehension beyond recall.
- **Book library**: Curate 20+ fiction titles from Project Gutenberg spanning eras/styles (classic, gothic, adventure, romance, sci-fi, humor, fable, myth). Process into chapter-segmented format for incremental reading.
- **Initial testing**: Load current leading model, run literary curriculum against existing WM (which has 10 books absorbed). Measure baseline recall/comprehension before any new training.
- **Sandbox reading room** (feeds into P11): Agent browses books chapter by chapter. Each chapter read permanently updates leading WM. Agent decides: next_chapter / switch_book / go_home via optionState. Track which books and genres the agent gravitates toward.
- **Cross-domain transfer tracking**: Does reading fiction improve TextPred, TopicCont, or other benchmarks? Measure before and after book absorption.

---

## Priority 2 — Sandbox Expansion & Game Library

The agent strongly prefers games (99.5% greedy, 94.5% stochastic). Expand game options to observe preference differentiation. Add new sandbox pages for richer self-directed experience.

### Next Steps
- **Logic puzzles**: Sudoku (grid completion), crossword-style (word from clues), logic grid puzzles (constraint satisfaction). Multiple difficulty levels.
- **Strategy games**: Simple board games (Connect 4, Othello), resource management, planning-horizon tasks.
- **Cooperative games**: Two-agent coordination tasks, shared-goal puzzles.
- **Creative games**: Pattern design, sequence composition, open-ended construction.
- **Sandbox game menu**: Expand game page into sub-categories. Agent picks game type, then plays. Track top scores per game type over time across sessions.
- **Reading room in sandbox**: Books available as sandbox option (see P1). Agent chooses to read, WM permanently updated.
- **Automated agent interactions & self-play**: Two AN instances competing in games. Score tracking across sessions. Observe emergent strategies.
- **Preference analysis**: After expansion, run sandbox observations. Which game types does the agent prefer? Does preference change with training?

---

## Priority 3 — TextGen Corpus & Architecture

Grow the corpus with fiction focus. Prepare for next TextGen training cycle.

### Next Steps
- **Gutenberg fiction collection**: Download 20+ public domain novels. Process into tokenized sequences. Focus on variety — different centuries, genres, prose styles.
- **Chapter-segmented format**: Books stored as ordered chapters for incremental WM absorption and reading curriculum.
- **Corpus target**: 5M+ tokens (current: 1.68M). Heavy fiction bias to develop narrative/creative signal.
- **TextGen architecture scaling** (future): Current 2L/4h/128d → evaluate 4L/8h/256d. Benchmark perplexity on held-out fiction.
- **Dialogue corpus**: Conversation-heavy texts (plays, dialogue-rich novels) for conversational ability development.
- **Training pipeline**: Once corpus is built, retrain TextGen and measure PPL improvement (current baseline: PPL 13).

### TextGen Buildout Phases
1. **Corpus expansion** — 20+ fiction books, chapter-segmented, 5M+ tokens
2. **Architecture evaluation** — benchmark current vs scaled model on new corpus
3. **Retrain** — full corpus training with best architecture
4. **Fine-tuning** — dialogue/narrative structure specialization
5. **Evaluation** — perplexity on held-out fiction, coherence scoring, generation quality in sandbox

---

## Priority 4 — AN Signal Recognition & Novelty

Give the AN intrinsic pattern/signal recognition capability independent of WM content. The AN should have minimal base ability to bootstrap its own WM building from scratch.

### Next Steps
- **Signal recognition environment**: Present raw token sequences with embedded patterns (repeating subsequences, arithmetic progressions, symmetry, anomalies, outliers). AN identifies which option contains the "signal" vs noise. No WM needed — pure AN pattern detection. Could be particularly powerful as a general capability.
- **Novelty search training**: Train AN to seek and engage with novel content. Low confidence on new input = novelty signal. Pairs with reading curriculum — AN should *want* new chapters because they're novel.
- **Pattern types to train**: Repetition detection, sequence prediction (without WM), symmetry/asymmetry, statistical anomaly, temporal patterns.
- **Measure**: AN base competency at empty WM should rise above random (currently 16.3%). Signal recognition should give the AN transferable skills that work across domains.
- **Bootstrap test**: Can an AN trained on signal recognition build a useful WM from scratch by choosing what to absorb?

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
- Game library expansion (see P2)

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- Expand MSI to include TextGen quality metrics
- Automated regression suite: run after every commit
- Experiment runner with config files
- Corpus growth automation (scheduled Gutenberg/wiki collection)
- Scale testing: 10K, 100K, 1M pre-teaching, memory footprint tracking
- **CL Robustness experiment**: train AN once at 50 eps, grow WM incrementally, measure performance at each WM size
- **Game score tracking system**: Persistent score logs per game type, trend visualization across sessions

### Validated
- **MSI+CLS automation** (S40): Both benchmarks run automatically after every training run via `train_leading_model.py`. Skip with `--no-benchmark`.
- **Phased curriculum** (S41): Core domains first half, all domains second half. Default for training.
- **Decoupled WM** (S41): Minimal training WM (~242 nodes) for speed. Full leading WM for benchmarks.

---

## Priority 7 — Multi-Agent & Self-Play

### Next Steps
- **Self-play arena**: Two AN instances at different training levels competing in games. Score tracking, strategy emergence.
- Validate TextFidelity under-writing fix (cutoff 0.5 + write reward) in full training run
- Live Llama validation: confirm offline grades translate to live improvement
- Shared world building: multiple agents contributing to shared WM
- Multi-agent targets (Mistral, Gemma, Phi via ollama)

### Validated
- **Scaffold reduction for Llama conversation** (S40): 4-phase curriculum. `--with-llama` flag.

---

## Priority 8 — Public Benchmarks

### Next Steps
- **StreamingQA**: baselined (S37) — 83.3% final accuracy, zero forgetting (BWT=0%), +2.2% forward transfer
- CLUTRR: re-measure after training run with Kinship in training domains (baseline: 2-hop 68%, 3-hop 64%)
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

### Validated
- **CLUTRR training integration** (S40): KinshipReasoningEnv(d=3) added to training domains.

---

## Priority 9 — Cooperation & Integrity

### Next Steps
- Phase 3: Self-play with two AN instances at different WM levels
- Phase 5: Symmetric self-play — similar-level agents, nuanced competency detection
- Reputation-based partner selection in more complex scenarios

### Validated
- CooperativeAcquisitionEnv, SourceEvaluationEnv, confidence-weighted absorption (S38-40).

---

## Priority 10 — External Research & Integration

Track published research: continual learning, graph neural networks, sparse retrieval, neuro-symbolic integration, cooperative multi-agent learning.

### Key Papers (reviewed S39)
- **DRIFT** (Sun et al., 2026): Task-free continual graph learning. Validates Labyrinth's task-free interleaved approach.
- **NeSyBiCL** (Banayeeanzade & Rostami, 2025): System 1/2 split validates WM+AN architecture.
- **CCKS** (2026): Cautious knowledge sharing for multi-agent RL. Relevant to P9.
- **Knowledge Graphs as Grounded World Models** (2026): Direct parallel to WM token graph.

---

## Priority 11 — Integration & Sandbox

### Next Steps
- Variable-width sandbox options: expand beyond 5 per page
- Reading room (see P1): books available as sandbox activity
- Game expansion (see P2): more game types, score tracking
- Periodic sandbox observation: re-run after every few sessions

### Validated
- **Human chat interface** (S39): `scripts/chat_sandbox.py`. Interactive REPL, transcript logging.

---

## Known Gaps & Technical Debt

- **MC env regression post-optionState**: FactsQA/Category/Sequence at ~50% on MSI (were 100%). Needs retraining.
- **Training WM vs Leading WM accuracy gap**: Small WM gives 100%, large WM drops to 80-86%. Retrieval noise.
- **Generation gap: 67pp**: TextGen generates statistical continuations, not answers.
- **AN zero base competency**: 16.3% at empty WM = random. P4 signal recognition aims to fix.
- **Calibration/GapDetect inconsistent**: 33-73% across variants. Migrated to ControlEnv (S41), untested.
- GapDetect, TopicCont still use old flat `Environment` base — migration candidates.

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
