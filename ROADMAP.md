# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 1.55** (S44, moderate WM) | Math 49.2% | Facts 50.0% | Category 50.0% | Sequence 50.0% | TextPred 25.1% | TopicCont 49.5% | Calibration 30.3% | GapDetect 9.9%

**CLS: +52.3 pp** (S44) | 4 STRONG CL, 2 MODERATE, 1 NEGATIVE | 6/7 domains show CL benefit

**CLS at leading WM (45K):** Math 100% | Facts 100% | Category 100% | Sequence 100% | TextPred 62% | Calibration 44% | GapDetect 16%

**Previous best MSI: 4.41** (pre-optionState migration, per-domain trained). Current MSI evaluated at moderate WM (~400 nodes) — core domains hit 100% at full/leading WM but ~50% at moderate. MSI sweep should use leading WM for accurate headline numbers.

**Training:** 33 domains, progressive scaffold (4-phase controls + 4-tier domains). Minimal training WM (~242 nodes). Full leading WM (45K nodes, 2.8M edges) for benchmarks. TextGen corpus: 2.56M tokens (78K seqs, incl. 18 books).

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- **Investigate 50% cap at moderate WM in multi-domain training**: FactsQA/Category/Sequence showed 50% at moderate WM (420 nodes) in S44 MSI sweep, but 100% at full/leading WM in CLS. May be domain interference or insufficient WM content at moderate scale.
- **Run MSI sweep at leading WM scale**: Current MSI uses moderate WM (~400 nodes) which underreports. Leading WM gives 100% on 4 core domains — need MSI at that scale for accurate headline number.
- **Benchmark performance on leading WM**: TextPred/CLS very slow despite batch decay + thinning. Investigate whether thinning is actually applied during benchmark eval, profile hot paths.
- **Increase difficulty/variety** for Calibration and TextPred (prepared but untested)
- **Migrate remaining old-style envs**: GapDetect, TopicCont still use flat `Environment` base. Consider ControlEnv migration.
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — batch decay implemented (S39, 4.8x speedup), probabilistic thinning (S41, 7-12x). Further: lazy decay on read.
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.
- **Research & evaluate new control tokens** (CONTINUOUS): Maintain candidate list. Current candidates: `selfAssess`, `textOutput`, `audioOutput`, `imageOutput`, `rankOptions`.

### Known Gaps
- **GapDetect regression**: -8pp at leading WM (24%→16%). Still on old flat Environment base — ControlEnv migration candidate. Investigate whether scale or training changes caused this.
- **Generation gap: 67pp**: TextGen generates statistical continuations, not answers.
- **AN zero base competency**: 16.3% at empty WM = random. Signal recognition (P4) aims to fix.
- **Calibration/GapDetect inconsistent**: 33-73% across variants. Migrated to ControlEnv (S41), untested.
- GapDetect, TopicCont still use old flat `Environment` base — migration candidates.

### Validated
- **WM scale fix — full training validated** (S44): CLS +52.3pp (was +16.3pp). 4 STRONG CL domains at 100% on leading WM. Four bugs fixed (S43): placeholder poisoning, recency-biased pivots, activation-polluted candidates, control token zeroing. Channel 13 (seq_cooc) added. TextPred 0.2%→62%.
- **Full training with progressive scaffold** (S44): 33 domains, 200 eps, 4-phase controls, 4-tier domains. Training time ~10min. MSI+CLS auto-run.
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
- **Expand to all training domains**: Integrate 14-channel WM + submit-based content selection + partial attempt reward across all 33 domains. Validate optionState→submit workflow emerges in each.
- **Gradually unbind step limits**: Currently 3-4 steps/round forces tight workflow. Expand toward unbounded episodes so the AN learns to allocate its own step budget. Track whether query usage emerges when step budget allows query→optionState→submit.
- **Train query→optionState→submit sequence**: With workflow stable, the AN should discover that queries before optionState improve accuracy. Monitor query usage emergence.
- **AN-directed retrieval (Phase 2)**: Query tokens implemented (S45). Three query types (direct/compare/sequence) enrich context buffer. AN currently skips them — needs training at larger scale to discover accuracy benefit.
- **Equivalence chaining** (builds on compare): Chain comparisons to verify multi-step equivalences (3+3=6, 3+6=9, therefore 3+3+3=9). d2 compound math at ~10% confirms this needs explicit support.
- **Measure**: AN base competency at empty WM should rise above random (currently 19% on signal tasks).
- TextPred improvement: now in training, richer WM text should help
- **CL Robustness tracking**: measure insight at fixed AN budget across growing WM sizes

### AN-Directed Retrieval — Phased Plan

Transition from pre-computed WM channels to AN-directed queries. Goal: the AN learns to extract what it needs from the WM directly, making the system scale-invariant (local queries don't depend on global WM size).

**Phase 1 (current):** 13 pre-computed channels. AN uses `retrieve` to enrich context. WM computes all signals.

**Phase 2 (active):** Add specialized query control tokens alongside existing channels:
- `query_direct` — AN picks a token, WM returns top-K neighbors + edge weights into result buffer
- `query_compare` — AN picks two tokens, WM returns comparison vector (from S43 Option A)
- `query_sequence` — AN picks a token + context, WM returns positional co-occurrence hits
- Result buffer: fixed-size tensor (e.g. K×4: token_embedding, edge_weight, frequency, recency) appended to context
- Pre-computed 13 channels remain as fast default — AN can ignore queries and use channels alone
- Training: introduce all query tokens, measure if AN learns to use them productively

**Phase 3 (future):** As AN masters query tokens, measure channel usage. Channels the AN ignores in favor of direct queries can be dropped. AN drives its own retrieval strategy.

**Phase 4 (target):** Primary signal comes from AN-directed queries. Only minimal pre-computed signals remain (embeddings, basic coverage). The AN is its own retrieval engine. WM is a passive data store.

**Key insight:** Pre-computed channels are globally-scoped (must work at every WM size). AN-directed queries are locally-scoped (ask about specific tokens/neighborhoods). Local queries are inherently scale-invariant — "top 5 neighbors of X" is the same answer at 1K or 1M nodes.

### Validated
- **Control token ID channel** (S45): 14th WM channel with fixed per-token value. Solved control token indistinguishability (L2=0.0 → unique signals). AN stably discovers optionState→submit workflow.
- **Submit-based content selection** (S45): optionState loads content to context, submit selects via AN logits. Content never competes with controls in action space.
- **Partial attempt reward** (S45): +0.2 base for any content selection. Makes workflow always net positive at random accuracy. Standard in ControlEnv base class.
- **ExplorationEnv** (S45): Foundational novelty-seeking env. Rewards action diversity.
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
- **WM modular architecture** (paused — S44 testing showed merge overhead > query time): Embedding k-means gives balanced modules, but merge cost dominates. Masked-query approach (query full WM with node mask, no copying) is the promising direction when revisited.
- **Unbounded WM scaling blockers** (S44 analysis): Two hard blockers for 500K+ nodes: (1) edge memory — 100M edges × 400B = 40GB, needs compact storage or edge cap per node; (2) decay iteration — `_apply_decay` iterates ALL edges every 100 seqs, needs lazy decay (decay on read using timestamp delta). Medium concerns: sequence index memory (bloom filters), hub node degree (pre-sorted neighbor caches), checkpoint size (incremental saves).
- **WM bloom filter compression** (deferred — memory optimization): Replace `_token_pos_sequences` set[int] with bloom filters for ~10-20x memory reduction. Not a speed improvement (candidate-based intersection is slower than set intersection). Revisit when WM exceeds 100K+ nodes and memory becomes a constraint.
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
