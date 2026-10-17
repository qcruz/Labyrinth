# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**MSI: 4.41** | Facts 100% | Math 98.9% | Category 100% | Sequence 100% | Calibration 98.3% | GapDetect 69.4% | TextPred 18.0% | TopicCont 98.9%

**CLS: +63.7 pp** | 5/7 STRONG CL, 1 MODERATE (Calibration), 1 WEAK (TextPred) | 7/7 domains show CL benefit

**Training:** 30 domains (incl. CoopAcq, Kinship, SourceEval + TextFidelity + LlamaConv phased), interleaved. TextGen corpus: 1.68M tokens (43K seqs, incl. 10 books).

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- **Control Token Architecture migration** (S40 design spec): Migrate ALL environments from mixed content+control option sets to control-only options. Content moves to context buffer, acted on by control tokens. See CLAUDE.md "Action Space Design" for full spec. Migration phases:
  1. Build `ControlEnv` base class with universal control token handling, buffer management, step limits, and safeguards
  2. Prototype on ONE environment (SourceEvaluationEnv) — control-only options, validate training works
  3. Migrate workflow envs (TextFidelity, LlamaConversation, LlamaInteraction, CoopAcq, TextReview, TextProd, FactsGen, MathGen)
  4. Add `optionState` control token for multiple-choice envs (FactsQA, Category, Sequence, etc.)
  5. Full training run + MSI/CLS to validate no regression
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — batch decay implemented (S39, 4.8x speedup), neighbor index rebuild on load fixed. Further: lazy decay on read (compute accumulated decay per-edge on access instead of global sweep).
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.
- Factual corpus enriched (S37+S39, 513 factual seqs). Retrain TextGen to test effect on generation gap.
- **Research & evaluate new control tokens** (CONTINUOUS): Maintain a candidate list of potential control tokens. Evaluate each by: (a) how many environments it would apply to, (b) whether existing tokens can already accomplish the same thing, (c) training cost to introduce. Current candidates: `selfAssess`, `textOutput`, `audioOutput`, `imageOutput`, `rankOptions`. Add candidates as needs emerge. Introduce only after validation that existing vocabulary is insufficient.

### Known Gaps
- **Generation gap: 67pp** (100% option selection vs 33% text generation). TextGen doesn't produce answer tokens — generates statistical continuations instead.
- TextReview improved to 75% decision accuracy (S38), but never regenerates (0% regen rate). Needs scaffold reduction for reject behavior.
- AN has zero base competency at empty WM (21.1% ≈ random). Is this fundamental?
- **TextPred: 18% → 52% with books + neighbor fix** (S39). Root cause was missing vocab + broken neighbor index on checkpoint load. Needs retraining to validate with full corpus WM.
- **GapDetect plateaued at 69%** despite being in training. May need curriculum or env tuning.
- StreamingQA: enriched WM noise drops accuracy (83→47%). BWT positive (+8.3%) = genuine compounding, but base accuracy suffers.
- **Mixed content+control options** (identified S40): AN ignores control tokens when competing with content tokens in flat option space. Content tokens have richer WM signal and dominate softmax. Control token architecture migration will fix this.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

### Next Steps
- Medium-difficulty compounding test: re-test at scale on logical extrapolation (60-80% baseline)
- TextReview confidence signal: wired in (S37), needs training run to validate. Confidence quantized to low/med/high context tokens.
- Error correction via AN control token: AN learns `absorb` action to reinforce correct answers into WM (not automatic write-back — AN must decide when to write). Scaffold reduction approach: train absorb as control token through reward signal.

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
- Audio difficulty progression: bump to d=2 once d=1 shows improvement
- Phase 3 prep: source phoneme/letter audio samples (Common Voice, LibriSpeech)
- Update environments to offer variable option counts (not all hardcoded to 5)
- Image domain: richer visual tokens, multi-class tasks, image→text via TextGen
- Run full training `--eps 200` with 27 domains + corpus WM, re-run Lullaby benchmark (deferred to training run)

### New Domains
- Coding domain: expression evaluation, code completion
- Game library expansion (CONTINUOUS)

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- Expand MSI to include TextGen quality metrics
- Automated regression suite: run after every commit
- Experiment runner with config files
- Corpus growth automation (scheduled Llama/wiki collection)
- Scale testing: 10K, 100K, 1M pre-teaching, memory footprint tracking
- **CL Robustness experiment**: train AN once at 50 eps, grow WM incrementally, measure performance at each WM size

### Validated
- **MSI+CLS automation** (S40): Both benchmarks run automatically after every training run via `train_leading_model.py`. Skip with `--no-benchmark`.

---

## Priority 7 — Multi-Agent & Control Tokens

### Next Steps
- Validate TextFidelity under-writing fix (cutoff 0.5 + write reward) in full training run
- Live Llama validation: confirm offline grades translate to live improvement
- Shared world building: multiple agents contributing to shared WM
- Multi-agent targets (Mistral, Gemma, Phi via ollama)

### Validated
- **Scaffold reduction for Llama conversation** (S40): 4-phase curriculum in `LlamaConversationEnv` — Phase 1 content-only (auto-submit), Phase 2 adds `<submit>`, Phase 3 adds `<absorb>`, Phase 4 full controls. `--with-llama` flag in training script. Follows same pattern validated in TextFidelity (S34).

---

## Priority 8 — Public Benchmarks

### Next Steps
- **StreamingQA**: baselined (S37) — 83.3% final accuracy, zero forgetting (BWT=0%), +2.2% forward transfer
- CLUTRR: re-measure after training run with Kinship in training domains (baseline: 2-hop 68%, 3-hop 64%)
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

### Validated
- **CLUTRR training integration** (S40): KinshipReasoningEnv(d=3) added to training domains. No benchmark-specific WM data — AN learns composition from training exposure + whatever the WM has from natural data.

---

## Priority 9 — Cooperation & Integrity

### Next Steps
- Phase 3: Self-play with two AN instances at different WM levels — each evaluates other's competency, Llama judges accuracy
- Phase 4: Confidence-weighted absorption — source eval score modulates WM edge strength on absorb
- Phase 5: Symmetric self-play — similar-level agents, nuanced competency detection
- Reputation-based partner selection in more complex scenarios

### Validated
- CooperativeAcquisitionEnv: built (S38), added to training (27 domains). Agent detects gaps → acquires from LLM → absorbs → verifies.
- **SourceEvaluationEnv** (S40): Rebuilt on `ControlEnv` base (control-only options). AN picks from `absorb`/`skip`/`review`/`retrieve`/`submit` — no content tokens in option space. Confidence-weighted absorption wired: `an.last_confidence → weight_multiplier`. Pre-training: 58% decision accuracy, weak source discrimination. Post-200eps: 64% accuracy, skip prob on unreliable 0.42 vs reliable 0.32 — signal developing.
- **Confidence-weighted absorption** (S40): Wired across 5 envs (CoopAcq, LlamaInteraction, LlamaConversation, TextFidelity, SourceEval). AN confidence head → `observe_sequence(weight_multiplier=confidence)`. Floor at 0.1 to prevent zero-weight edges.

---

## Priority 10 — External Research & Integration

Track published research: continual learning, graph neural networks, sparse retrieval, neuro-symbolic integration, cooperative multi-agent learning.

### Key Papers (reviewed S39)
- **DRIFT** (Sun et al., 2026): Task-free continual graph learning benchmark. Key finding: CL methods that rely on task boundaries degrade badly in task-free streaming — Labyrinth's task-free interleaved training is architecturally aligned with this direction.
- **NeSyBiCL** (Banayeeanzade & Rostami, 2025): Hybrid neuro-symbolic CL with System 1 (neural) + System 2 (symbolic reasoner). Symbolic component immune to forgetting. Very close to Labyrinth's WM(symbolic)+AN(neural) split — validates the architecture.
- **CCKS** (2026): Consensus-based Communication and Knowledge Sharing for multi-agent RL. Agents share positive and negative knowledge cautiously — relevant to P9 cooperative acquisition.
- **Continual Graph Learning Survey** (Yuan et al., 2026): Benchmarks 10 methods across 5 datasets. Check for WM optimization techniques (graph condensation, topology-aware replay).
- **Knowledge Graphs as Grounded World Models** (2026): KGs as neuro-symbolic world models — direct parallel to WM token graph.
- **Concept-Grounded World Models (CGWM)**: Symbolic transition systems on interpretable abstract concepts, grounded via encoder. Relevant to WM compact state design.

### Actionable Insights
- Labyrinth's WM+AN architecture is validated by NeSyBiCL's System 1/2 split
- DRIFT's task-free streaming benchmark could be adapted as an external evaluation
- Graph condensation techniques from CGL survey may address WM traversal cost (P1 blocker)
- CCKS cautious knowledge sharing pattern applicable to multi-agent WM (P9)

---

## Priority 11 — Integration & Sandbox

### Next Steps
- Variable-width sandbox options: expand beyond 5 per page
- Periodic sandbox observation: re-run after every few sessions
- Richer WM content: ingest books, articles for signal variety

### Validated
- **Human chat interface**: built (S39) as `scripts/chat_sandbox.py`. Interactive REPL, TextGen+WM pivot candidates, full transcript logging with token probabilities. Baseline: incoherent (untrained on conversation).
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
