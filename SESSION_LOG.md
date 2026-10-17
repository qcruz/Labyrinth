# Session Log

Reverse chronological — newest first. Sessions 1-26 archived in `docs/session_archive.md`.

---

### 2026-10-16 (Session 37) — P1→P8: Full-Loop Benchmark, TextGen Checkpointing, Corpus Growth

**Full priority cycle: P1 (full-loop benchmark), P2 (confidence in TextReview), P3 (corpus growth), P4 (insight training), P8 (StreamingQA baseline)**

- **Full-loop benchmark built** (`experiments/full_loop_benchmark.py`): End-to-end WM+AN+TextGen pipeline evaluation. Baseline: **33% text generation vs 100% option selection** — 67pp generation gap. TextGen produces statistical continuations, not factual answers. TextReview at 0% (AN never learned accept/reject). TextProduction quality 0.994.

- **TextGen saved in checkpoints**: Added TextGen to `save_checkpoint`/`load_checkpoint`. No more 10+ minute retraining for benchmarks. Training script and observe_sandbox updated. Patched existing checkpoint with trained TextGen (loss=1.72).

- **TextGen corpus grown**: 171K → 201K tokens (+17%). Added 28 Wikipedia articles, 20 Llama texts, 500 math sequences. Now 5595 seqs from 4 sources.

- **Confidence signal in TextReview** (P2): Wired `an.last_confidence` into TextReview context as quantized tokens (low/med/high). Confidence vocabulary added to WM. Needs training run to validate.

- **Calibration + GapDetect added to training** (P4): Root cause of 49%/71% scores — these environments were benchmark-only, never trained. Now in interleaved training (24→26 domains).

- **StreamingQA baselined** (P8): With trained checkpoint — **83.3% final accuracy, zero backward transfer (BWT=0%), +2.2% forward transfer**. Q1/Q2 hit 100% after absorption. Strong CL demonstration.

- **Score function built**: `score_text_answer()` — general text answer scoring with exact match, early detection, precision, context hits, diversity.

- **Next session**: Run full training (`--eps 200`) with 26 domains to establish new baselines. Re-run MSI + CLS + full-loop benchmark. Continue P5 cycle.

---

### 2026-10-16 (Session 36) — P6→P11: Training Run, Bug Fixes, Project Review & Reorganization

**Multi-priority session: P6 (training/benchmarks), P7 (TextFidelity fix), P8 (StreamingQA), P9-P11 (review/research/sandbox), Project Review**

- **Lite training completed**: 24 domains × 50 eps interleaved in 21.7 min. TextGen loss 6.66→1.71 (PPL ~5.5). Checkpoint saved. RAM was never the issue from S35 — the AdvancedMathEnv infinite loop was the real blocker.

- **AdvancedMathEnv infinite loop fixed** (`src/environments/advanced_math.py`): Three `while len(distractors) < 6` loops could hang forever when answer near 0 (insufficient valid distractors in narrow range). Fixed with attempt cap (100) and wider random range (±10). Found via binary search — removing envs one at a time.

- **Progress logging infrastructure**: Added `log()` function to `train_leading_model.py` using direct file open/write/close to `/tmp/training_progress.log`. Python `-u` and `flush=True` insufficient when stdout piped. TextGen now reports per-epoch progress with ETA.

- **TextPredictionEnv + TopicContinuationEnv added to training** (22→24 domains). Topic continuation WM teaching data added.

- **TextFidelity under-writing fix** (`src/environments/text_fidelity.py`): Raised hard length cutoff 0.3→0.5, added immediate write reward (+0.05) for correct token matches.

- **StreamingQA environment + benchmark built**: 4 time periods with fictional articles/questions, sequential absorption protocol, measures backward/forward transfer.

- **Project review doc** (`docs/PROJECT_REVIEW_S36.md`): Comprehensive evaluation — progress, lessons learned, project hygiene, strategic path, milestones, creative vision.

- **Project reorganization**:
  - ROADMAP.md rewritten from 543→~150 lines (actionable items only, validated results removed)
  - MILESTONES.md created with 5 concrete milestones (S38, S42, S48, S55, S62)
  - CL Robustness defined as primary metric: minimal AN training + growing WM
  - Creative evaluation reframed: measure exploration breadth + cross-domain transfer, NOT output quality
  - Sessions 1-26 archived to `docs/session_archive.md`
  - `experiments/README.md` created as experiment index

- **Next session**: Start Milestone 1 work — run full training `--eps 200`, establish new MSI/CLS baselines. Continue P1 cycle.

---

### 2026-10-16 (Session 35) — P5: Audio Infrastructure & Lullaby Benchmark

**P5 — Multimodal Audio Expansion**

- **4 audio environments built**: AudioSimonEnv (sequential tone recall), AudioPitchEnv (reference clip matching, 4 difficulty modes), AudioMorseEnv (morse decode from waveform tokens — bridges audio→symbolic), Sandbox LISTENING page (browse/absorb/create audio clips).

- **Training integration complete**: All 4 audio envs (Listen, Simon, Pitch, Morse) added to `train_leading_model.py` as interleaved domains at d=1. Audio vocabulary + 100 training sequences added to WM build. Total training domains now 21+ (was 17).

- **Lullaby benchmark baseline (untrained AN)**: Discrimination 19%, TokenPrediction 3%, Reproduction 0%/2%, PatternCompletion 0%, TypeClassification 23%. All at or below random — confirms clean baseline with no information leakage.

- **MathGenEnv** added to training last session, confirmed integrated. AdvMath bumped to d=3. TextFidelity 4-phase curriculum integrated into interleaved loop.

- **Full training run blocked by memory pressure** (16GB RAM, heavy swapping). Deferred to dedicated session.

- **Next session**: Run full training (`--eps 200`) when memory available, re-run Lullaby benchmark on trained checkpoint. Continue P5 items (audio difficulty progression, speech data prep).

---

### 2026-10-16 (Session 34) — P7: Text Fidelity & Control Token Training

**P7 — Text Fidelity Environment & Control Token Learning**

- **TextFidelityEnv built** (`src/environments/text_fidelity.py`): AN-controlled text prediction with full workflow autonomy. Must call `<generate>` for content candidates, pick tokens, and `<submit>` when ready. Configurable: `auto_generate`, `max_content_options`, `show_targets`, `show_absorb`, per-step penalty, forced_submit penalty.

- **5 training iterations** to discover the working formula:
  1. Curriculum (predict_len 1→5): AN never discovered submit (0% across 850 eps). Forced_submit at 0.5× gave enough reward to avoid learning submit.
  2. Forced_submit=0: All-zero reward landscape — PPO can't learn from flat rewards.
  3. Constrained options + forced_submit=0.1×: AN converged to generate-spam (100% generate) — generate always available and risk-free.
  4. Generate cooldown: Broke generate-spam, but AN alternated generate→feed_input forever.
  5. Per-step penalty + negative forced_submit: **Breakthrough** — AN discovered submit. Scaffold reduction completed all 6 phases.

- **Scaffold reduction principle validated**: The AN cannot learn two new control behaviors simultaneously. Must learn ONE control at a time:
  1. Phase 1-2: Auto-generate, learn submit only (content always available)
  2. Phase 3: Remove auto-generate, AN learns to call `<generate>` (submit already trained)
  3. Phase 4+: Gradually add absorb, targets, more content options

- **Final results (full options, all control tokens):**

  | Config | Known | Unknown | Δ | Steps | Submit% |
  |--------|-------|---------|---|-------|---------|
  | ctx=5 pred=1 | 16.7% | 30.0% | -13.3% | 4.7 | 17.1% |
  | ctx=5 pred=3 | 16.7% | 13.3% | +3.3% | 4.0 | 20.0% |
  | ctx=8 pred=3 | 26.7% | 23.3% | +3.3% | 4.7 | 17.1% |
  | ctx=10 pred=5 | 20.0% | 16.7% | +3.3% | 5.3 | 14.7% |
  | ctx=15 pred=8 | **30.0%** | **10.0%** | **+20.0%** | 6.0 | 12.9% |

- **Key findings:**
  - Submit stable at 13-20% across all configs — first time in full-option mode
  - WM retrieval advantage confirmed: Δ=+20% at hardest config (ctx=15, pred=8)
  - Steps 4-6 (efficient, not hitting max_steps)
  - Workflow survived 6 phases including adding absorb + targets — no final collapse
  - Learning rate 5e-4 needed to override 17-domain prior (1e-4 too conservative)
  - Step penalty -0.02 + forced_submit -0.3 creates clear gradient toward submit
  - Generate cooldown prevents generate-spam
  - WM control token contexts add noise — simple `observe_sequence([ct])` is better

- **Winning training configuration:**
  - `STEP_PENALTY = -0.02`, `FORCED_SUBMIT_REWARD = -0.3`
  - `auto_generate=True` for phases 1-2, `False` for phases 3+
  - `lr=5e-4` initial, `3e-4` for consolidation
  - Generate cooldown (not available immediately after generating)
  - 6 phases: auto-gen/pred=1 → auto-gen/pred=3 → manual/pred=3 → manual/pred=5 → +absorb → +targets

- **Next session**: Integrate TextFidelityEnv into leading model training (interleaved with other domains). Investigate under-writing (AN submits after 1-2 tokens instead of pred_len). Scale testing to longer contexts (ctx=20+). Commit all new files.

---

### 2026-10-15 (Session 33) — P7: Llama Conversation & TextGen Quality

**P7 — Agario / Llama Conversation**

- **Three action space variants tested** (A=scripted phases, B=mixed content+control, C=minimal content-only):
  - Variant A (scripted): AN always absorbs first (learned), grades 2-3/5, WM grows 1157→1208
  - Variant B (mixed): AN **never picks control tokens** it hasn't trained on (`<submit>` 10-15%, content 25-30%). Writes 20 tokens, never submits or absorbs.
  - Variant C (minimal): Most varied token selection ("their", "such", "its"), auto-absorb. Grades 2/5.
  - **Key finding**: AN ignores untrained control tokens. Control must be introduced through training reward.

- **Reward structure corrected**: Responding always positive (grade 1→0.0, grade 5→1.0). Non-engagement is worst outcome.

- **Variable-width conversation env built**: 8-12 options per step (6-8 content + 2-4 control tokens). Control tokens (`<submit>`, `<absorb>`, `<feed_input>`, `<feed_self>`) available context-dependently. AN handles variable option count correctly. Auto-submit at 20 steps as fallback.

- **OfflineConversationEnv updated** to match variable-width live env (was stuck at 5 fixed options). Now 8-12 options with control tokens, matching LlamaConversationEnv exactly.

- **250 offline training episodes** on variable-width env:
  - Heuristic grades steady at 3.0-3.4/5 (up from 2.0 live baseline)
  - Content tokens are topic-relevant: "lithosphere", "evolution", "neuron", "universe", "oceanic"
  - AN correctly handles 10-12 options per step

- **Control token probability tracking** (key finding):
  - Control token probs **decrease** with training (submit 1.2%→0.2%, feed_self 6.2%→1.2% over 200 eps)
  - Expected: current reward gives 0.0 for control actions, so PPO pushes toward content tokens
  - `<feed_self>` has strongest natural WM signal — scales 2%→13% as buffer grows (before training reduces it)
  - **Design insight for Phase 2**: To train `<submit>`, reward must prefer efficient responses (same grade in fewer steps = higher reward). Current setup gives identical reward regardless of response length.

- **TextGen quality investigation**:
  - LSTM vs Transformer comparison: LSTM PPL 41.9 (loss 3.74), Transformer PPL 5.5 (loss 1.71). **7.6x perplexity improvement.**
  - Corpus size is dominant factor: 162K tokens → PPL 5.5. Historical loss was better at 111K tokens because of higher repetition in smaller corpus.
  - TextGen switched to Transformer permanently. LSTM available as fallback.

- **Next session**: Scaffold reduction for control tokens — train submit first (one behavior at a time). TextFidelity environment for open-ended text generation. Continue P7 Llama integration.

---

### 2026-10-15 (Session 32) — P4/P5/P6: Interleaved Training, Variable-Width, Benchmark Sweep

**Multi-priority session: P4 (Insight), P5 (Variable-Width), P6 (Benchmarks)**

- **Catastrophic forgetting crisis identified**: Sequential domain training (domain A for N eps, then domain B) causes complete forgetting of previous domains. Math 98%→20% after Facts training. Root cause: PPO updates are domain-specific — later domains overwrite earlier policy.

- **Interleaved training fix**: Collect episodes from ALL domains each round, update on combined batch. Results: all domains maintain 100% simultaneously. Math 98.3%, Facts 100%, Category 100%, Sequence 100%. No regression.

- **Variable-width state tensor**: WM now outputs `(context[69], options[N, 12])` where N varies per problem. AN uses sinusoidal positional encoding for option index. Handles 2-10+ options naturally. Backward compat: flat 129d mode for old scripts.

- **Leading model established**: `scripts/train_leading_model.py` — builds WM with all teaching data, trains AN across all domains interleaved, saves checkpoint. 17 domains × 200 eps in ~6 min (lite).

- **Benchmark sweep rebuilt**: `experiments/benchmark_sweep.py` evaluates checkpoint (not per-domain fresh ANs). MSI 2.29 (honest multi-domain) vs 5.30 (historical per-domain). CLS +57 pp.

- **CLS (Continual Learning Score)**: `scripts/measure_cls.py` tests same AN with 5 WM levels (empty/partial/full/enriched/leading). 5/7 STRONG CL, 1 MODERATE (Calibration), 1 NEGATIVE (TextPred). Validates that WM growth drives performance.

- **Next session**: Integrate new domains (TextProd, LlamaInt, FactsGen, TextReview) into leading model. Continue P7 Llama conversation.

---

### 2026-10-15 (Session 31) — P3 TextProduction + LlamaInteraction + Architecture Reorientation

- **4 new environments built**: TextProductionEnv (AN generates text using TextGen tool), LlamaInteractionEnv (AN converses with local Llama), FactsGenerationEnv (AN generates factual answers using TextGen), TextReviewEnv (AN evaluates TextGen output quality).
- **17 training domains** established (was 13). All integrated into interleaved training.
- **FactsGen**: 55% accuracy after WM vocab merge — TextGen can answer factual questions when WM provides vocabulary.
- **Architecture reorientation**: Confirmed three-component model (WM + AN + TextGen). AN is decision-maker that calls internal tools. TextGen is an internal tool, not the agent. AN as "prompt engineer" — learns to formulate effective queries and evaluate responses.
- **Sandbox behavioral shift**: After TextGen training, sandbox showed spontaneous new behaviors — AN explores TextGen-related pages more frequently. Complexity from training, not engineering.
- **Next session**: P4 cycle. Expand training domains. Investigate Llama conversation grading.

---

### 2026-10-14 (Session 30) — P3 TextGen Tool + Grammar Head

- **TextGen as internal tool**: AN calls TextGen to generate text, evaluates output, decides whether to use/modify/regenerate. TextGen responds to AN's "prompt" (context tokens selected by AN from WM retrieval).
- **Grammar head experiment**: Added grammar scoring to TextGen output. Results: marginal improvement. Grammar signal too weak relative to content signal. Deferred.
- **TextGen corpus**: 162K tokens from Wikipedia + Llama conversations. Loss 1.71 (Transformer). Growing corpus is the primary lever for quality.
- **Next session**: P7 cycle. Continue TextGen improvement through corpus growth.

---

### 2026-10-14 (Session 29) — P11 Integration & Update

- **Integration session**: All validated improvements from Sessions 23-28 integrated into src/ and training script.
- **Architecture spec updated**: `docs/ARCHITECTURE_SPEC.md` reflects current WM (12-channel compact state), AN (Transformer Actor-Critic), and TextGen (Transformer LM).
- **Leading model retrained**: 17 domains interleaved. Checkpoint saved.
- **MSI**: 2.29 (honest multi-domain). CLS: +57 pp.
- **Next session**: P3 cycle. TextGen tool integration.

---

### 2026-10-14 (Session 28 continued) — Variable-Width State Tensor

- **Variable-width implementation**: WM `get_compact_state_tensor()` now returns `(context, options)` tuple with N options (not fixed 5). AN extended with sinusoidal PE over option index. Group-by-width batching for PPO.
- **Backward compatibility**: `get_compact_state_tensor(flat=True)` returns 129d flat tensor for old scripts. New code uses structured format.
- **Testing**: Variable-width verified on envs with 2, 5, 7, 10 options. No regression on fixed-width envs.
- **Next session**: Integrate variable-width into all environments and training script.

---

### 2026-10-13 (Session 28) — P5/P11 Book Absorption + WM-AN Coupling + Game Library

- **Book absorption pipeline**: `experiments/book_absorption.py` — downloads from Project Gutenberg, tokenizes, absorbs into WM. Tested with Alice in Wonderland (27K tokens, +2,847 nodes). Zero dilution on existing knowledge.
- **WM-AN coupling test**: `experiments/wm_an_coupling_test.py` — measures how much AN performance depends on WM vs learned weights. Result: AN at empty WM = random (19.7%). AN + leading WM = full performance. **AN is entirely WM-dependent** — zero base competency.
- **Game library**: 3 new game environments (NumberGuessingEnv, TwentyQuestionsEnv, WordChainEnv). Sandbox game page expanded.
- **Sandbox observation (greedy + stochastic)**: 3 distinct behavioral modes observed — page browsing, text interaction, game play. Stochastic shows more variety; greedy converges to dominant mode.
- **Next session**: Continue P11 items. Integration & Update session needed.

---

### 2026-10-13 (Session 27) — P10 Research + P1 Query Decomposition + P11 Integration & Sandbox

- **P10 External research scan**: Reviewed 2026 papers on continual learning, graph neural networks, sparse retrieval. Key papers: UNIT (graph CL), Knowledge Retention for MBRL, World Action Models. Architecture alignment confirmed — our additive-only WM avoids the forgetting problems these papers address.
- **P1 Query decomposition**: Built `experiments/query_decomposition_test.py`. Multi-hop queries decomposed into sub-queries, each retrieving from WM independently. Results: 2-hop 68%, 3-hop 64% on CLUTRR-style family reasoning. Limited by WM graph density at current scale.
- **P11 Sandbox observation**: Ran greedy + stochastic on latest checkpoint. Behavioral modes stable. No new emergent behaviors since S28. Need richer WM content or new training domains to drive behavioral complexity.
- **Next session**: P1 cycle. Continue query decomposition improvement.
