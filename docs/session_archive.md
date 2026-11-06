# Session Archive — Sessions 1-50

Archived from SESSION_LOG.md. See SESSION_LOG.md for recent sessions.

---

## Sessions 27-50 (archived from SESSION_LOG.md)

## Session 50 — 2026-10-28 | P4/P1: Progressive control training, enrichment cost, project status update

**Tasks accomplished:**
- Created `scripts/train_focused.py` — progressive control introduction with difficulty ramp on 5 core domains
- Solved workflow discovery: Phase 1 (optionState+submit only) reaches 96-100% D1 in 5 eps
- Discovered review/decompose looping trap — AN avoids submit risk by looping on zero-reward controls
- Implemented universal enrichment cost (-0.1 per non-workflow control call) in `control_env.py`
- Tested enrichment cost at -0.05, -0.15, -0.3 (review-specific) and -0.1 (universal) — training stability improved, greedy eval still traps on Equiv
- Full project status update: README.md rewritten, ARCHITECTURE_SPEC.md updated to S50, ROADMAP.md scores updated, session log format formalized in CLAUDE.md
- Created `scripts/test_review_trap.py` and `scripts/observe_novelty.py`

**Ideas & concepts tested:**
- Progressive control introduction: add controls one phase at a time so AN discovers workflow before complexity
- Mixed difficulty ramp: D1 for workflow discovery, D1+D2 for retrieve headroom, D1+D2+D3 for enrichment value
- Enrichment cost: non-workflow controls must have a cost to prevent rational risk avoidance via looping
- Risk avoidance is rational: when wrong answer costs -1.0, looping on review (0 reward) is safer than submitting at <100% accuracy

**Training results — Progressive control (4 phases × 25 eps × 5 core domains):**

| Domain | P1 (os+sub, D1) | P2 (+ret, D1) | P2 D2 | P3 (+dec/rev, D1) | P3 D2 | P3 D3 | P4 (+queries, D1) | P4 D2 | P4 D3 |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FactsQA | 100% | 100% | 100% | 93% | 95% | 91% | 96% | 98% | 95% |
| Category | 100% | 100% | 100% | 100% | 87% | 86% | 96% | 96% | 92% |
| Sequence | 100% | 100% | 36% | 98% | 38% | 23% | 48% | 24% | 22% |
| Equiv | 90% | 84% | 40% | **0%*** | **0%*** | 17% | **0%*** | **0%*** | 17% |
| TokenMath | 96% | 94% | 79% | 92% | 71% | 49% | 59% | 42% | 38% |

*Equiv: control-looping trap (review=100% or decompose=99% in greedy eval)

**Control usage (Phase 3 eval):**

| Domain | Controls |
|--------|----------|
| FactsQA D1 | optionState=50% submit=50% |
| Category D1 | optionState=50% submit=50% |
| Sequence D1 | optionState=50% submit=50% |
| Equiv D1 | review=100% (TRAPPED) |
| TokenMath D1 | optionState=50% submit=50% |

**Enrichment cost test results (-0.1 universal, Phase 3, 15 eps):**

| Domain | Accuracy | Controls |
|--------|----------|----------|
| FactsQA D1 | 100% | optionState=50% submit=50% |
| Category D1 | 100% | optionState=50% submit=50% |
| Sequence D1 | 94-100% | optionState=50% submit=50% |
| Equiv D1 | 17-20% | review=99% (still trapped in eval) |
| TokenMath D1 | 96-100% | optionState=50% submit=50% |

**Training dynamics:**

| Phase | Domains | Time/epoch | Stability |
|-------|---------|-----------|-----------|
| 1 (os+sub, D1) | 5 | 17s | Smooth convergence |
| 2 (+ret, D1+D2) | 10 | 46s | Catastrophic dip ep 18, recovered |
| 3 (+dec/rev, D1-D3) | 15 | 80s | Repeated collapse/recovery cycles |
| 4 (+queries, D1-D3) | 15 | 80s | Collapsed ep 14, never recovered |

**Files changed:**
- `scripts/train_focused.py`: New — progressive control training with difficulty ramp
- `scripts/test_review_trap.py`: New — quick test for control-looping trap
- `scripts/observe_novelty.py`: Updated — per-domain novelty head evaluation
- `src/environments/control_env.py`: Added universal enrichment cost (-0.1 per non-workflow control)
- `CLAUDE.md`: Formalized session log format with mandatory results tables
- `README.md`: Full rewrite for current architecture (14ch, control tokens, 3 components)
- `docs/ARCHITECTURE_SPEC.md`: Updated to S50 (14ch, novelty head, enrichment cost, reward structure)
- `docs/ENVIRONMENTS.md`: Added enrichment cost and ATTEMPT_REWARD notes
- `ROADMAP.md`: Updated scores, added Equiv trap to known gaps, validated items

**Next session:** Test Equiv trap fixes (A: higher timeout penalty, B: consecutive cooldown, C: more epochs). Expand test domains beyond 5 core. Run memory benchmark. Diagnostic deep-dive on head/control/tool performance.

---

## Session 49 — 2026-10-27 | P4: Context enrichment training + novelty head + research integration

**Priority worked:** P4 (Model Insight)

**Key results:**
- **Context enrichment D2 training tested**: Extended progressive training (50 eps/phase) with decompose+review+optionState+submit. Review was never selected (0% usage) — three bugs found and fixed.
- **Review triple-bug fix**: (1) Missing control token IDs for decompose (0.15) and rephrase (0.25) in `_control_token_ids` — both got 0.0 on channel 14, same as content. (2) `output_buffer` gate in `control_env.py` blocked review when buffer empty (always in EquivalenceProofEnv). Changed to allow when context has 3+ tokens. (3) Explicit `CTRL_REVIEW` block in `equivalence_proof.py` `_is_control_available`. After fix: review 23-36% usage, +6-7pp D2 improvement over baseline on medium WM.
- **Review reward variants tested**: Three variants (A=context size penalty, B=wrong penalty 2.5x, C=direct review reward +0.1/removed). Shared warmup + 10-ep fine-tune bursts. All similar — review benefit comes from noise removal, not reward shaping.
- **Novelty head implemented**: Per-option prediction head (Linear→ReLU→Linear→Sigmoid) added to AN transformer. Outputs `last_novelty` alongside `last_confidence`. Three training signals tested: (1) action attribution (token rarity) — learned but wrong direction, (2) context ICD (inverse co-occurrence) — all 0.000 from saturated scoring, fixed but no per-option differentiation, (3) per-option post-action ICD — still no differentiation (ICD is context-level, same for all options).
- **Research notes saved**: Architecture review (7-step cycle, head×action score matrix, three state types, failure modes, interface formalization) saved to `docs/research/architecture_review_notes.md`. User design notes (novelty signal design, memory testing, control token ideas) saved to `docs/research/user_design_notes_2026-10-27.md`.
- **Skip-testing diagnostic planned**: Script written at `scripts/test_skip_diagnostic.py` (5 conditions: Full, Skip-decompose, Skip-review, Skip-both, No-enrichment). Not yet run.
- **Integration plan agreed**: (1) Novelty head signal redesign using inverse recency + inverse occurrence + sparse WM neighborhood — ready now. (2) Head independence principle from research notes — add to design principles. (3) Three state types formalization — quick documentation. (4) Rephrase/format via TextGen — needs design. (5) Memory testing — needs new env design. (6-8) Parked items for later roadmap work.

**Files changed:**
- `src/world_model/token_graph_world_model.py`: Added decompose (0.15) and rephrase (0.25) to `_control_token_ids`
- `src/environments/control_env.py`: Fixed review gating — allow when context ≥3 tokens even without output_buffer
- `src/environments/equivalence_proof.py`: Removed CTRL_REVIEW from blocked set in `_is_control_available`
- `src/neural_net/transformer_action_network.py`: Added novelty head (per-option), wired into forward pass, cached as `last_novelty`
- `docs/research/architecture_review_notes.md`: New — architecture review notes (7-step cycle, score matrix, state types, failure modes)
- `docs/research/user_design_notes_2026-10-27.md`: New — novelty signal design, memory testing, control token ideas
- `scripts/test_novelty_head.py`: New — novelty v1 test (action attribution)
- `scripts/test_novelty_icd.py`: New — ICD novelty test (has partial unapproved edit — compute_icd partially replaced)
- `scripts/test_skip_diagnostic.py`: New — skip-testing diagnostic (planned, not run)
- `scripts/test_enrichment_extended.py`, `scripts/test_review_variants.py`, `scripts/test_review_quick.py`: New test scripts

**Next session:** Start with novelty head signal redesign (inverse recency + inverse occurrence + sparse WM neighborhood). Then add head independence principle to CLAUDE.md design principles.

---

## Session 48 — 2026-10-25 | P4/P1: Context enrichment suite — weighting, query_compare, review filtering

**Priority worked:** P4 (Model Insight) / P1 (Integration)

**Key results:**
- **Cosine LR decay integrated**: `CosineAnnealingLR(optimizer, T_max=num_rounds, eta_min=1e-5)` added to `train_leading_model.py`. Stabilizes D1 PPO at 96.7% (was 83.7% with constant LR).
- **Confidence-modulated context weighting**: Position-based weights `exp(-i * steepness / n)` where `steepness = 3.0 * (1 - confidence)`. Threaded through 8 WM channel computation functions. Wired into `_do_submit`. Low confidence → steep falloff (trust original tokens), high confidence → flat (trust enriched context). Verified: no degradation on D2 test (3.12-3.25 avg rank across all conditions).
- **D2 signal dilution diagnosed**: Decompose surfaces correct answer ~60% but adding tokens to context degrades WM signal quality. Alpha blending: pure original always wins. AN never learns to use `prec` channel even with 200 eps D2 training.
- **query_compare rewritten**: Old implementation was wrong (just re-computed pre-existing channels). New version: combinatorial pairs/triples of context tokens scored for WM equivalence (shared sequences 40%, edge weight 30%, neighbor overlap 30%). Threshold 0.5. Confirmed equivalent pairs added as structured annotations (`equiv: A B`) to context. Operators filtered out. Tested: finds meaningful numeric relationships (e.g., `18↔12`, `7↔2` in math problems).
- **review repurposed as context noise filter**: Was a no-op (just returned confidence). Now scores each token by connection strength to its sequential neighbors, relative to context average. Position-based protection makes early tokens harder to remove. Max 3 removals per call — AN learns cleanup frequency. Tested: removes 3 noise tokens per call, zero answers lost across 8 problems, zero original problem tokens lost.
- **Per-option confidence BCE fix**: `conf.mean(dim=-1)` before BCE loss. Applied to `train_leading_model.py` and test scripts.

**Control token suite status (all implemented, none trained):**
- `decompose` — surfaces answers via combinatorial pivot search. Adds noise. Context weighting + review mitigate.
- `rephrase` — pair sampling + pivot search, adds ≤5 tokens. Returns -0.1.
- `query_compare` — tests context token pairs for WM equivalence. Adds confirmed pairs as annotations.
- `review` — removes noise tokens from context. Position-weighted protection, 3-per-call cap, relative threshold.
- All four gated behind Phase 3 (75% training) — need earlier exposure for D2.

**Files changed:**
- `src/world_model/token_graph_world_model.py`: `context_weights` parameter added to `get_compact_state_structured` and 8 channel functions
- `src/environments/control_env.py`: `_compute_context_weights()`, rewritten `_do_query_compare()`, rewritten `_do_review()`, wired weighting into `_do_submit`
- `scripts/train_leading_model.py`: Cosine LR decay, per-option confidence BCE fix
- `scripts/test_d2_ctx_weights.py`: New diagnostic

**Next session:** Build individual and combined training/testing for the suite (decompose, rephrase, review, query_compare) on D1 and D2. Start with minimal targeted training, examine results incrementally, expand as progress confirms. Need to move these tokens earlier in the progressive scaffold for D2 exposure.

---

## Session 47 — 2026-10-25 | P4: Per-option confidence architecture, true/false equivalence, decompose improvements

**Priority worked:** P4 (Model Insight — equivalence recognition, confidence-driven option selection)

**Key results:**
- **Per-option confidence head**: Moved confidence head from context token output (position 0) to option token outputs (positions 1..N). Each option's confidence now reflects contrastive information via transformer self-attention across all options. Single multi-option forward pass produces per-option P(correct) scores.
- **optionState→submit restructured**: optionState now runs one multi-option AN forward pass, ranks options by per-option confidence, stores ranked list. Submit picks top-N (N from env, default 1) — no additional forward pass needed. Unified path for all option types (numeric, TRUE/FALSE, text).
- **True/false equivalence questions**: Added to EquivalenceProofEnv (D1: 30% T/F mix, D2: 50% T/F mix). Includes direct verification ("3+5=8, TRUE/FALSE?") and cross-operation ("3*4=2*6, TRUE/FALSE?"). WM teaching data added via `generate_true_false_sequences()`.
- **Backward search in find_pivot_candidates**: Tries offsets 0-4, searches positions BEFORE combo (not just after). Hit rate: 44%→58.5% (3 passes). Answer available 70% total (12% original + 58% surfaced by decompose).
- **Decompose budget increase**: Combo cap 30→60, pivots per combo k=3→5, new tokens per pass 5→10.
- **Confidence-scaled rewards**: Implemented in ControlEnv submit. Correct + high conf → bonus, wrong + high conf → extra penalty, wrong + low conf → reduced penalty. Impossible selection: -0.1*(1+conf).

**Diagnostic observations:**
- Per-option confidence emerging: D1 compute gap +0.213 (correct=0.736, wrong=0.523). D1 T/F gap +0.058 (correct=0.561, wrong=0.503). Previously both were 0.000 with context-token confidence.
- T/F accuracy at random (47-50%) — always picks TRUE. Confidence gap positive but too small to escape TRUE bias. AN learned prior, not equation-conditional discrimination.
- D1 compute accuracy regressed to ~22% (was 89% with old logit-based submit selection). Confidence head needs more training epochs to match policy head discriminative power.
- D2 decompose hit rate: 58.5% (3 passes). WM signal separability: best channels Cohen's d ~0.3 (decay, ndeg, prank).
- Impossible detection working: confidence ~0.065 on impossible vs ~0.165 on correct.

**Architecture changes:**
- `transformer_action_network.py`: Confidence head evaluates `opt_output` (positions 1..N) instead of `ctx_output` (position 0). `last_confidence` now a vector [num_options].
- `control_env.py`: `_do_option_state` unified — single multi-option forward pass with per-option confidence ranking. `_do_submit` reads stored ranked list, no forward pass. `_get_per_option_confidence()` helper added. `_pending_confidences` state variable. `_get_num_submit()` hook for future multi-select. `_collect_decompose_candidates()` and `_collect_env_candidates()` factored out.
- `equivalence_proof.py`: `_generate_true_false_direct()`, `_generate_true_false_cross_op()` added. `_is_true_false` flag, binary option handling in `_on_content_selected`.
- `equivalence_generator.py`: `generate_true_false_sequences()` for WM teaching data (direct, cross-op, commutative). Added to standard/comprehensive starter library tiers.

**Roadmap additions:**
- Exploration head (continuous): Inverse of confidence head. Rewards context predicted to yield new/rare tokens. AN learns exploitation vs exploration weighting.
- Per-option confidence architecture tracked in P4.
- True/false equivalence recognition tracked in P4.

**Next session:** Run longer training (200+ eps) to test whether per-option confidence gap widens enough for T/F discrimination and compute accuracy recovery. Consider whether confidence head needs architectural capacity increase for binary discrimination tasks.

---

## Session 46 — 2026-10-24 | P1: Content selection training validation, MSI at leading WM

**Priority worked:** P1 (Full Integration & Benchmark Retooling)

**Key results:**
- **Content selection training mechanism validated**: Injecting content selection as additional PPO training step in `collect_episodes`. AN learns to discriminate answer options through gradient signal. FactsQA focused test: 20% → 55-77% in 500 eps. Multi-domain 50 eps: 20% → 37% on Facts/Category.
- **ATTEMPT_REWARD increased to 1.0**: Previous 0.2 gave expected value -0.20 at random accuracy (AN avoided submit). At 1.0: expected +0.60 (positive), AN reliably discovers workflow.
- **MSI now uses leading WM**: Benchmark sweep evaluates at leading WM scale (45K nodes). Resolves S44's moderate-WM discrepancy.
- **MSI: 1.12** (50 eps, leading WM): Math 21.3%, Facts 37.2%, Category 35.4%, Sequence 26.6%, TextPred 20.5%, TopicCont 33.1%, Calibration 23.1%, GapDetect 20.6%.
- **CLS: +6.6 pp** (50 eps): 3 WEAK CL, 4 NO EFFECT. Content selection at 50 eps not yet converged — need 200 eps run.
- **AN zero base competency confirmed**: 19.7% at empty WM = random across all domains.

**Next session:** Full 200 eps training run to reach S44-level accuracy. Investigate TokenMath content selection (flat at random). D2 equivalence and decompose work.

---

## Session 45 — 2026-10-23 | P4: Control token architecture — ID channel, submit-based content selection, partial reward

**Priority worked:** P4 (Model Insight — AN-directed retrieval)

**Key results:**
- **Control token ID channel implemented**: Added 14th channel to WM option tensor — fixed unique value per control token (0.1–1.0), injected after zeroing/attenuation. Solved the fundamental blocker: all control tokens previously had L2 distance = 0.0 (identical signals). Now each has a unique, always-on identifier.
- **Submit-based content selection**: Major architectural refactor. optionState loads content into context buffer. Submit runs a second AN forward pass on content options, uses argmax of logits to select. The AN always picks from control tokens only — content selection is internal to submit.
- **Think token removed**: Replaced with 3 separate query tokens (query_direct, query_compare, query_sequence) covering all 13 WM channels. Each enriches context buffer with ranked WM findings.
- **ExplorationEnv added**: Foundational env rewarding action diversity (+1.0 for novel control use, -0.1 repetition). Trains novelty-seeking behavior.
- **Partial attempt reward (+0.2)**: Standard `ATTEMPT_REWARD` in ControlEnv base class. Any content selection attempt gets +0.2 base, making optionState→submit always net positive at random accuracy. This was the key to stable workflow discovery.
- **Query rewards zeroed**: Queries are reward-neutral — their value must come from improved accuracy, not intrinsic bonuses. +0.15 first-query bonus caused query spamming.
- **AN discovered optionState→submit workflow**: At round 50-60, the AN stably converges to optionState:100, submit:100 pattern. Never reverts to query spamming. Facts 18.5%, Category 20% (random baseline — content selection is untrained).

**Training experiments (quick tests, ~100-200 rounds):**
- Control token ID channel confirmed: AN now picks different tokens at different rounds (query_sequence → query_direct → optionState) — distinguishability solved
- Wrong penalty -1.0: AN avoids submit entirely (expected value negative at random accuracy)
- Partial reward +0.2 for wrong: AN discovers and stabilizes optionState→submit in ~50 rounds
- 4 steps/round with partial reward: Workflow stable 60-100 rounds, accuracy ~10-20%
- Query usage before submit: Not yet emergent — AN goes straight to optionState→submit

**Architecture changes:**
- WM: 13 → 14 channels (ch14 = control token ID). `compact_num_signals()` returns 14. AN `option_proj` now `Linear(14, d_model)`.
- ControlEnv: `_in_option_state` mode removed, `_pending_content` pattern, submit gating (only available with pending content or output buffer), `ATTEMPT_REWARD = 0.2` class constant
- All 19 MC envs: CTRL_SUBMIT removed from disabled set in `_is_control_available`
- Control tokens always zeroed on WM channels (removed attenuation exception)
- Entropy decay: 0.15 → 0.03 across training rounds

**Full training validation (100 eps, 33 domains, 33 min):**
- ATTEMPT_REWARD increased from 0.2 to 1.0 — ensures positive expected value at random accuracy
- Workflow stable across all MC domains: perfect optionState→submit pattern
- 5 audio envs + CoopAcq migrated from Environment to ControlEnv
- NoveltySearch replaced by ExplorationEnv in training
- 27/27 ControlEnv domains pass smoke test
- Eval (training WM): FactsQA 11.2%, Category 10.2%, TokenMath 9.7%, Sequence 10.3%, AudioListen 12.0%, Signal 100% — accuracy at random baseline, content selection via submit needs more training signal
- CoopAcq stuck on absorb (0%) — 3-phase workflow needs separate handling
- 5 generative envs (TextProd, LlamaInt, FactsGen, TextReview, MathGen) remain on old Environment base

**Next session:** Improve content selection accuracy (submit-based AN logits not learning to discriminate). Migrate remaining 5 generative envs. Gradually expand step limits toward unbounded. Full MSI/CLS benchmarks.

---

## Session 44 — 2026-10-20 | Integration: Full retrain + benchmark validation + sandbox observation

**Priority worked:** Integration & validation of S43 fixes

**Key results:**
- **Full training run completed**: 200 eps/domain, 33 domains, progressive scaffold (4 phases, 40 rounds, 9.6min training)
- **CLS: +52.3 pp** (was +16.3 pp — 3.2x improvement). 4 STRONG CL, 2 MODERATE, 1 NEGATIVE. 6/7 domains show CL benefit.
  - FactsQA 100%, TokenMath 100%, Category 100%, Sequence 100% at leading WM — all scale-fixed domains confirmed
  - TextPred jumped 0.2% → 62% (+44pp) — channel 13 and scale fixes helped
  - Calibration 44% at leading (+24pp MODERATE)
  - GapDetect 16% at leading (-8pp NEGATIVE — regressed, still on old flat Environment base)
- **MSI: 1.55** at moderate WM (regression flags at moderate scale — core domains ~50% at 400 nodes, but 100% at full/leading WM)
- **Sandbox observation**: Agent converges to game page (99.5% of steps), plays facts at 89-93% accuracy. Greedy/stochastic policies fully converged (0% delta). Only visits 2/5 pages. No absorption, no writing, no navigation beyond home→game. Stochastic tries sudoku/scramble briefly.
- **Modular WM tested** (2K-45K): Embedding k-means gives balanced ~300-node modules. At 45K: 152 modules, only 13% nodes loaded per query. But merge overhead (46ms) exceeds full WM query time (2.2ms) — no speedup. FactsQA drops to 65% from cross-module fact chain splits. Paused for later as alternate architecture path. Masked-query approach (no merge) is the promising direction.

**Sandbox behavior:**
- Greedy: 99 game attempts (facts only), 89% accuracy
- Stochastic: 88 facts (93%), 2 sudoku (0%), 9 scramble (11%)
- Strong exploitation, minimal exploration — rational but narrow

**Difficulty sweep (leading WM, 30 eps each):**
| Benchmark | d1 | d2 | d3 |
|-----------|---:|---:|---:|
| Math | 49% | 39% | 28% |
| FactsQA | 50% | 50% | 50% |
| Category | 50% | 50% | 50% |
| Sequence | 50% | 17% | 9% |
| TextPred | 28% | 24% | 23% |
| TopicCont | 49% | 50% | 50% |
| Calibration | 25% | 35% | 30% |
| GapDetect | 11% | 21% | 30% |
| Signal | 62% | 60% | 64% |

Key finding: 50% ceiling on FactsQA/Category/Sequence in MSI sweep, but CLS shows 100% at leading WM — MSI eval path may have a bug (different from CLS eval). Sequence cliff at d2+ (arithmetic untrained). Signal ~62% stable across difficulty (pure AN). GapDetect/Calibration paradoxically improve at higher difficulty.

**Next session:** Investigate MSI vs CLS discrepancy (50% vs 100% on same WM). P2 (self-directed learning). Sequence d2+ training. GapDetect ControlEnv migration.

---

## Session 43 — 2026-10-20 | P1/P4/P6: WM scale fix, binary comparison, modular WM planning

**Priority worked:** P1 (WM scaling blocker resolution)

**Key results:**
- **WM scale blocker RESOLVED**: TokenMath went from 0% at 2K+ node WM to 100%. Three root causes identified and fixed:
  1. **Query placeholder poisoning**: `"?"` token enters vocab at large scale (from corpus). Poisoned `_positional_intersect`, causing blended/outside channels to fall back to weak pairwise mode. Fix: filter query placeholders (`?`, `_`, etc.) from positional intersection and pivot candidate search.
  2. **Recency-biased pivot selection**: `compute_multihop_edge_recency` ranked pivots by edge recency. Corpus words (recency=1.0) outranked math/fact tokens (recency=0.05-0.37). Fix: rank pivots by `weight × count` (structural strength) instead of recency.
  3. **Activation-polluted candidate pool**: `find_pivot_candidates` used `_activated_ids` which gets flooded with corpus noise at scale. Fix: build candidate pool from weight-ranked neighbors of context tokens.
- **Channel 13 (seq_cooc) added**: `compute_sequence_cooccurrence` — conjunction query across sequence index, scoring options by how many observed sequences contain BOTH the option AND all context tokens. Perfect scale stability (0.571 at both 242 and 2K+ nodes). Progressive relaxation drops least-specific tokens until matches found.
- **Progressive control scaffold implemented**: 4-phase control introduction (optionState → +retrieve → +generate/submit → all controls). 4-tier domain expansion (6 core → 21 → 26 → 32). Training 2x faster (9.6min vs 19.1min for 40 rounds).
- **Channel diagnostics** showed all 13 channels now scale-stable. Before fix: blended=0.122 (should be 1.0), pivot_aff=0.000, at large scale. After fix: blended=1.000, pivot_aff=1.000, matching small-scale values.
- **Cleanup**: Removed `compound_mode`, `should_zero_context` from ControlEnv and all experiments/scripts. Benchmark sweep now evaluates at moderate WM scale by default.

**Test results (test_channel13_tokenmath.py, 20 rounds, 3 domains):**
| Scale | Nodes | TokenMath | Category | Sequence |
|-------|-------|-----------|----------|----------|
| Small | 308 | 100% | 100% | 100% |
| Large | 2168 | 100% | 100% | 100% |

**Files modified:**
- `src/world_model/token_graph_world_model.py` — 3 bug fixes + channel 13
- `src/environments/control_env.py` — cleanup (compound_mode, should_zero_context removed)
- `scripts/train_leading_model.py` — progressive scaffold (4-phase controls + 4-tier domains)
- `experiments/benchmark_sweep.py` — `--wm-scale` flag (leading/moderate/training)
- `scripts/measure_cls.py` — should_zero_context cleanup
- Various experiment files — cleanup

- **Control token zeroing fix**: `register_control_tokens` never called on WMs. At 45K, "retrieve" exists as English word with strong WM signal, biasing AN into infinite retrieve loops. Fix: `set_tools()` now calls `register_control_tokens(ALL_CONTROL_TOKENS)`. TokenMath 0%→100% at 45K.
- **Scale probe results**: TokenMath 100% through 20K nodes. At 45K, signals were correct but AN was stuck in retrieve loop (the zeroing fix).
- **CLS with scale fixes**: FactsQA/Category/Sequence all 100% at 45K leading WM (was 0%). TokenMath/Calibration/TextPred still 0% at 45K (fixed by zeroing — untested in full CLS). CLS: +25.4pp (was +16.3pp).
- **Binary comparison architecture tested**: Option A (compare control token, 6 channels) vs Option C (reference-anchored, 3 channels) vs baseline on 4 difficulty levels:
  - d1 (direct): all 100% — ceiling effect
  - d2 (compound math "3+3+3=?"): all near random (10-17%) — needs equivalence chaining
  - d3 (transitive facts): all 100% — existing pivot/blended handles 1-hop
  - d4 (reverse "?+3=9"): Option A 50% vs baseline 37% at large WM — slight edge
  - **Decision: proceed with Option A**, refine over time for d2/d4 scenarios
- **Modular WM design planned**: Natural edge-weight boundaries, AN-directed module selection, no shared vocab. Implementation next.

**Next session:** Implement modular WM prototype. Full retrain with control token zeroing fix + MSI/CLS validation. Option A compare token integration.

---

## Session 43 (early) — 2026-10-20 | P1: WM scale fix, progressive scaffold, channel 13

---

## Session 42 — 2026-10-18 | P3/P4/P5/P11: Literary curriculum, sandbox expansion, corpus, signal recognition

**Priorities worked:** P11 (Literary curriculum + sandbox expansion), P3 (TextGen corpus), P4 (AN signal recognition), P5 (domain expansion)

**Key results:**
- **Gutenberg book library**: 25 fiction books fetched (3.1M tokens, 854 chapters). Diverse eras (1532-1902), 10 genres. `scripts/fetch_gutenberg.py` with curl backend (SSL fix).
- **ReadingComprehensionEnv**: MC recall from book chapters — word presence, co-occurrence, next word. ControlEnv + optionState. Baseline: 36% guided (d=1) vs 20% chance. WM signal confirmed (+16pp above random).
- **LiteraryUnderstandingEnv**: Inference questions — attribution, sequence prediction, temporal ordering. Baseline: ~20% (at chance, needs training).
- **Sandbox library page**: Agent browses 25 books chapter by chapter, absorbs to WM permanently. Position persists across resets.
- **Sandbox game expansion**: 9 game types with paginated menu (math, facts, sudoku, scramble, pattern, oddoneout, connect4, snake, tamagotchi). Per-game score tracking. Generators create fresh instances each play.
- **TextGen corpus expansion**: 8 diverse books added (Alice, Yellow Wallpaper, Time Machine, Christmas Carol, Frankenstein, Study in Scarlet, Tom Sawyer, The Prince). Corpus: 43K → 78K sequences, 1.68M → 2.56M tokens.
- **SignalRecognitionEnv**: Pure AN pattern detection — 9 pattern types (repetition, outlier, parity, arithmetic, alternating, mirror, geometric, embedded, anomaly) across 3 difficulty levels. Baseline: ~20% (random) at both empty and full WM. Confirms AN has zero base pattern detection — key training target.

**Baselines (leading model, no training on new envs):**
| Environment | Guided | Random | Chance |
|---|---|---|---|
| ReadComp d=1 | 36.0% | 14.7% | 20% |
| ReadComp d=2 | 32.0% | 22.0% | 20% |
| LitUnd d=1 | 14.0% | 18.7% | 20% |
| LitUnd d=2 | 23.3% | 19.3% | 20% |
| Signal d=1 (empty WM) | 19.0% | — | 20% |
| Signal d=1 (full WM) | 18.5% | — | 20% |

**Training run (200 eps, 33 domains, 14.6 min):**
- ReadComp d=1: 36% → **74%** at leading WM (+38pp)
- ReadComp d=2: 32% → **69%** at leading WM (+37pp)
- LitUnd d=1: 14% → **28%** at leading WM (+14pp)
- LitUnd d=2: 23% → **40%** at leading WM (+17pp)
- Signal d=1: 19% → 18% empty WM (flat), 28.5% small WM
- MSI: 1.64 (MC envs at 0% on leading WM — WM scale issue, not training)
- CLS: +16.3 pp (3/7 CL benefit). FactsQA/Category 100% at partial WM, 0% at leading.
- **Key finding**: MC envs work perfectly at 242-346 node WM, fail at 45K. Retrieval noise drowns control token signal at scale. Needs investigation.
- **Performance concern**: TextPred/CLS benchmarks very slow on leading WM despite batch decay + thinning. Needs investigation.

**Next session:** Investigate WM scaling issue (control token signal at 45K nodes). Sandbox observation with new library + games. Continue P1 cycle.

---

## Session 41 — 2026-10-17 | P1: optionState migration, WM scaling, curriculum comparison

**Priority worked:** P1 (Control Token Architecture migration + WM performance)

**Key results:**
- **optionState migration complete**: FactsQA, Category, Sequence (S40), plus Calibration and TextPred (this session) now use ControlEnv with optionState. Two-step workflow: retrieve → optionState → pick answer.
- **Probabilistic neighbor thinning**: Nodes with >100 neighbors use exponential decay `p = exp(-(i-100)/100)` to skip evaluation. 7-12x speedup on WM operations (activate 225→18.5ms, observe 107→11ms).
- **Decoupled training/benchmark WMs**: Training builds minimal ~242-node WM (15 min for 200 eps). Benchmarks load full 45K-node leading WM. Previously training loaded 45K WM = ~100 min.
- **Phased curriculum wins**: Compared 4 strategies (default/weighted/phased/400eps). Phased (core-first half, all-domains second half) gave best mean accuracy (81.7%) and fastest training (9.8 min). Adopted as default.
- **TextGen loaded from checkpoint**: No more 5-hour retraining. WM corpus re-absorption also removed.
- **BENCHMARK_TRACKER.md** created for uniform results tracking (Empty/Training/Leading WM × all benchmarks).
- **Sandbox observation**: Greedy = 99.5% game page. Stochastic = 94.5% game, explores 4/5 pages. Policies converging (Δ=10%).

**MSI: 1.81** (down from 4.41 — expected regression from optionState migration). MC envs at ~50%, need retraining.
**CLS: +62.0 pp** (7/7 CL benefit, 7/7 above 50% at leading WM).

**Curriculum comparison** (30 eval eps, leading WM):
| Variant | Mean Accuracy | Training Time |
|---------|--------------|---------------|
| A: Default | 78.8% | 14.0 min |
| B: Weighted | 74.6% | 20.4 min |
| C: Phased | 81.7% | 9.8 min |
| D: 400 eps | 78.3% | 36.9 min |

**Next session:** Full 200 eps phased training run to recover MC env accuracy. Investigate Calibration/GapDetect instability. Increase TextPred difficulty/variety. Continue P1 migration (GapDetect, TopicCont still old-style).

---

## Session 40 — 2026-10-17 | P6→P7→P8→P9 + Control Token Architecture Design

**Priorities worked:** P6 (MSI+CLS automation), P7 (Llama scaffold reduction), P8 (CLUTRR training integration), P9 (Source evaluation + confidence-weighted absorption), P1 (Control token architecture design)

**Key results:**
- **Control Token Architecture** — Major design breakthrough: identified that mixing content tokens with control tokens in flat option space causes AN to ignore controls (content tokens dominate via WM signal strength). Designed and prototyped control-only action space where AN picks from generalized workflow primitives (`absorb`, `skip`, `retrieve`, `generate`, `review`, `submit`, `optionState`). Built `ControlEnv` base class. SourceEvaluationEnv rebuilt as first prototype — pre-training 58% → post-200eps 64% decision accuracy, source discrimination signal developing.
- **Confidence-weighted absorption** — Wired `an.last_confidence → observe_sequence(weight_multiplier)` across 5 environments (CoopAcq, LlamaInteraction, LlamaConversation, TextFidelity, SourceEval). AN's confidence now directly modulates WM edge strength on absorb decisions. Floor at 0.1.
- **MSI+CLS automation** — Both benchmarks auto-run after `train_leading_model.py`. `--no-benchmark` to skip.
- **Llama scaffold reduction** — 4-phase curriculum for `LlamaConversationEnv`: content-only → add submit → add absorb → full controls. `--with-llama` flag.
- **CLUTRR training** — `KinshipReasoningEnv(d=3)` added to training domains (no benchmark-specific WM data — design principle documented).
- **New design principles documented:** No benchmark-specific WM data; minimal generalized control tokens; control tokens never domain-specific.

**New files:** `src/environments/control_env.py`, rebuilt `src/environments/source_evaluation.py`

**Training domains:** 30 (added Kinship, SourceEval, LlamaConv phased)

**Next session:** Continue P1 control token architecture migration — prototype `optionState` for multiple-choice envs, then migrate TextFidelity to `ControlEnv` base. Research additional control token candidates.

---

### 2026-10-16 (Session 39) — P10-P11 + P1-P4: Research, Chat, WM Fixes, Books

**Full cycle: P10 (research), P11 (chat interface), P1 (corpus/traversal), P2 (design note), P3 (corpus growth), P4 (TextPred investigation)**

- **Post-training benchmarks (S38 run)**: MSI **4.41** (+93% from 2.29), CLS **+63.7pp** (+6.7pp). Calibration 49→98%, TopicCont 22→99%. TextReview decision accuracy 0→75%. 7/7 domains show CL benefit. StreamingQA BWT positive (+8.3%).

- **Research review (P10)**: Surveyed 2026 papers. NeSyBiCL validates WM+AN architecture (System 1/2 split). DRIFT benchmark validates task-free streaming. Graph condensation may address WM cost.

- **Human chat interface (P11)**: `scripts/chat_sandbox.py` — interactive REPL, TextGen+WM pivot candidates, transcript logging. Baseline: incoherent (no conversational training yet).

- **WM neighbor index bug found and fixed (P1/P4)**: `_neighbors` adjacency index was never serialized — all loaded checkpoints had broken activation spreading. Rebuilt on load from edges. This affected ALL benchmarks using loaded checkpoints.

- **Batch decay (P1)**: `_apply_decay()` now runs every 100 sequences instead of every sequence. Uses `decay^N` for mathematical equivalence. **4.8x speedup** on large WM (326K edges). Lazy decay on read bookmarked for future.

- **WM-sees-everything policy established**: Added to CLAUDE.md. The leading WM should contain ALL data the agent has processed. Training script now feeds full TextGen corpus to WM during build.

- **10 public domain books added to corpus (P3/P4)**: Alice in Wonderland, Grimm's Fairy Tales, Aesop's Fables, Tom Sawyer, Treasure Island, The Jungle Book, Peter Pan, Robinson Crusoe, Pride and Prejudice, Frankenstein. Corpus: **205K → 1.68M tokens** (6.5K → 43K sequences).

- **TextPred root cause + fix**: 8/12 answer tokens missing from WM entirely. Books provide natural coverage. TextPred: **18% → 51.7%** with books + neighbor fix.

- **Collaboration policy updated**: Added "explain the problem first" rule to CLAUDE.md — explain what/why/how before writing any code, get confirmation.

- **Next session**: Run 27-domain training with corpus-enriched WM + all fixes. Continue P5 cycle.

---

### 2026-10-16 (Session 38) — P9: Cooperative Knowledge Acquisition + Full Training Run

**P9 — Cooperation & Integrity: CooperativeAcquisitionEnv**

- **CooperativeAcquisitionEnv built** (`src/environments/cooperative_acquisition.py`): Three-phase environment — agent detects WM gaps, acquires knowledge from pre-cached LLM responses, verifies absorbed knowledge. Reward: +3.0 for full gap→absorb→verify cycle, +1.5 correct without absorption, -1.0 wrong. Tracks gaps_detected, gaps_closed, false_gaps. Smoke tested: WM grew 180→212 nodes from absorption. Added to training script as domain 27.

- **Full training run completed** (26 domains × 200 eps, 55.7 min): TextGen loss 1.72, interleaved 40 rounds with 4-phase TextFidelity curriculum.

- **MSI: 2.29 → 4.41** (+93%). Calibration **49→98%** (+49pp), TopicCont **22→99%** (+77pp) — both were benchmark-only before S37, now trained. Math 99%, Facts/Cat/Seq 100%. TextPred dropped 27→18% (WM noise). GapDetect held at 69%.

- **CLS: +57 → +63.7 pp** (+6.7pp). GapDetect upgraded MODERATE→STRONG CL. TextPred upgraded NEGATIVE→WEAK CL. **7/7 domains now show CL benefit** (was 5/7).

- **Full-loop benchmark**: 100% option vs 33% generation (67pp gap persists). TextReview decision accuracy **0→75%** (+75pp). Production quality 1.01.

- **StreamingQA**: Final accuracy 47% (down from 83% — enriched WM noise), but BWT turned **positive (+8.3%)** — later knowledge helps earlier questions. Genuine knowledge compounding.

- **Next session**: Run training with 27 domains (including CoopAcq). Continue P10 cycle. Address TextPred regression, GapDetect plateau.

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

---

## Sessions 1-26

### 2026-10-13 (Session 26) — Project Review + IDF Normalization

- **Project review** (5 sessions since Session 22): Assessed all priority tiers. Key findings: P1 stop-word normalization is most impactful change, P3 is architecture-blocked (retrieval discrimination 20.2%), P9 extrapolation merged into P1 (same concept), bAbI paused (178 min with no output), P10→P9 and P11→P10 renumbered.
- **Roadmap restructure**: Merged P9 (Extrapolation) into P1 (Raw Data Learning). Renumbered P10→P9, P11→P10. Marked validated milestones (arXiv, Shakespeare, confidence gating, self-play). Added architecture blocker note to P3. bAbI moved to "Paused" in P8.
- **IDF normalization implemented** (`_idf_weight` method in WM): `weight / sqrt(freq_a * freq_b)` applied to `_get_top_neighbors()` and `compute_edge_affinity()`. Results: structured MSI improved 5.12→**5.33** (+0.21). Raw TextPred regression reduced from -6.9% to -4.9%. No >5% regressions. TopicCont improved 96.8%→98.1%. Partially addresses Edge Weight Saturation critical challenge.
- **Killed bAbI background task** (178 min CPU, 1.2GB RAM, zero output due to Python buffering). Environment needs efficiency fix before scaling.
- Next session: Continue P10 (External Research) first pass, then P1 cycle.

---

### 2026-10-13 (Session 25) — P7→P10: Agent Distillation, Cross-Topic Transfer

- **P7 Agent distillation**: Built `experiments/agent_distillation_test.py`. Agent A absorbs Agent B's generated outputs (not direct WM merge). **100% distillation efficiency** — output absorption gives identical benefit to direct merge. Zero dilution. observe_sequence() confirmed as universal knowledge absorption interface.
- **P8 bAbI**: Still running from Session 23 (144+ min CPU). Output still buffered. Skipped.
- **P9 Cross-topic transfer**: Solar→Physics +1.6%, Physics→Solar +2.2%. Small but positive — shared scientific vocabulary provides modest transfer between related topic clusters.
- **P10 Self-play with reputation**: Confirmed already validated in Session 21 trust tournament (cooperation dominates with reputation). Rotated to bottom.
- **Roadmap rotation**: All worked items rotated in P7-P10. P7 distillation moved to Validated, added adversarial distillation as new item. P9 cross-topic moved to Validated. P10 self-play rotated to bottom.
- Next session: P11 (External Research) then P1 cycle. Full P1→P10 cycle completed across Sessions 24-25.

---

### 2026-10-13 (Session 24) — P1→P6: Raw MSI, Confidence Extrapolation, arXiv Absorption

- **P1 Raw MSI benchmark**: Built `experiments/raw_msi_test.py`. Replaced structured fact triples with raw natural-language sentences in unified WM. **MSI-neutral** (+0.15): knowledge domains completely unaffected (Math 99.1%, Facts/Category/Sequence 100%). **TextPred regresses -6.9%** — function words from raw facts compete with text prediction domain. Points directly at Edge Weight Saturation hard challenge. Stop-word normalization promoted to P1 top priority.
- **P2 Confidence gating on harder domains**: Built `experiments/confidence_extrapolation_test.py`. Tested write-back on logical extrapolation (76.7% baseline). **Solar system: 70.5%→90.5% (gate=0.5, +20%)**. **Physics: 38.4%→67.5% (gate=0.9, +29%)**. Higher thresholds work better on harder domains. Confidence-correctness correlation holds: gap +0.279 (solar), +0.072 (physics). Oracle ceiling 100% — large headroom remains.
- **P3 Retrieval discrimination measured**: ResponseQuality at **20.2%** (random). Compact state doesn't expose response content for comparison. Blocked by Retrieved Candidate Comparison architecture challenge.
- **P5 arXiv absorption pipeline**: Built `experiments/arxiv_absorption_test.py`. Fetched 10 cs.AI papers via arXiv API (curl fallback for SSL). +966 nodes, zero dilution, 5/5 retrieval. First scientific paper absorption validated.
- **P6 Benchmark sweep**: MSI 5.30, creativity 96.9%, zero dilution. No regressions.
- **Process improvements**: Added explicit item rotation rule to CLAUDE.md. Added Priority 11 (External Research & Integration) to roadmap. Rotated worked items in P1, P2, P3, P5 roadmap sections.
- **bAbI 1000-eps task** still running from Session 23 (task bylh3j7xi, 85+ min CPU).
- Next session: P7 cycle. P1→P6 completed this session.

---

### 2026-10-13 (Session 23) — P4: Creativity Benchmark (Compositional Novelty)

- **Creativity benchmark built** (`experiments/creativity_benchmark.py`): Tests transitive inference — agent must compose independently taught fact chains (A→B + B→C → A→C). Three chain types: Capital→Continent, Symbol→State, Member→Super-category. Verified no data leakage (test relations never taught).
- **Key finding — direct training kills composition**: Direct-only training → 100% direct recall but 18.1% transitive (below random 20%). The AN over-specializes on taught relation patterns. Untrained baseline was 56.2% — the WM has the information, but direct training makes the AN ignore it.
- **Mixed training unlocks creativity**: Training on both direct and transitive questions → **76.9% transitive + 100% direct**. Extended direct-only (400 eps) partially recovers to 40.6%. The AN can compose when given compositional training signal.
- **Roadmap rework committed**: Strategic reprioritization (corpus expansion, benchmark difficulty, automation, new domains). Creativity benchmark added to P4 with 6 observable proxies. Unexplored areas section added.
- **P5 Shakespeare absorption**: Built `experiments/shakespeare_absorption.py`. Downloaded Romeo and Juliet from Project Gutenberg (25K tokens, 3,538 unique). Absorbed 5,783 sequences into WM at 3x repetition. Results: +3,535 nodes, +130K edges, **zero dilution** on factual queries. Source-tagged retrieval works. REPLY-format retrieval fails (token too common). Style signal gap negligible (-0.006) — AN needs training for style discrimination.
- **P6 Benchmark sweep**: Built `experiments/benchmark_sweep.py` — one-command regression check running MSI + creativity + absorption. Structured JSON logging to `sweep_history.json`. Baseline sweep: MSI 5.31, creativity 90.6% (mixed), zero dilution. ~8 min runtime. Regression thresholds set for all domains.
- **P7 Scale merge test**: Built `experiments/scale_merge_test.py`. Merged Shakespeare WM (3,553 nodes) into facts WM (180 nodes) — **20.6x scale increase, zero dilution**. Geography 100%→100% (no AN retraining). Fact pivots 4/4. Shakespeare pivots 0→15 post-merge. Architecture validated at 20x node scale.
- **P8 bAbI expansion**: Ran Tasks 1-5 at 200 eps — all near-random (23.1% avg). These tasks need 1000+ eps (Task 1 was 77.8% at 1000 eps in Session 19). Tasks 1-3 at 1000 eps started but takes 40+ min — needs to be a background/overnight task. Confirms need for P6 automation for long-running experiments.
- **P9 Extrapolation difficulty scaling**: Tested blank rates 0.1, 0.3, 0.5 on solar_system and physics. **Focus effect increases with difficulty**: solar +15.5%→+27.3%, physics +37.9%→+49.7%. No degradation at higher blank rates — focus accuracy actually improves (more blanks = more training signal). 30% and 50% produce identical results (seed/cache artifact to investigate). Architecture handles harder extrapolation without modification.
- **P10 Self-play confirmation**: Quick self-play (200 eps × 3 gen) confirms defection equilibrium without reputation. Gen 0: 86% cross-domain (random partner shares), Gen 1-3: ~20% (nobody shares). Stable defection. Reputation-persistent self-play is the validated fix (from Session 21 trust tournament).
- **bAbI 1000-eps still running** as background task (bylh3j7xi). Check output when complete.
- Next session: P1 cycle. Full priority cycle completed (P4→P10). Key session pattern: WM absorbs faithfully at any scale, AN needs training signal for each new capability. Focus effect increases with difficulty. Self-play needs reputation for cooperation.

---

### 2026-10-13 (Session 22) — P2/P3: Confidence Gate + Conversational Development

- **P2 Confidence-gated write-back (Transformer AN)**: Strong confidence-correctness correlation confirmed (gap +0.425 facts, +0.443 sequence). Thresholds ≥0.7 match oracle performance. Low thresholds (0.0, 0.3) regress — too much noise. Baseline already 100% at 200 eps so write-back can't improve, but confidence gating is validated as safe proxy for oracle filtering.
- **P3 Agent-to-Agent conversation**: Built `experiments/conversation_samples.py`. Two specialist agents (Geo, Sci) exchange knowledge via REPLY-delimited dialogue. Post-exchange: Agent B learned 3/3 geography facts from conversation. Retrieval discrimination is the main bottleneck (AN picks wrong candidate from multiple REPLY matches).
- **P3 Summertalk ↔ Llama**: Built `experiments/llama_conversation.py`. Summertalk asks Llama 15 novel questions, absorbs responses, verification test. **64% retention** (9/14) from single conversation, no retraining. WM grew +154 nodes, +154 vocab tokens. CFI (fluency index) grew 0.39→32.74. Complex sentences absorbed and echoed back nearly verbatim.
- **P3 Absorption fidelity test**: Built `experiments/fidelity_test.py`. Tests how faithfully Summertalk reproduces Llama's responses at 1x/3x/5x absorption volume. **Results: baseline 4% → 1x 52% → 3x 99% → 5x 99% content fidelity.** At 3x volume, 20/20 responses reproduced near-verbatim. Only losses from tokenizer stripping punctuation. WM absorption is near-perfect.
- **Project review (Session 22)**: Full roadmap consolidation. Identified retrieval discrimination as the #1 blocker across chat, fidelity, and agent dialogue. Reorganized priorities, removed completed items from roadmap, added source-aware emulation and interleaved fidelity test concepts. Strategic analysis: absorption works, cooperation works, self-directed learning works — retrieval ranking is the critical bottleneck.
- **New roadmap items**: Source-aware emulation (Llama/Shakespeare/general switching), interleaved fidelity test, Shakespeare corpus absorption, scientific papers as training data.
- Next: Fix retrieval discrimination (train AN on retrieval-ranking tasks), Shakespeare corpus, confidence gating on harder domains.

---

### 2026-10-12 (Session 21) — P10: Self-Play Games (Cooperation & Integrity)

- **Knowledge Exchange Game**: Built `KnowledgeExchangeEnv` — two-agent cooperative game with non-overlapping knowledge domains. Player has geography, partner has science. Actions: answer (0-4) + share (5). Share writes teaching sequences to partner's WM via `observe_sequence()`. Two-phase step: answer then share decision.
- **Cooperative test results**: Cooperation benefit **+83.4%** cross-domain accuracy (18.5% solo → 100% with cooperative partner). Agent learns selective sharing (33% share rate). Receiving knowledge even without share action gives +81.5%.
- **Adversarial deception**: Added `deception_rate` parameter — partner swaps correct answer with distractor in shared sequences. Tested 0%, 25%, 50%, 75%, 100% deception rates.
- **Adversarial results**: WM naturally resilient to minority deception. 25% deception: still 100% cross-domain. 50%: 81.6%. 75%: 96.6% (surprising resilience). **100% deception catastrophic**: 0% cross-domain AND own-domain drops 88.8%→52.4% (WM poisoning). Cooperation only harmful at 100% deception.
- **README updated**: Agent Capabilities section with milestones, logical extrapolation results, architecture naming.
- **Trust Game**: Built `TrustGameEnv` with 8 partner strategies (always_cooperate, always_defect, tit_for_tat, generous_tit_for_tat, proportional, pavlov, grudge, random) + mixed population mode. Two-phase step with cooperation history tokens in WM context.
- **Reciprocity emerges at 1000 eps**: Agent learns 100% share rate with cooperators, 0% with defectors. Mutual cooperation with tit-for-tat (220 shares → 312 received). Initially exploited grudge partners (free-riding on initial goodwill).
- **Reputation system**: Cross-episode reputation persists across resets. Partners condition initial cooperation on lifetime share rate. **Mixed population: cooperation converges as optimal** (100% share rate, 98.6% cross-domain).
- **Tournament (4 agents × 9 opponents)**: Mixed-trained agent dominates at **81.5%** avg overall, **83.2%** avg cross-domain — 10%+ ahead of all others. Cooperative strategy is the robust optimum. Defect-trained agents are brittle (96% vs cooperators, 19% vs tit-for-tat).
- **Trust + Deception**: Cooperation remains beneficial even at 75% deception (85.6% cross-domain vs ~20% baseline). WM naturally resilient to minority poisoning.
- **Ethics through incentive confirmed**: Agent cooperates not because we constrained it, but because reputation + conditional partners make cooperation the highest-EV strategy. Exploitation is punished by future partners withholding cooperation.
- **Self-play (4 generations)**: Classic exploit/counter-exploit oscillation. Gen 2-3 find mutual cooperation (98.3%), Gen 3 exploits Gen 2, Gen 4 collapses to defection (22.3%). **Confirms reputation is essential** — without it, cooperation is unstable in self-play.
- **Three cooperation dynamics validated**: (1) Unconditional exchange: +83.4% benefit, resilient to 75% deception. (2) Trust game with reputation: cooperation is dominant strategy. (3) Self-play without reputation: oscillates and collapses. Reputation is the mechanism that stabilizes cooperation.
- **P1 Multi-format teaching expansion**: Attempted adding raw subsequences to geography/science/taxonomy. **Negative result** — creates positional co-occurrence edges that interfere with temporal sequences in unified WM. MSI dropped 5.31→3.25. Reverted. Multi-format only works for inherently sequential domains. Relational domains need relation triples.
- **P1 Raw sentence teaching test**: Built `experiments/raw_teaching_test.py` — tests 5 conditions (structured, raw 1x/3x/5x/10x) at 200 and 1000 eps. **Result: 100% across ALL conditions.** FactsQA is too easy — entity tokens create strong co-occurrence signal even with function word noise. Need harder benchmarks (MSI multi-domain) to find where raw teaching degrades.
- Next: P2 cycle. P1 raw teaching needs MSI-level stress test.

---

### 2026-10-12 (Session 20) — P2→P9→P3: Unified Focus, Extrapolation, Absorption

- **Write-back decomposition**: Isolated what drives write-back improvement. Context-only rehearsal: +1-6%. Option-only: mixed. Full (ctx+opt): +8-19%. **Correct-only: 100%** on both topics — self-reinforcing virtuous cycle confirmed.
- **Focus + write-back scaling (1000 eps)**: Focus rate increases with training (16%→53%), combined F+WB reaches 87.9% solar (+22.7% over baseline). Agent learns to use focus as training progresses.
- **Consolidated focus mechanism**: Identified that focus (ReadingWrapper) and write-back (WriteBackWrapper) are functionally identical — both call `observe_sequence()`. Consolidated into unified ReadingWrapper with `reflect_on_answers=True`. After each task answer, agent sees its own answer and decides whether to focus (reinforce) or skip.
- **Unified focus results (1000 eps)**: Focus+reflection 86.4-86.7% vs blind write-back 81.3-87.3% — **matches or beats** blind write-back with learned discrimination. Full (read+reflect) reaches **91.8%** on solar system.
- **Logical extrapolation all topics (1000 eps)**: Unified focus adds **+14.7% average** across all 6 topic domains. Physics +28.4%, ancient civilizations +17.1%, geography +17.1%. Average: 21.1% (no teach) → 62.0% (related) → **76.7%** (+ focus).
- **Absorption pipeline with unified focus**: Continuous reading pipeline updated with `reflect_on_answers=True`. Wikipedia absorption: WM 46→812 nodes, FactsQA maintained (61→62%), coherence improved (bigram 0%→16%, discrimination 40%→50%). Agent focuses selectively (13% of segments, 14% of reflections).
- **README updated**: Added Agent Capabilities section with milestones for knowledge acquisition, self-directed learning, self-knowledge, conversational ability, and knowledge integration.
- **Design principle confirmed**: One mechanism (focus) replaces two separate ones (focus + write-back). Discrimination ability emerges from training, not from engineered filtering.
- Next: Games and self-play environments (P10), higher-difficulty benchmarks, self-directed exploration.

---

### 2026-10-12 (Session 19) — P8→P9→P1: bAbI + Logical Extrapolation + Multi-Hop Recency

- **P8 bAbI Task 1**: **77.8%** at 1000 eps → **79.8%** at 500 eps (8-channel) — beats LSTM baseline (50%). Edge recency channel is 100% discriminative for single-fact QA.
- **P8 bAbI signal diagnostic**: Built `babi_diagnostic.py`. Edge recency: 100% rank 1 (task 1), 50% (task 2), 18% (task 3). Multi-hop tasks need richer signal.
- **P8 Multi-hop diagnostic**: Built `babi_multihop_diagnostic.py`. 2-hop edge recency chain (object→person→location) gives **86%** accuracy on task 2 stories — confirms multi-hop reasoning works through recency chains. Task 3 ("before") needs temporal comparison, not just max recency.
- **P1 Multi-hop recency channel (8th channel)**: Added `compute_multihop_edge_recency()` to WM — domain-general 2-hop recency via pivot discovery. State tensor now 109d (was 104d). No regression: task 1 100% signal, math 99.2%. Task 1 converges faster: 79.8% at 500 eps (was 24.2% with 7-channel).
- **P9 Logical Extrapolation (new)**: Built `LogicalExtrapolationEnv` and experiment. Solar System (10% blanks): **52.7%** (+30.9% vs baseline). Biology (30% blanks): **49.3%** (+32.0% vs baseline). Related articles provide ~+18% advantage over unrelated.
- **Project updates**: Summertalk naming in CLAUDE.md. Training data rules (no Claude-sourced data). Architecture evaluation recurring item. P9 Logic added, P9→P10 Self-Play renumbered.
- Next: bAbI task 2 at 1000+ eps (long run), logical extrapolation suffix matching, format generalization for new domains.

---

### 2026-10-12 (Session 18) — P2→P3→P5→P6→P7: Full cycle + project review

- **P2 Confidence-gated writing**: Implemented, but write-back needs hypothesis buffer — even oracle-correct writes regress sequence. Deferred.
- **P3 Unknown-topic detection**: Expanded noise word filter fixes template-match leakage (8/8 unknown topics rejected).
- **P5 Transformer AN integration**: All 9 benchmark scripts now default to TransformerActionNetwork.
- **P6 MSI update**: **5.31** (was 4.04). Math 99.4%, Facts/Category/Sequence 100%, Calibration/GapDetection 100%.
- **P7 Focus selectivity scaling**: Selectivity improves with training budget: 57%→75%→**80%** good at 200/500/1000 eps. Matches blind absorption while focusing on only 15-20% of segments.
- **Project review**: Added primary goals (continual learning → autonomous agent → generalization → ethical foundation), anti-goals, and design principles to CLAUDE.md. Added 5-session review checkpoint. Tool-use item expanded in roadmap.
- Next: P8 (bAbI with edge recency) or P1 cycle restart.

---

### 2026-10-11 (Session 18, earlier) — P2→P3→P5: Confidence Gate + Unknown Detection + Transformer Integration

- **P2 Confidence-gated writing**: Wired `set_confidence()` into `WriteBackWrapper`. Tested across thresholds (0.0–0.9) on facts and sequence. Key finding: write-back helps facts (+3%) but regresses sequence (-20%) — even oracle-correct-only writes regress sequence (-19.6%). Root cause: `observe_sequence()` shifts WM edge weights, disrupting the signal the AN learned. **Needs a non-destructive hypothesis buffer before write-back is viable across domains.** Deferred.
- **P3 Unknown-topic detection**: Diagnosed template-match leakage — "tell me about <unknown>" matched on `tell`/`about` template tokens, returning random answers. Fix: expanded noise word filter in `chat.py` with ~80 functional words. Known topics 5/5 correct, unknown topics 8/8 rejected (was 6/8).
- **P5 Transformer AN integration**: All benchmark scripts now default to TransformerActionNetwork (`--transformer` on by default, `--mlp` fallback). Updated: v2_protocol, new_tasks_benchmark, cross_domain, multi_hop_test, multi_hop_cross_domain, co_evolution_test, image_classification_test, shuffled_wm_test, wiki_enrichment (9 scripts total).
- Next: P5 remaining (confidence head, AN-controlled pivoting) or cycle to P6.

---

### 2026-10-11 (Session 17) — P8→P1: Edge Recency + bAbI + Interleaved Regression + TextGen

- **Edge recency signal**: 7th per-option channel. Edges track `recency` (exponential decay at 0.99). Episodic location tracking: 20%→87.8% at 2000 eps. No regression on existing benchmarks.
- **bAbI environment** (`src/environments/babi.py`): Adapter for Facebook's 20 QA tasks. Baseline results: tasks 1-3 at random (20-26%) — root cause: WM had only semantic memory, no episodic. Edge recency is the solution.
- **Interleaved regression RESOLVED**: Transformer AN eliminates MLP's 40%+ regression. Sequence 100%→100%, Facts 100%→100%, TextGen no regression. MLP can't adapt to shifting signal distributions; Transformer's self-attention handles it.
- **TextGen RESOLVED**: 46.5%→**98.3%**. Root cause was teaching data mismatch — `text_starter_library` (random combos) was used instead of `text_generation_starter_library` (pattern-matched). With correct data, 98%+ at 200 eps cold and interleaved.
- **Analogy training budget investigated**: WM signal is 98% correct across "any channel" but no single channel is reliable (best=34%). The AN must learn conditional channel weighting, which requires 2000+ eps. Not a blocker — just inherently harder.
- **CLAUDE.md**: Added collaboration rule — discuss issues before implementing.
- Next: P2 cycle. Apply edge recency to bAbI. P1 remaining: learned query decomposition, multi-format expansion.

---

---

### 2026-10-11 (Session 16) — P7: Wikipedia Integration + Real-World Data Pipeline

- **Wikipedia crawler** (`src/data_generators/wiki_crawler.py`): Fetches article plaintext via Wikipedia API (stdlib only — urllib + json). 48 seed articles spanning science, geography, history, math, tech, biology, arts. Disk cache for instant re-runs. Link discovery for continuous crawling.
- **Continuous reading pipeline updated**: Replaced hand-written corpus text with real Wikipedia data. `--wiki-articles N` flag controls how many articles per round. Pipeline validated: WM grew 52→1088 nodes from 15 Wikipedia articles across 5 rounds.
- **Results with Wikipedia data**: FactsQA +1.4-2.6% from Wikipedia absorption. Focus selectivity 7-10% — AN correctly conservative with unfamiliar vocabulary. Discrimination dropped 87%→73% after absorbing 1000+ new tokens (expected — new vocab lacks structural patterns yet).
- **Absorption roadmap updated** (`docs/absorption_roadmap.md`): Added Wikipedia components. Next steps refocused on scaling focus training with real data, investigating discrimination drop, tuning focus cost/frequency.
- Next: Return to normal roadmap cycle. P7 absorption items tracked in `docs/absorption_roadmap.md`.

---

### 2026-10-11 (Session 15) — P7: Absorption Learning + Self-Directed Focus

- **FocusEnv** (`src/environments/focus.py`): AN reads text segments, chooses focus (re-observe, strengthen WM edges) or skip. Separate focus AN learns selectivity over rounds (48%→60% good text preference). FactsQA +7.3% from focus-driven reading.
- **ReadingWrapper** (`src/environments/reading_wrapper.py`): Unified AN learns task + reading simultaneously. 6 actions: 5 task answers + 1 focus. **Selective focus beats blind absorption**: 67.3% vs 64.9% (+2.4%). AN focused on only 2/80 Llama segments.
- **Transformer extra actions**: Extended `TransformerActionNetwork` to support `num_actions > num_options`. Focus logit computed from context token via `extra_action_head`. No regression on existing benchmarks.
- **Llama integration validated**: Local Llama 3.1 (ollama) produces text the AN selectively focuses on. AN chose Llama output over synthetic text, improving scores.
- **Natural text teaching** (`src/data_generators/natural_text_generator.py`): Natural sentences replace relational triples. FactsQA 100%, Category 100% — identical accuracy. Denser graph (2641 vs 1316 edges). Triples are now optional training wheels.
- **WM coherence scoring**: `score_sequence_coherence()` measures bigram co-occurrence and positional order quality in token sequences.
- **Absorption roadmap updated** (`docs/absorption_roadmap.md`): Phase A validated (focus supersedes quality gate). Updated with results and revised next steps.
- Next: Scale focus training, build coherence benchmark (B1), continuous Llama reading pipeline, integrate natural text teaching into all benchmarks.

---

### 2026-10-11 (Session 14) — P3→P4→P5: Chat REPL + Gap Detection + Coverage Report

- **Conversation teaching data generator** (`src/data_generators/conversation_generator.py`): 313 Q&A sequences with REPLY delimiter. Full-sentence chat responses: "tell about Japan" → "Japan is in Asia and its capital is Tokyo".
- **Chat data collection mode**: `--collect file.json` saves approved/corrected exchanges. `--load file.json` teaches collected data. Commands: `/good`, `/correct <response>`, `/skip`.
- **Unknown-topic detection**: Content-only token search rejects queries with no WM coverage. "what is quantum physics" → "I don't have information about that." Zero wrong answers on unknown topics.
- **Plural normalization**: Tokenizer strips trailing 's' (mammals→mammal). Fixes "what are mammals" matching.
- **Gap Detection env** (`src/environments/gap_detection.py`): 100% accuracy. Key: using all option tokens as context gives perfect signal separation (answerable=0.2, unanswerable=0.0).
- **Insight benchmark: 93.5% (A)**: Context Recall 77.4% B, Topic Continuation 96.8% A, Calibration 100% A, Gap Detection 100% A.
- **Coverage report** (`experiments/coverage_report.py`): WM vocab, relation density, and chat query coverage analysis. 15/19 test queries get correct REPLY matches, 4/19 unknown topics correctly rejected.
- **MSI updated to 5.1302** (+27%): Gap detection added to alignment factor.
- **WM Merge benchmark** (`experiments/wm_merge_benchmark.py`): Agent absorbs another agent's WM and immediately uses the knowledge WITHOUT retraining. Taxonomy 19.5%→100% (+80.5%), geography stays 100%. Validates Agario concept.
- **Response Quality env** (`src/environments/response_quality.py`): AN learns to identify well-structured responses (56.3% at 500 eps, 20% baseline). Distinguishes quality levels: complete sentences > terse answers > scrambled > irrelevant.
- **Conversation Absorber** (`src/environments/conversation_absorber.py`): Pipeline for selective knowledge absorption from conversations. AN evaluates segment quality → high-scoring segments get absorbed into WM via standard `observe_sequence`. Architecture works end-to-end; quality discrimination needs more training budget.
- Next: P8 (Public Benchmarks). Refine quality evaluation with more training data. Connect absorber to open-source model conversations.

---

### 2026-10-10 (Session 13) — D2 Benchmarks + Write-Back + Public Benchmarks + Self-Play

- **Delayed write-back with transformer**: WB-Correct + Transformer → Analogy 70%→100%. Delayed write-back unnecessary — transformer is accurate enough that immediate WB-Correct is optimal. WB-All still toxic (FactsQA -10%).
- **`delay_until` parameter added to WriteBackWrapper**: Built but not needed at current accuracy levels.

- **Difficulty 2 benchmarks** (transformer AN, 500 eps): FactsQA 100%, Category 100%, Calibration 100% (perfect at d2). Math 78%, ContextRecall 64%, TextGen 71% (solid B). Sequence 52%, Analogy 48% (need more WM coverage for d2 relations).
- **Interleaved regression resolved**: Transformer eliminates the regression — Sequence 100% both cold and interleaved (MLP dropped 81%→59%).
- **Public benchmarks roadmap** (P8): bAbI tasks as first target (relational QA maps directly to our format). CLUTRR for multi-hop. StreamingQA for continual learning. Benchmark adapter architecture planned.
- **Self-play games roadmap** (P9): Cooperative Knowledge Exchange, Trust Game, Shared World Building, Tournament Format. Explicit incentives for cooperation, penalties for deception. Tests emergent social behavior and alignment.
- Next: P2 (AN→WM Write) — delayed write-back, confidence-gated writing. Push Sequence/Analogy d2 with expanded teaching data.

---

### 2026-10-10 (Session 12) — P3→P6: Insight + Calibration + Transformer AN + MSI

- **Context Recall**: 18% → **74.1%** (transformer, sessions). Cross-episode WM contamination fixed.
- **Topic Continuation**: 23% → **96.5%** (transformer). Format generalization cascaded.
- **Confidence Calibration**: 21% → **100.0%** (transformer). Fixed unknown position + transformer attention = zero timidity, perfect unknown detection.
- **Insight average**: 20.8% → **90.2% (A)** with transformer AN.
- **Transformer AN head**: Updated for 6-signal compact state. Math 50→99%, Analogy 28→98%, Sequence 61→100%, Facts 82→100%, Calibration 87→100%.
- **MSI with transformer**: **4.0420** (3× original 1.3402). K=1.900, E=1.103, A=1.928.
- **Tooling (P6)**: Added `--transformer` flag to insight benchmark and MSI. Both run with either MLP or transformer AN.
- **README built**: Performance history, MSI, and all benchmarks for GitHub landing page.
- Next: P1 (Format Generalization) — interleaved regression fix, TextPred improvement. Scale testing. Help-seeking environment.

---

### 2026-10-10 (Session 11) — P1+P2: Format Generalization + AN→WM Write + MSI

- **Suffix matching + multi-format teaching** (P1): Sequence 20%→80.7% (+61.2%), Analogy 20%→57.7% (2000 eps), Category→100%, TextGen→46.5%. WM signal is perfect — correct answer uniquely highest in 100% of test cases. No regression on existing domains.
- **AN→WM write-back** (P2): Write-back (correct only) improves Analogy +21.8% (31.3%→53.1%). Write-back (all) is toxic — collapses to random. Deliberation (10-action) too complex for 500 episodes. Key insight: natural reinforcement through the existing framework, no meta-tokens needed.
- **Model Strength Index (MSI)** built: MSI = Knowledge × Efficiency × Alignment. Baseline MSI=1.3402. Incorporates accuracy NScores, WM efficiency, and calibration alignment.
- **Design principles added to CLAUDE.md**: "Smallest change for biggest impact", "Observe don't engineer", "Generalize across domains".
- **Agario concept** added to roadmap (P7): multi-agent WM integration and agent distillation.
- Next: P3 (Conversational Ability) — build help-seeking environment, extend MSI. Delayed write-back and confidence-gated writing for P2.

---

### 2026-10-10 (Session 10) — New Tasks + Insight Benchmarks + Position-Invariant Retrieval

- **7 new environments built**: AnalogyEnv, CategoryMembershipEnv, SequenceCompletionEnv, TextGenerationEnv, ContextRecallEnv, TopicContinuationEnv, ConfidenceCalibrationEnv.
- **New task benchmark results** (unified WM, no format cheating): Category 80% A, TextGen 34% D, Analogy 19% F, Sequence 20% F. Exposed positional rigidity — WM can't triangulate when query format differs from teaching format.
- **Position-invariant retrieval added**: Pairwise unpositioned scoring, neighbor overlap, automatic fallback in existing channels when positional matching fails. No regression on existing domains, but AN doesn't yet learn to use fallback signals in 500 episodes.
- **Insight benchmarks established** (floor numbers): Context Recall 18% F, Topic Continuation 23% F, Confidence Calibration 21% F. All at random — establishes baseline for incremental improvement.
- **Project direction clarified**: Core identity is "model insight" (in-sight) — AN meta-knowledge of its own WM. Long-term: AN self-directed WM editing, internal chain of thought, conversational ability built incrementally through benchmarks.
- Next: Improve attention processing for format generalization. Build training data for insight benchmarks. Develop AN→WM write capability (additive insight loop).

---

### 2026-10-09 (Session 9) — P3: Cross-Domain Unified WM Experiment

- **Unified WM experiment built and run**: Rewrote `experiments/cross_domain.py` — 3-phase design: single-domain baselines, unified WM (domain-specific expand), unified WM (all-domain expand). 4 domains: math, facts, text, image.
- **Strong positive transfer confirmed**: Unified WM (374 nodes, 7400 edges) is strictly >= single-domain baselines. Math 62.9% → 95.3% (+32.4%), Facts 58.0% → 81.1% (+23.1%). Text and image neutral (no interference). Average 50.8% → 65.2% (+14.4%).
- **All-domain expansion helps image**: Image 34.3% → 47.4% (+13.1%) with all-domain interleaved expansion — cross-modal transfer from text/facts to image.
- **No dilution**: Graph sizes are roughly additive. Unified graph nodes = sum of single-domain nodes. Token co-occurrence graph handles multi-modal knowledge without collision.
- Next: Break image accuracy higher. Planned environments (P3). Transformer AN head (P1).

---

### 2026-10-09 (Session 8) — P2: Image Tokenization + Classification

- **Image tokenizer built**: `src/data_generators/image_tokenizer.py` — MNIST download/load (raw gzip, no torchvision), 3x3 patch grid with 5 stroke-density bins (threshold=30). Produces 10-token sequences: `[r0c0:bin, ..., r2c2:bin, digit:label]`. 211 unique patterns vs 17 with 2x2.
- **ImageClassificationEnv built**: `src/environments/image_classification.py` — 5-option multiple choice, difficulty 1 (digits 0-4) and 2 (all 10). Same token-native API as other v2 envs.
- **WM triangulation produces perfect signal**: All test digits correctly identified from patch tokens alone (scores clearly separate correct vs incorrect).
- **AN training results**: Baseline 55.2% → Final 69.2% after 5 interleaved rounds (+14.0%). Trend: 55→60→64→65→69%. Standard tier (2000 pre-teach + 5×1000 expansion). First multi-modal domain validated.
- Next: Push image accuracy higher (comprehensive tier, more rounds). Cross-domain image+math+facts test. Transformer AN head (P1).

---

### 2026-10-09 (Session 7) — P1: Multi-Hop Traversal, Cross-Domain Validation, Architecture Review

- **Multi-hop WM traversal built**: `find_pivot_candidates()` discovers intermediate values from WM graph structure (domain-general: math 7+3→10, facts France→Paris, text cat→[verbs]). `query_with_pivot()` filters sequences by pivot. `get_multi_hop_compact_state_tensor()` provides 80d multi-hop state.
- **Cross-domain test**: Multi-hop is safely additive — no regressions on any single-hop domain. FactsQA +20.2% (59%→79%). EquivProof still at random (coverage bottleneck, not architecture).
- **Shuffled WM test PASSED**: AN relies on triangulation (zero relevance → 20.3% collapse), NOT positions (shuffle → 69.4%) or embeddings (randomize → 69.5%).
- **Architecture review completed**: Identified unique value proposition (separation of knowledge/reasoning, triangulation as retrieval, multi-hop without chain-of-thought). Mapped practical applications (knowledge-grounded decisions, continual learning, RAG replacement, fact-checking, lightweight agents).
- **Roadmap overhauled**: New P1 (break 80% ceiling: richer state, transformer head), new P2 (multi-modal tokenization: image, audio, physics), restructured all tiers.
- **Rich state representation (89d) broke 80% ceiling**: Added outside-only relevance, match confidence, edge affinity, context coverage. All domains now A grade: Math 85.6%/93.8%, Facts 80.3%, Text 99.1%. Average 76.3% → 89.7% (+13.4%).
- Next: Image tokenization (P2) or transformer AN head (P1).

---

### 2026-10-08 (Session 6) — P1→P3: Math Fix, Save/Load, Equivalence

- **Math report card variance fixed**: Root causes — expansion data overlap, inline vs discrete interleaving, insufficient training budget. Math D/F → B (77.2%, 70.1%). Overall average C → B (76.3%).
- **Save/load checkpoints built**: `src/training/checkpoint.py` — bundles WM+AN+optimizer+config.
- **Equivalence generator + proof env built**: Modular expression system (11 generators, Fraction arithmetic, extensible to algebra/constants/complex). Proof env revealed WM single-hop limitation.
- Next: Multi-hop traversal design, shuffled WM test.

---

### 2026-10-06 (Session 5) — P3→P4→P5: Text Env, Co-Evolution, Report Card

- **Text prediction corpus mode**: Built fill-in-the-blank from Wikipedia sequences. Position-preserving context gives perfect triangulation. 58.6% accuracy (1000 eps + interleaved). Added weighted correctness scoring (partial credit for same-category alternatives).
- **AN–WM co-evolution loop built**: Failure-driven WM expansion — collect AN failures, analyze knowledge gaps (no_signal/weak_signal/misleading), generate targeted teaching sequences. **79.1%** vs 77.5% baseline vs 61.0% random expansion. Targeted data beats bulk data by +18.1%.
- **Report card extended for v2**: Added v2_token architecture with train-from-scratch evaluation across TokenMath, FactsQA, TextPrediction. Current grades: Facts A (80.4%), Text B (80.0%), Math D/F (needs more training budget).
- **Roadmap cleanup**: Moved Token Graph Improvements (role-aware edges, hierarchical tokens, etc.) to `docs/deferred_ideas.md` — AN should learn these patterns, not have them baked in. Added AN–WM co-evolution and transformer architecture items.
- Next: P6 items (scale/performance), or revisit math training stability.

---

### 2026-10-05 (Session 4) — P3: Text Prediction + Teaching Sets

- **Text prediction env fully reworked**: Replaced 5-equally-valid-answer patterns with single correct + cross-category distractors. Added weighted correctness scoring (partial credit 0.3 for same-category alternatives). Pattern mode accuracy: 34.6% (up from 19.9% random).
- **Corpus mode built**: Dynamic fill-in-the-blank from real text (Wikipedia). Blanks uncommon words, preserves token positions for positional index matching. Perfect triangulation (10/10 correct=1.0, distractors=0.0). **58.6% accuracy** with 1000 episodes + 5 interleaved rounds.
- **Key insight**: Position-preserving context is critical — removing the blanked word shifts positions and breaks the inverted index. Context must be tokens *before* the blank, not the sequence with a gap.
- **Roadmap additions**: Transformer architecture for text AN (P4), AN–WM co-evolution loop (P4), weighted correctness scoring for text env (P2).
- Next: Push changes, continue P3 items (tiered math generator Tier 2+), or move to P4.

---

### 2026-10-04 (Session 3) — P1/P2: Multi-Op Math + Cross-Domain

- **Difficulty 2 (add+sub) validated**: 81.8% accuracy after interleaved training, 98% OOD, 100% novel compositions. Same generalization signature as addition-only.
- **Cross-domain experiment completed**: Math+Text WM gave +12% transfer to math, 0% interference to text. Positive transfer confirmed.
- **Text domain built**: TextPredictionEnv (next-token prediction), text teaching set generator (subject-verb, adj-noun, prep-noun, verb-object patterns), text starter library (minimal/standard/comprehensive tiers).
- **Key finding**: Harder tasks need more training budget — 500 episodes insufficient for difficulty 2, 1000 episodes + interleaved broke through.
- Next: Run cross-domain with full interleaved protocol. Consider text-specific v2 protocol run. Move toward P2 planned environments (self-adversarial, image, physics).

---

### 2026-10-04 (Session 2) — P1: Generalization + Teaching Sets

- **Generalization breakthrough**: OOD accuracy 96.5%, novel compositions 100% — exceeds in-distribution 70%. Proves AN reads WM knowledge, not memorizing.
- **Structural position-aware relevance**: Replaced input filtering with `0.8 * precision_outside + 0.2 * precision_any` scoring. No data ignored.
- **Math teaching set generator**: Multi-representation teaching (standard, commutative, inverse, result-first, equivalence chains). Starter library: minimal (308), standard (3516), comprehensive (9984).
- **ROADMAP rewritten**: Living operations doc with 6 priority tiers instead of phase checklist.
- Next: Multi-op math validation, second domain (text), cross-domain experiments.

---

### 2026-10-03 (Session 1) — P1: Token Graph World Model (v2)

- **TokenGraphWorldModel built**: Unbounded co-occurrence graph, positional sequence inverted index, compact 73-dim state tensor with triangulation.
- **TokenMathEnv built**: Character-level arithmetic, difficulty 1-3, token-native API.
- **v2 protocol validated**: 5-step experimental protocol confirmed. Interleaved training = breakthrough (20% -> 69.7%).
- **Key data structures**: `_token_pos_sequences` inverted index for triangulation, `_neighbors` adjacency dict for O(1) lookups.
- Next: Generalization testing, no-filter structural relevance, multi-representation teaching.
