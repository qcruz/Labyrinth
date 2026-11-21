# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**Incremental training v17 (S57, 15 domains, epoch 247, enriched WM ~393 nodes base):**

| Domain | Avg Acc (ep 238-247) | pp Above Random | Notes |
|--------|---------------------|-----------------|-------|
| GapDetect D1 | 87% | +67pp | Near ceiling |
| TokenMath D1 | 56% | +36pp | **+25pp from context fix (S57)** |
| Kinship D1 | 56% | +36pp | Climbing |
| FactsQA D1 | 54% | +34pp | Strong |
| SelfNoise D3 | 53% | +33pp | Climbing |
| Category D1 | 52% | +32pp | Stable |
| Equiv D1 | 49% | +29pp | **+18pp from context fix (S57)** |
| Sequence D1 | 33% | +13pp | Flat — needs investigation |
| SelfTrain D1 | 26% | +6pp | NEW (S57) — multi-phase learning |
| Memory D1 | 24% | +4pp | Redesigned D1 (S57) — needs time |
| AdvMath D1 | 21% | +1pp | NEW (S57) — near random |
| Logic D1 | 17% | -3pp | NEW (S57) — hit 37% in focused test |
| WikiComp D1 | 13% | -7pp | NEW (S57) — needs leading WM |
| LlamaConvo D1 | 100% | n/a | Full pipeline |

Controls: optionState, submit, decompose, review, evaluate, absorb, retrieve, generate. All 8 active on ALL domains. TextGen available everywhere. Checkpoint: `checkpoints/incremental_v17.pt` (epoch 247).

**Key changes (S57):** Context stripping bug fix in `_do_submit` (TokenMath +25pp, Equiv +18pp). Memory D1 redesigned to ordered domains. 4 new domains added (AdvMath, Logic, WikiComp, SelfTrain). Domain count 11→15.

**MSI/CLS not current** — last run was S46 (MSI 1.12, CLS +6.6pp) using old training approach. Need fresh MSI/CLS run after v17 integration.

**Training:** 15 domains (11 at D1 + SelfNoise D3 + LlamaConvo D1/D2 + AdvMath D1 + Logic D1 + WikiComp D1 + SelfTrain D1), incremental 10 epoch blocks, 3 random domains per epoch. Enriched WM (~393 nodes base). Full leading WM (45K nodes, 2.8M edges) for benchmarks.

---

## Priority 1 — Full Integration & Benchmark Retooling

Build and test benchmarks that evaluate the full WM+AN+TextGen pipeline, not just 5-way selection.

### Next Steps
- **Fresh MSI/CLS run**: Stale since S46. Need updated scores after context fix and new domains.
- **Sequence domain signal fix (S75)**: Root cause identified — no sequential teaching data + flat decay (0.99999). Fixed: added 275 sequential teaching sequences, decay set to 0.9. Step-1 counting now 100% discrimination. Arbitrary arithmetic progressions (step>1) need AN to learn multi-hop patterns from structural channels (triangle closure, recency gradient alignment). Train and test.
- **Difficulty escalation for TokenMath/Equiv**: Both now >45% at D1. Ready for D2 introduction (TokenMath: +sub ≤20, Equiv: one-hop + true/false). Add D2 instances to training after confirming D1 stability.
- **WikiComp needs leading WM**: 12.5% at enriched WM (393 nodes). Corpus passages need 45K-node WM for meaningful co-occurrence signal. Test with leading WM.
- **SelfTrain multi-phase complexity**: Volatile accuracy (peaked 31%, dropped to 12%). Three-phase flow may need longer training or simplified study phase.
- **Relational meta-vocabulary**: Teach WM that relational terms themselves are synonymous — "opposite", "not", "antonym" linked as synonyms of each other; "synonym", "means", "same_as" linked together. Enables the AN to recognize relationship types across different phrasings.
- **OOV word testing**: Test words NOT in WM to measure self-directed learning capability. Can the model discover word meanings through wiki/book scanning (corpus absorption)? Baseline: measure accuracy on held-out vocabulary vs taught vocabulary.
- **Environment consistency fixes (S75 review)**: Full review completed — 40/41 envs on ControlEnv, 1 critical migration needed. Items:
  1. CRITICAL: Migrate `math_gen.py` from legacy `Environment` to `ControlEnv`
  2. Standardize `rounds` → `max_rounds` in cooperative_acquisition, source_evaluation, kinship_reasoning
  3. Add `difficulty` param to 6 game envs (rps, tictactoe, numguess, coinpred, cardwar, roomnav)
  4. Add `max_rounds` to exploration.py and llama_conversation.py
  5. Update `docs/ENVIRONMENTS.md` — stale counts, missing new envs, LlamaConvo listed in both Tier 3 and Legacy
- **Full 200 eps training run with content selection**: Validate that content selection training reaches S44-level accuracy (100% on core domains at leading WM). Currently at 37% after 50 eps — focused test showed 55-77% is achievable.
- **Fix CoopAcq workflow**: Stuck on absorb action (0% accuracy). 3-phase detect→acquire→verify doesn't map cleanly to optionState→submit.
- **Increase difficulty/variety** for Calibration and TextPred (prepared but untested)
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- **WM traversal optimization** — batch decay implemented (S39, 4.8x speedup), probabilistic thinning (S41, 7-12x). Further: lazy decay on read.
- Full-loop benchmark: built (S37). Baseline: 33% gen vs 100% option. Track with `full_loop_benchmark.py`.
- **Research & evaluate new control tokens** (CONTINUOUS): Maintain candidate list. Current candidates: `selfAssess`, `textOutput`, `audioOutput`, `imageOutput`, `rankOptions`.

### Active: WM-State Scoring (S64)
Architecture change: context absorbed into WM activation state, options scored against activation rather than iterating context tokens. Phase 1 implemented and testing.
- **Phase 1 DONE**: 13 activation-relative channels, `get_compact_state_activated()`, 2.2x faster on WordRel D1, ~15pp accuracy gap vs 27-ch structured
- **Phase 2**: Control tokens modify WM activation (retrieve re-activates, review attenuates, decompose spreads). Replaces flat context buffer.
- **Phase 3**: Continuous perception — input tokens auto-absorbed, scoring cost independent of context length
- **Gap to close**: Activated channels weaker on some domains. Investigate which structured channels carry signal that activated channels miss.
- Design doc: `docs/WM_STATE_SCORING.md`

### Known Gaps
- **Equiv control-looping trap (S50)**: Equiv collapses to review=100% or decompose=99% in greedy eval. Enrichment cost (-0.1) fixes training but greedy eval still traps. Domain-general fix needed.
- **Generation gap**: TextGen generates science-heavy fragments regardless of conversation topic. Corpus-limited. TextGen corpus expansion or fine-tuning needed.
- **AN zero base competency**: 19.7% at empty WM = random (confirmed S46 CLS). Signal recognition (P4) aims to fix.
- **5 generative envs on old Environment base**: TextProd, LlamaInt, FactsGen, TextReview, MathGen. Not yet using control token architecture.
- **Generate unused in standard domains**: TextGen available to all domains (S56) but AN doesn't call it — optionState→submit is shorter path in MC tasks. Generate only fires in LlamaConvo where it's required.
- **Scoring MLP context-independence (S51)**: The scoring MLP sees 15 normalized channels per option but no domain/context information. Forces generalization but limits adaptability. Monitor for ceiling effects.
- **Two-pass WM+AN blend (S51)**: Showed strongest upward trend (+6.7%) but alpha stuck at 0.5. Revisit when AN policy is more mature.
- **MSI/CLS stale**: Last run S46. Need fresh run after v17 integration.
- **Project docs drift**: Docs go stale within 2-3 sessions. Added as continuous maintenance item.

### Validated
- **Context stripping fix** (S57): Removed set-based context filtering from `_do_submit`. Was stripping problem tokens matching distractors, zeroing WM signal. TokenMath +25pp (30→56%), Equiv +18pp (31→49%).
- **Memory D1 redesign** (S57): Swapped from random sequences to ordered domains (days/months from WM). D2 becomes absorb-required random sequences.
- **4 new training domains** (S57): AdvancedMathEnv (two-step arithmetic, word problems, algebra), LogicPuzzleEnv (conditionals, syllogisms, ordering), WikiCompletionEnv (corpus fill-in-the-blank), SelfTrainEnv (AN-directed topic selection + absorption + quiz). Domain count 11→15.
- **Sliding window sequence channel** (S52): `compute_sliding_window_signal` — position-aware sequential matching. Each option scored by chain depth up to its position in longest matching WM sequence. Channel 13 in option tensor. Broke TokenMath (20%→40%) and Equiv (20%→43%) out of random baseline. Works on full context including candidates.
- **MemoryTestEnv** (S52): Working memory + temporal reasoning. D1: sequence recall (ordinal/temporal queries). D2: general knowledge ordering (days, months, seasons, numbers, alphabet). D3: historical ordering (stub). Uses ControlEnv base.
- **Scoring MLP for WM channel weighting** (S51-S52): `Linear(14,32)→ReLU→Linear(32,1)` per option, shared weights, 481 params. Replaces equal-channel-sum in submit. Trained via CE loss with separate optimizer (lr=0.01). Now takes 14 WM channels (added sliding window). Domain-general, scale-invariant. Pluggable via `_submit_scorer` callback in ControlEnv.
- **Content selection training mechanism** (S46): Injecting content selection as additional PPO training step in `collect_episodes`. AN learns to discriminate answer options through gradient signal. FactsQA: 20% → 55-77% in focused test. Multi-domain: 37% at 50 eps.
- **ATTEMPT_REWARD = 1.0** (S45-S46): Base reward for any content selection attempt. At 20% random accuracy: expected +0.60 (positive). Previous 0.2 gave -0.20 (negative, AN avoided submit). Standard in ControlEnv.
- **MSI now uses leading WM** (S46): Benchmark sweep evaluates at leading WM scale (45K nodes). Resolves S44's 50% cap at moderate WM discrepancy.
- **WM scale fix — full training validated** (S44): CLS +52.3pp (was +16.3pp). Four bugs fixed (S43): placeholder poisoning, recency-biased pivots, activation-polluted candidates, control token zeroing. Channel 13 (seq_cooc) added.
- **Full training with progressive scaffold** (S44): 33 domains, 200 eps, 4-phase controls, 4-tier domains. Training time ~10min. MSI+CLS auto-run.
- **Progressive control scaffold** (S43): 4-phase control introduction. 4-tier domain expansion. 2x faster training.
- **Decoupled WM** (S41): Minimal training WM (~242 nodes) for speed. Full leading WM for benchmarks.
- **Probabilistic neighbor thinning** (S41): 7-12x speedup on large WM operations.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

### Next Steps
- **Absorb training & refinement (S52-S53)**: Absorb ungated (S53 — was blocked in all env subclasses). Cost controls: consecutive penalty (-0.5), escalating cost (-0.05 × call#), cap at 6/episode (no-op after). Absorb now fires ~637/ep (down from ~1500 before cost controls). Memory domain still stuck at 20% — absorb creates co-occurrence edges but not ordinal structure needed for "what comes before X?" questions. Needs investigation into what WM structure absorb actually creates vs what Memory needs.
  - **Phase 2**: Verify Memory domain improves (needs episode-internal WM edges from absorb) — NOT YET WORKING
  - **Phase 3**: Introduce sleepstate as control token → AN decides when to consolidate transitive edges → observe if multihop/pivot accuracy improves from pre-computed paths
- **SelfTrain autonomous learning loop (S57 design)**: Long-term goal for SelfTrainEnv to become fully autonomous self-improvement. Phased build:
  - **Phase A**: Corpus write access — `corpus_append(sequences, source_tag)` with confidence gate (≥0.7) and dedup. Extend absorb to optionally write to corpus.
  - **Phase B**: Data collection tools — Wikipedia/Gutenberg fetchers as AN-callable tools. New `collect` control token. AN triggers collection on a topic, content appears in context.
  - **Phase C**: SelfTrain uses collect + corpus append in training loop. AN learns what to collect via quiz reward.
  - **Phase D**: TextGen incremental fine-tuning — fine-tune on new corpus sequences with replay buffer (30% old data). PPL regression check + rollback. New `train_textgen` control token.
  - **Phase E**: Gap-driven topic selection — emergent from GapDetect + novelty head + SelfTrain reward.
  - **Phase F**: Full autonomous loop with self-assessment. AN identifies gaps → collects → absorbs → trains TextGen → verifies improvement.
- **SelfQuiz — automated training domain generation (S58 design)**: Model creates its own fill-in-the-blank MC training domains from absorbed corpus data. Longer-term: automates the entire training domain pipeline — collect data from any source (wikipedia, articles, math problems), adapt it to a training environment, save challenging/unsolved problems for repeated practice. Phased build:
  - **Phase 1**: Corpus-based quiz generation — blank entries in absorbed sequences, generate distractors from WM neighbors, present as MC. Similar to WikiCompletionEnv but AN-directed (picks what to quiz on).
  - **Phase 2**: Difficulty calibration — track which quizzes the AN gets wrong, save those for targeted re-training. AN learns to generate challenging quizzes for itself.
  - **Phase 3**: Cross-source adaptation — model adapts any incoming data (wiki articles, math sequences, conversation logs) into quiz format automatically. New data → new training domains without human engineering.
  - **Phase 4**: Persistent problem bank — unsolved problems saved to disk, revisited periodically. AN can request "hard mode" training from its own problem bank.
- **DreamState — WM token decomposition and composition (S58 design)**: Sub-function of sleepstate. Two directions of WM self-organization that run during consolidation:
  - **Decomposition**: Tokens with many connections get sparsely broken into component tokens. E.g., "earthquake" → "earth" + "quake" as separate nodes, carrying weak copies of relevant edges. If the components prove more useful (better signal for the AN), the compound form's edges naturally decay.
  - **Composition**: Frequently co-occurring adjacent tokens get combined into compound tokens. E.g., "and" + "the" → "and_the" as a new node inheriting weak edges from both. High-frequency bigrams, trigrams, named entities ("new york"), and technical terms ("machine learning") are candidates.
  - **Lifecycle**: Both versions coexist. The more useful version (measured by edge access frequency / activation spreading hits) survives; the less useful version's edges decay naturally through normal WM decay. May need a handler for token breakdown/composition during WM feeding (observe_sequence needs to recognize compound tokens).
  - **Interaction with forgetting**: DreamState composition creates denser representations; forgetting removes unused sparse representations. Together they should produce an increasingly efficient WM topology over time.
- Medium-difficulty compounding test: re-test at scale on logical extrapolation (60-80% baseline)
- TextReview confidence signal: wired in (S37), needs training run to validate
- Error correction via AN control token: AN learns `absorb` action to reinforce correct answers into WM

---

## Priority 3 — Conversational Ability & Text Generation

### Next Steps
- **TextGen corpus expansion**: Current corpus is science-heavy. Add dialogue-rich texts (plays, conversation-heavy novels) to improve conversational output quality. Target 5M+ tokens.
- **TextGen architecture scaling** (future): Current 2L/4h/128d → evaluate 4L/8h/256d. Benchmark PPL on held-out fiction.
- **AN-directed TextGen improvement**: AN learns to manipulate context before calling generate to get better outputs. Key test: does context engineering improve TextGen response quality over time?
- **MLP scoring improvement for generated responses**: MLP currently discriminates (spread -0.8 to +1.3) but trained on math domains. Needs more diverse training signal.
- **LlamaConvo D3 implementation**: Reward = WM growth + mini-benchmark delta after conversation. Tests cross-domain transfer from conversation.
- **LlamaConvo D4 implementation**: Empty seed — model must initiate topic from nothing using retrieve.
- Review/edit environment: train AN to evaluate TextGen output and re-prompt

### Validated
- **LlamaConversation full pipeline (S56)**: generate→optionState→submit with TextGen. Full-response generation, multi-option MLP scoring, natural Llama replies. D1 (mechanics) and D2 (WM growth) implemented and training.
- **TextGen integration across all domains (S56)**: TextGen passed to all envs via set_tools. Generate control available everywhere.
- **Composite accuracy metric (S56)**: D1 = non-empty submit. D2 = submit AND (generated OR absorbed). Comparable across all domains.
- **Human chat interface** (S39): `scripts/chat_sandbox.py`. Interactive REPL, transcript logging.
- **MLP merge transfer (S55)**: Weight-averaged scoring MLPs from specialized models give +5-17pp on fresh training.

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Measured through benchmarks.

### Next Steps
- **Novelty head signal redesign**: Novelty targets now computed from WM channels 5,6,7,11,12 (neighbor_overlap, edge_recency, multihop_recency, familiarity, seq_cooccurrence) BEFORE control token zeroing. `novelty = 1 - mean(channels)`. MSE loss integrated into PPO update (coeff 0.3). MSE low (0.0005-0.027) but predictions still clustered — head learns mean but not per-option discrimination. Needs more training with functional AN at higher difficulties.
- **Gradually unbind step limits**: Currently 3-4 steps/round forces tight workflow. Expand toward unbounded episodes so the AN learns to allocate its own step budget. Track whether query usage emerges when step budget allows query→optionState→submit.
- **Train query→optionState→submit sequence**: With workflow stable, the AN should discover that queries before optionState improve accuracy. Monitor query usage emergence. AN currently skips queries — goes straight to optionState→submit.
- **Train AN on SignalRecognitionEnv**: Include in training domains. Measure empty-WM accuracy after training — target >30% (currently 19%, random=20%). Track cross-domain transfer.
- **Per-option confidence architecture (S47)**: Confidence head now evaluates from option token outputs (positions 1..N) instead of context token (position 0). Gives per-option confidence scores with contrastive signal via self-attention. optionState runs one multi-option forward pass → ranks by per-option confidence → submit picks top-N. Training: per-option BCE targets (1.0 for correct, 0.0 for others). Emerging gap: compute +0.213, T/F +0.058. Needs longer training to match policy head accuracy.
- **True/false equivalence recognition (S47)**: EquivalenceProofEnv now generates T/F questions (direct verification + cross-operation). Tests whether AN can recognize equivalent mathematical relationships via WM context. Accuracy currently at random — confidence gap emerging but insufficient for discrimination. Key test for continual learning via WM growth.
- **Skip-testing diagnostic**: Script at `scripts/test_skip_diagnostic.py` (5 conditions). Ready to run — isolates each control token's impact on accuracy.
- **Three state types formalization**: Working context (temporary), Persistent WM (permanent), Task/execution state (per-task). Document in ARCHITECTURE_SPEC.md.
- **Rephrase/format via TextGen**: Control token that passes context to TextGen with format indicator, gets cleaned context back. Needs design work — creates control→TextGen pipeline (currently only `generate` calls TextGen). Open Q: does context get read to WM on submit?
- **Memory testing (episodic recall)**: Test whether recency signals enable reconstruction of conversations/data not in context. Needs new benchmark environment design.
- **Bootstrap test**: Can a signal-trained AN build a useful WM from scratch by choosing what to absorb?
- **AN-directed retrieval (Phase 2)**: Query tokens implemented (S45). Three query types (direct/compare/sequence) enrich context buffer. AN currently skips them — needs training at larger scale to discover accuracy benefit.
- **Equivalence chaining** (builds on compare): Chain comparisons to verify multi-step equivalences (3+3=6, 3+6=9, therefore 3+3+3=9). d2 compound math at ~10% confirms this needs explicit support.
- **Fix Equiv control-looping trap**: Equiv collapses to review=100% (or decompose=99%) in eval. Enrichment cost (-0.1) fixes training stability but greedy eval still picks the highest-logit non-workflow control. Options: (1) more training epochs, (2) higher enrichment cost for Equiv specifically (violates generalization), (3) increase no-submit penalty beyond -1.0, (4) cooldown enforcement on consecutive same-control calls.
- **Focused training → full training integration**: S50 progressive control scaffold works. Integrate mixed-difficulty approach into `train_leading_model.py`. Phase 1 (D1, os+sub) → Phase 2 (D1+D2, +ret) → Phase 3 (D1-D3, +enrichment) → Phase 4 (all). Currently only in `train_focused.py`.
- **Train context enrichment suite on D1/D2**: Decompose+review tested (S49) — review +6-7pp D2 after triple-bug fix. Rephrase and query_compare not yet trained. Need to move tokens earlier in progressive scaffold — currently gated behind Phase 3 (75%). Target workflow: decompose → review → query_compare → optionState → submit.
- **Decompose + query_compare + rephrase synergy**: These three control tokens should unlock major functionality when trained together. Decompose enriches context with pivot-found tokens. query_compare tests combinatorial pairs of context tokens for WM-backed equivalence and adds confirmed pairs as annotations. Rephrase re-combines context tokens for further pivot search. The AN should learn to chain these before optionState → submit. Requires D2 training with all three enabled.
- **WM write-back of discovered equivalences** (future): When query_compare confirms equivalence between tokens, the AN could use `absorb` to write that relationship back to WM, strengthening future lookups. Deferred — tied to absorb control token training.
- **Measure**: AN base competency at empty WM should rise above random (currently 19.7% on all domains, confirmed S46).
- TextPred improvement: now in training, richer WM text should help
- **CL Robustness tracking**: measure insight at fixed AN budget across growing WM sizes

### AN-Directed Retrieval — Phased Plan

Transition from pre-computed WM channels to AN-directed queries. Goal: the AN learns to extract what it needs from the WM directly, making the system scale-invariant (local queries don't depend on global WM size).

**Phase 1 (complete):** 13 pre-computed channels + 14th control ID channel. AN uses `retrieve` to enrich context.

**Phase 2 (current):** Query control tokens implemented (S45). `query_direct`, `query_compare`, `query_sequence` compute on-demand WM channels and enrich context buffer. Available in Phase 0 of progressive scaffold. AN currently skips them — goes straight to optionState→submit. Need training budget + step budget expansion for AN to discover query benefit.

**Phase 3 (future):** As AN masters query tokens, measure channel usage. Channels the AN ignores in favor of direct queries can be dropped. AN drives its own retrieval strategy.

**Phase 4 (target):** Primary signal comes from AN-directed queries. Only minimal pre-computed signals remain (embeddings, basic coverage). The AN is its own retrieval engine. WM is a passive data store.

**Key insight:** Pre-computed channels are globally-scoped (must work at every WM size). AN-directed queries are locally-scoped (ask about specific tokens/neighborhoods). Local queries are inherently scale-invariant — "top 5 neighbors of X" is the same answer at 1K or 1M nodes.

### Validated
- **Content selection as trainable PPO step** (S46): `collect_episodes` captures submit's internal forward pass as additional training steps. AN gets gradient signal on which content to select. FactsQA: 20% → 77% peak in focused test.
- **ControlEnv migration complete for 27 domains** (S45-S46): All 19 MC envs, 4 audio envs, CoopAcq, ExplorationEnv, plus games/binary envs. Only 5 generative envs + GapDetect/TopicCont remain on old base.
- **Control token ID channel** (S45): 14th WM channel with fixed per-token value. Solved control token indistinguishability (L2=0.0 → unique signals). AN stably discovers optionState→submit workflow.
- **Submit-based content selection** (S45): optionState loads content to context, submit selects via AN logits. Content never competes with controls in action space.
- **ATTEMPT_REWARD = 1.0** (S45-S46): Increased from 0.2 to 1.0. At 0.2, expected value was negative at random accuracy — AN avoided submit. At 1.0: expected +0.60, AN reliably discovers workflow.
- **Query rewards zeroed** (S45): Queries are reward-neutral. +0.15 first-query bonus caused query spamming. Value must come from accuracy improvement only.
- **Context enrichment suite implemented** (S48): Four control tokens for context manipulation — all implemented, prototyped, smoke-tested. None trained yet.
  - `decompose`: combinatorial pivot search, surfaces answers ~60%, adds noise
  - `rephrase`: pair sampling + pivot search, adds ≤5 tokens
  - `query_compare`: tests context token pairs for WM equivalence (shared seqs, edge weight, neighbor overlap), adds confirmed pairs as annotations
  - `review`: removes noise tokens from context. Scores by neighbor connection strength relative to context average. Position-weighted protection (early tokens harder to remove). Max 3 removals per call. Tested: zero answers lost, zero original tokens lost across 8 D2 problems.
- **Confidence-modulated context weighting** (S48): Position-based weights `exp(-i * steepness / n)` where `steepness = 3.0 * (1 - confidence)`. Threaded through all WM channel computations. Wired into `_do_submit`. No degradation on D2 test. Cosine LR decay integrated into `train_leading_model.py`.
- **Progressive control scaffold with difficulty ramp** (S50): Phase 1 (os+sub, D1) reaches 96-100% in 5 eps. Core workflow (optionState=50% submit=50%) preserved through all 4 phases for 12/15 domain-difficulty combos. Mixed difficulty reveals real D2/D3 headroom for enrichment tokens.
- **Enrichment cost** (S50): -0.1 per non-workflow control call. Prevents review/decompose looping trap. Training stability improved (no collapse cycles). Equiv still traps in greedy eval — needs more work.
- **Head independence principle** (S49): Added to CLAUDE.md design principles. Each head trains against distinct targets.
- **Novelty head integrated into training** (S49-S50): MSE loss against WM-derived targets. Coeff 0.3. Targets cached before control token zeroing. Low MSE but predictions clustered.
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
- **Logic puzzles domain**: Simple deductive reasoning stories. "Alice has a red hat, Bob has a blue hat. Who has the red hat?" Graduated difficulty: D1 = 2 entities/1 fact, D2 = 3-4 entities/2 facts, D3 = 4+ entities with negation/elimination. Source puzzles from online examples or generate programmatically. Tests WM-backed reasoning without math.
- Coding domain: expression evaluation, code completion
- Game library expansion (see P11)

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- **WM modular architecture** (paused — S44 testing showed merge overhead > query time): Embedding k-means gives balanced modules, but merge cost dominates. Masked-query approach (query full WM with node mask, no copying) is the promising direction when revisited.
- **Live WM observation (deferred — S52)**: Per-step `observe_sequence(context_tokens)` gives WM live edges from episode token stream. Essential for Memory domain (sliding window needs episode-internal sequences). Caused 6.3x slowdown due to edge growth (6.7K→24.5K per epoch). Optimized to 2.2x slowdown via incremental embedding sums + list edges + cached max_pos. Deferred in favor of training `absorb` control token — model should learn WHEN to observe, not do it every step. Absorb achieves the same result but is learned behavior.
  - **Incremental embedding sums** (DONE): `_nb_embedding_sum` and `_nb_total_weight` per node. `_update_embeddings` O(seq_len) instead of O(total_neighbors). 93x speedup on leading WM (56ms→0.6ms per observe call).
  - **Sleepstate — transitive edge creation** (DONE, untrained): `sleepstate_consolidate()` creates weak A-C edges from A-B + B-C paths. Ready as periodic pass or control token.
  - **List-based edge storage** (DONE): Edges stored as `[w, dist, count, recency]` lists instead of dicts. Faster field access. Backward compat on load.
  - **Cached max_pos** (DONE): `_max_seq_pos` avoids iterating `_token_pos_sequences` keys. Capped at 30.
  - Sliding window uses `_token_pos_sequences` (parallel positional index), not edges. Flagged: all channels should use WM edge data exclusively long-term.
- **Node-permissive / edge-strict forgetting strategy**: Observed that nodes (vocabulary) are cheap but edges drive computation cost. Current sleepstate trims ~11K edges/block to hold steady at ~34K despite active absorb. Explore letting node count grow freely while making edge forgetting more aggressive at scale. This means the WM builds a large vocabulary (recognizes many tokens) but only retains strong relational edges. Could enable much larger effective vocabulary without scaling compute. Needs: (1) decouple node tombstoning from edge removal, (2) scale edge forgetting pressure with edge count not node count, (3) measure impact of orphan nodes (no edges) on channel computation.
- **Unbounded WM scaling blockers** (S44 analysis): Two hard blockers for 500K+ nodes: (1) edge memory — 100M edges × 400B = 40GB, needs compact storage or edge cap per node; (2) decay iteration — `_apply_decay` iterates ALL edges every 100 seqs, needs lazy decay (decay on read using timestamp delta). Medium concerns: sequence index memory (bloom filters), hub node degree (pre-sorted neighbor caches), checkpoint size (incremental saves).
- **WM bloom filter compression** (deferred — memory optimization): Replace `_token_pos_sequences` set[int] with bloom filters for ~10-20x memory reduction. Not a speed improvement (candidate-based intersection is slower than set intersection). Revisit when WM exceeds 100K+ nodes and memory becomes a constraint.
- **Channel Signal Automation (S58 design)**: Automated pipeline for discovering, testing, and integrating new WM channel signals. Objective: break down WM data into smallest groupable/combinable/averageable components, create candidate channel signals from them, test each over a training period, and permanently integrate any that improve model capability. Phased build:
  - **Phase 1 — Signal candidate generator**: Enumerate atomic WM data components (edge weight, edge count, edge recency, neighbor count, positional index hits, sequence co-occurrence, activation spread distance, etc.). Generate candidate channels from combinations: ratios (weight/count), aggregations (mean/max/min of neighbor values), normalized differences (option vs context average), binary flags (above/below threshold). Each candidate = a function `(wm, token, context) → float`.
  - **Phase 2 — Automated A/B testing**: Run training with baseline channels + 1 candidate channel. Compare accuracy delta over N epochs on a fixed domain set. Statistical significance test (paired t-test or bootstrap). If Δacc > threshold with p < 0.05, mark as promising.
  - **Phase 3 — Integration pipeline**: Promising channels get added to the WM channel tensor permanently. MLP scoring head expands to accommodate. Old checkpoints get migration path (new channel initialized to zero). Track which channels are active, their discovery date, and their measured impact.
  - **Phase 4 — Continuous discovery**: Background process that always has 1-2 candidate channels in testing. The system perpetually searches for better signals. Failed candidates logged for future reference (avoid re-testing).
- **WM Forgetting — gradual weak relationship removal (S58 design)**: With automated corpus building and training, begin testing controlled forgetting of weak WM relationships. Goal: more efficient WM that retains useful knowledge while shedding noise. Prerequisites: automated corpus building (SelfTrain Phase B+C) and DreamState composition (P2) must be operational first — forgetting without replenishment or consolidation is just information loss.
  - **Phase 1 — Metrics**: Define "weak" precisely — edges below weight threshold AND below access frequency threshold AND older than recency threshold. All three must be true (conservative). Track WM density (edges/node) and "useful edge ratio" (edges accessed during training / total edges).
  - **Phase 2 — Shadow forgetting**: Run forgetting in shadow mode — mark edges that WOULD be removed but don't actually remove them. Measure hypothetical impact on channel signals for recent training episodes. If accuracy would drop, the threshold is too aggressive.
  - **Phase 3 — Gated forgetting**: Actually remove edges, but only during sleepstate consolidation (not during active training). Rate-limited: max N edges removed per consolidation pass. Monitor MSI/CLS for regression. Auto-rollback if performance drops >2pp.
  - **Phase 4 — Equilibrium**: Forgetting rate balanced against absorption rate. WM size stabilizes at an equilibrium point where incoming knowledge replaces decayed knowledge. Track equilibrium size and whether it correlates with model capability.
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

### Model-to-Model Integration & Knowledge Exchange

Train separate model instances on different environments, then cross-integrate learned behaviors. Goal: maximize beneficial knowledge absorption while preserving model identity.

**Layer 1 — WM Merge (planned):** Union of token graphs. Edge weight strategies: max, average, recency-weighted. Validate no regression on either model's trained domains. Partially exists via `build_leading_wm.py`.

**Layer 2 — MLP Merge (planned):** Weight averaging/interpolation of scoring MLP (481 params). Test protocol: train Model A on FactsQA+Category, Model B on TokenMath+Equiv, merge MLPs, evaluate both domain sets. Fisher-weighted merging as advanced option (weight params by importance to each model's performance).

**Layer 3 — Head Integration (undetermined):** Heads encode the model's behavioral identity — merging may erase individuality. Open research question, not a planned development item. If explored, candidate approaches: (a) merge foundation (WM+MLP) then retrain heads on mixed domains, (b) confidence-gated distillation (each model's confidence head arbitrates who teaches which states), (c) representation alignment (Procrustes) before weight merge. May ultimately be left unmerged to preserve model identity.

**Layer 4 — Conversational Knowledge Extraction (planned):** Summertalk models exchange knowledge through natural interaction. AN learns control token combos that extract meta-knowledge from another model's responses: topic steering patterns, word choice emphasis, grammatical preferences. Extracted signals → weighted WM absorption. Positive weighting for accurate/useful patterns, negative weighting for inaccurate or harmful patterns. These extraction skills are learned behavior, not engineered.

**Layer 5 — Generalized AI Interaction (planned):** Same conversational extraction patterns applied to non-Summertalk models (Llama, open-source models via ollama). Between Summertalk instances: full WM+MLP exchange is natural (identical architecture). With external models: conversational extraction is the only path. Skills learned in Layer 4 generalize to all AI interaction — no different from asking a question to learn information, only the phrasing and framing may carry additional signal about how the target model weights certain knowledge.

**Design principles:**
- Full state exchange (WM+MLP) only between same-architecture Summertalk instances
- Conversational extraction works with any model
- AN confidence head gates absorption quality (high confidence = strong edges, low = weak)
- Harmful or inaccurate patterns receive negative weighting in WM
- Model identity preserved — heads and behavioral patterns remain individual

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
- CooperativeAcquisitionEnv migrated to ControlEnv (S45). Stuck on absorb action — 3-phase workflow needs investigation.
- SourceEvaluationEnv, confidence-weighted absorption (S38-40).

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
| Content selection convergence at scale | High | Mechanism validated (S46). 50 eps → 37%. Need 200 eps run. |
| Sequence index growth (unbounded) | High | Bloom filter compression planned (P6) |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| Retrieved candidate comparison | Medium | Binary comparison architecture planned (P4) |
| Contradictory information | Medium | Recency partially addresses |
| Token granularity (multi-word, homonyms) | Medium | Unaddressed |
| AN base competency (zero at empty WM) | Medium | 19.7% = random. P4 signal recognition planned |
| Domain dilution (more domains = less impact) | Medium | Phased curriculum helps. Content selection may need more eps. |
| Multi-domain training budget | Medium | 50 eps insufficient for content selection (37%). 200 eps needed (~37 min). |

---

## Continuous Items
- **Project cleanup & doc sync** (every 5 sessions or after major changes): Update README, ROADMAP, ENVIRONMENTS, ARCHITECTURE_SPEC, TRAINING_ROADMAP. Archive stale test scripts. Review code organization. Last done: S56.
- Grow TextGen corpus toward 5M+ tokens (dialogue + fiction focus)
- Game library expansion
- Periodic sandbox observation
- MSI + CLS after every significant change
- Game score tracking across sessions
- CL Robustness tracking: fixed AN budget + growing WM
- Benchmark/reward audit after adding new environments
- **AN confidence-scaled rewards (all envs)**: Use AN confidence head as reward multiplier across all training environments.
- **Novelty head (S49-S50)**: Per-option prediction head. Architecture done, training signal integrated. Needs more training at higher difficulties.
- **Long-term eval tracking**: Persistent logging, comparison dashboards, trend visualization across sessions.
- **Training roadmap maintenance**: Update `docs/TRAINING_ROADMAP.md` as difficulty levels are implemented and tested.
