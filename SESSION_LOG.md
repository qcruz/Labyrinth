# Session Log

Reverse chronological — newest first.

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

- **Control token development path established**:
  1. Phase 1 (current): Content tokens + control tokens in same option set, AN focuses on content
  2. Phase 2: Train on conversation env → AN learns `<submit>` (when to stop writing)
  3. Phase 3: `<absorb>`, `<feed_input>` get trained (AN controls information flow)
  4. Phase 4: `<feed_self>` (coherence checking)
  5. Long-term: Universal action space across all environments

**TextGen Quality Exploration**

- **Corpus growth**: 65K → 82K → **162K tokens** (3105 seqs). 500 Llama responses collected successfully.

- **Full architecture sweep completed** (at 81K corpus, live Llama grading):

  | Model | Params | PPL | Grade | Time |
  |-------|--------|-----|-------|------|
  | LSTM-base | 2.7M | 28 | 2.5/5 | 199s |
  | LSTM-long | 2.7M | 44 | 2.3/5 | 371s |
  | LSTM-large | 9.4M | 48 | 2.0/5 | 1682s |
  | **TF-base** | **1.8M** | **16** | **2.7/5** | **637s** |
  | TF-long | 1.8M | 25 | 2.2/5 | 1523s |
  | **TF-large** | **5.6M** | **17** | **3.3/5** | **5017s** |

  - **Transformer-large best quality**: 3.3/5, coherent output ("earthquakes are caused by a medium in the size of tectonic plates")
  - **TF-base best quality-per-compute**: PPL 16, grade 2.7, trains in 10 min
  - Longer sequence length hurts with small corpus (both LSTM and TF)
  - **Corpus size still dominant lever** over architecture

- **Next session**: Retrain TextGen on 162K corpus, measure quality improvement. Begin Phase 2 `<submit>` reward shaping. Live Llama validation of offline training gains.

**Roadmap updates**: Added testing/benchmark review as continuous item. Added control token development path to P7. Updated P3 corpus stats. Architecture sweep results recorded.

---

### 2026-10-15 (Session 32) — P4/P5/P6: Interleaved Training, Variable-Width, Benchmark Sweep

**P4 — Interleaved training fix (catastrophic forgetting)**
- **Critical bug found**: Sequential domain training caused catastrophic forgetting — each new domain overwrote previous learning. Historical MSI 5.30 came from benchmark sweep (fresh AN per domain) and never reflected actual multi-domain capability.
- **Root cause**: Single-domain FactsQA = 100%. Sequential 13-domain = 12% FactsQA. More episodes made it worse.
- **Fix**: Interleaved training — collect from ALL domains each round, update on combined batch. Same time, no forgetting.

  | Benchmark | Sequential (broken) | Interleaved (fixed) |
  |---|---|---|
  | FactsQA | 44% | **100%** |
  | TokenMath | 34% | **98.3%** |
  | Category | 40% | **100%** |
  | Sequence | 28% | **100%** |
  | Calibration | — | **49.3%** |
  | GapDetect | — | **70.9%** |
  | TextPred | — | **26.5%** |
  | TopicCont | — | **22.2%** (not in training) |

**P5 — Variable-width options integrated**
- `train_leading_model.py` now uses `get_compact_state_structured()` with group-by-width batching. Any environment can offer any number of options (2, 5, 10+) and training handles it automatically.
- `observe_sandbox.py` also switched to structured format.
- Infrastructure ready — environments still need updating to offer variable option counts.

**P6 — Benchmark sweep updated to checkpoint mode**
- `experiments/benchmark_sweep.py` now evaluates the leading model checkpoint by default (honest multi-domain MSI). `--per-domain` flag available for historical ceiling comparison.
- **New MSI: 2.29** (K=1.636, E=1.063, A=1.318). Creativity 100%, absorption no dilution.
- Sweep runs in 32s on checkpoint mode vs minutes for per-domain training.
- Regression baselines recalibrated for multi-domain: Math ≥85%, Facts/Category/Sequence ≥90%.
- TopicCont 22.2% — not in training domains, needs to be added.

**Sandbox observation**: Greedy = 99.5% reading/absorption. Stochastic = 96.5% games. Total Δ=197% — divergent. AN has strong absorption preference but no confident cross-page strategy yet.

- **Continual Learning Score (CLS) established** with detailed 5-level breakdown:

  | Domain | Empty | Partial | Full | Enriched | Leading | Delta | Status |
  |---|---|---|---|---|---|---|---|
  | FactsQA | 22% | 100% | 100% | 100% | 100% | +78% | STRONG CL |
  | TokenMath | 18% | 12% | 100% | 96% | 96% | +78% | STRONG CL |
  | Category | 28% | 100% | 100% | 100% | 100% | +72% | STRONG CL |
  | Sequence | 20% | 100% | 100% | 100% | 100% | +80% | STRONG CL |
  | Calibration | 10% | 54% | 44% | 36% | 50% | +40% | MODERATE CL |
  | GapDetect | 24% | 0% | 0% | 74% | 84% | +60% | STRONG CL |
  | TextPred | 16% | 14% | 24% | 12% | 8% | -8% | NEGATIVE |

  CLS = +57.1 pp. 6/7 domains benefit from WM growth. AN has zero base competency (19.7% at empty = random). TextPred regresses with larger WM (noise issue).

- **Leading WM built** (`checkpoints/leading_wm.pt`): 4998 nodes, 134K edges. Persistent WM incorporating all data: starter library + facts + domain vocab + TextGen corpus (2458 seqs) + Llama cache. `scripts/build_leading_wm.py` rebuilds from all sources.
- Next: Continue P7→P11 cycle. TopicCont needs adding to training domains. Grow corpus (continuous).

---

### 2026-10-15 (Session 31) — P3 TextProduction + LlamaInteraction + Architecture Reorientation

- **TextProductionEnv built** (`src/environments/text_production.py`): Training environment where AN learns to use TextGen as internal tool. Multi-phase episodes: topic presented → AN selects prompt tokens (3 rounds) → TextGen generates continuation → scored by WM coverage, diversity, and bigram coherence.
- **LlamaInteractionEnv built** (`src/environments/llama_interaction.py`): AN learns the absorb-then-generate loop. Pre-cached Llama responses (20 topics in `data/llama_response_cache.json`). Two phases: intake (absorb/skip/explore) → produce (prompt selection + TextGen generation). Absorption bonus rewards the absorb→generate pattern.
- **Leading model trained**: 15 domains (13 original + TextProd + LlamaInt), 100 eps/domain, 3.0 min. WM grew 284→1098 nodes during LlamaInt training (absorption during training enriches WM).

- **Sandbox behavioral shift — 7 seeds tested**:

  | Seed | Pages | Absorptions | Games | Written | Primary Activity |
  |------|-------|-------------|-------|---------|------------------|
  | 1 | 2/5 | 197 | 0 | 0 | 98.5% converse (absorb) |
  | **7** | **4/5** | **167** | **0** | **21** | **61% converse, 23% reading, 13.5% writing** |
  | 13 | 2/5 | 199 | 0 | 0 | 99.5% converse (absorb) |
  | 42 | 3/5 | 194 | 0 | 0 | 82% reading, 16% converse |
  | 99 | 3/5 | 34 | 164 | 0 | 82% game, 17.5% reading |
  | 123 | 2/5 | 0 | 199 | 0 | 99.5% game |
  | 200 | 2/5 | 0 | 199 | 0 | 99.5% game |

  - **Writing emerged spontaneously** (seed 7): 21 tokens written, 4/5 pages visited
  - **Three behavioral modes**: absorb-focused (seeds 1,13,42), game-focused (seeds 123,200), mixed-explorer (seed 7)
  - **Converse page now accessible**: seeds 1,7,13 actively absorb from conversation page (0% before)
  - **vs baseline (no TextProd/LlamaInt)**: 98.5% game, 0 absorptions → majority now absorb-focused

- **Architecture reorientation**: Updated ROADMAP.md with full 3-component architecture (WM + AN + TextGen). Documented the "Full Loop Target" — AN as prompt engineer: receive → retrieve → prompt → review → edit → accept → absorb. Added P1 as "Full Integration & Benchmark Retooling". Added human chat interface and sandbox transcript logging to roadmap. Added multimodal expansion (image, audio) to P5. Variable-width integration elevated.

- **Key insight**: LlamaInteraction training taught the AN that absorbing content has value → this transfers to sandbox behavior. The AN naturally gravitates to absorption when given the option. Writing emerged in mixed-explorer mode without any sandbox-specific training — purely emergent.

- **FactsGenEnv built** (`src/environments/facts_gen.py`): Factual Q&A via text generation. 3 precision levels (anywhere / penalize length / first-3-tokens). Accuracy 10%→55% after merging WM vocab into TextGen. Category questions hit, capital/temporal miss due to corpus gap.
- **TextReviewEnv built** (`src/environments/text_review.py`): AN learns to evaluate and refine TextGen output. Prompt → generate → review (accept/regenerate/refine) cycle. Max 2 review rounds per topic. Quality-proportional reward for accepts. Teaches confidence-based generation evaluation.
- **Leading model now 17 domains**, 3.5 min training. WM vocab merged into TextGen (4563 vocab).
- **Domain dilution observed**: Adding FactsGen + TextReview shifted sandbox behavior back toward games (176 games, 17 absorptions at seed 7 vs 167 absorptions with 15 domains). More domains at 100 eps = less per-domain impact. May need higher eps or domain weighting.
- **Roadmap process note added**: All gaps, failures, and improvement areas must be logged as roadmap items. Nothing gets lost — address when the item comes up in the cycle.
- Next: Continue roadmap progression. P4 (Insight), P5 (Multimodal), or wherever the cycle leads.

---

### 2026-10-14 (Session 30) — P3 TextGen Tool + Grammar Head

- **TextGen Tool built** (`src/tools/text_gen.py`): LSTM language model as internal text generation tool. Autoregressive generation from prompts. Train/generate/save/load interface. Persistent corpus system (`src/tools/text_corpus.py`) for incremental data accumulation.
- **Persistent text corpus** (`data/text_corpus/corpus.json`): 2458 sequences, 61K tokens from 80 Llama-generated paragraphs + 48 Wikipedia articles. Grows across sessions via `add_llama_batch()` and `add_wiki_batch()`.
- **LSTM TextGen results**: Best coherence 3.2/5 (Llama-graded) with memorization. 61K tokens insufficient for generalization — model either memorizes (PPL ~1, coherence ~3) or produces gibberish with regularization (PPL ~60, coherence ~2). Need 500K+ tokens for real grammar learning.
- **Transformer Grammar Head** (`experiments/grammar_head_test.py`): Small causal Transformer (d=128, 4 heads, 3-4 layers, ~1.3M params) for text generation. Coherence 2.9/5 — more consistent output than LSTM (all 3/5, no garbage), better at learning grammar patterns. Some near-coherent outputs: "the human brain can be divided into several distinct regions each with a unique characteristics and functions."
- **Shakespeare emulation v2**: Contextual distractors from WM neighbors. TextGen accuracy 83.7% (vs 21.6% baseline). Llama style 3.1/5 (vs 2.1/5 baseline). Shakespeare wins 6/8 prompts. Vocabulary shift confirmed, coherence still limited.
- **Design principle added**: "Internal tools only" — all agent capabilities must be internal models. External models only for evaluation/grading.
- **Architecture discussion**: Text generation reframed as an internal tool the AN calls, not a replacement for the discriminator architecture. AN remains the decision-maker, TextGen is a callable capability. AN can potentially improve TextGen by directing WM enrichment.
- **Project management**: Identified benchmark transparency gap — 99%+ scores on multiple-choice benchmarks don't represent generation capability. All benchmarks are 5-way selection tasks. Identified background task cleanup needed.
- Next: Continue growing TextGen corpus (roadmap continuous item). Potentially integrate Llama weights as TextGen backend if corpus scaling insufficient. Continue roadmap cycle.

---

### 2026-10-14 (Session 29) — P11 Integration & Update

- **Integration & Update Session**: Consolidated all validated improvements into leading model. 12-channel WM state (option_coverage, absolute_affinity, option_familiarity integrated as channels 10-12). BCE confidence training (weight 0.5) added to PPO loop. AN defaults updated to 12 channels.
- **Leading model trained**: 12ch, BCE, 200 eps/domain, 13 domains (FactsQA, TokenMath, Category, Sequence, Novelty, RoomNav, RPS, TicTacToe, NumGuess, CoinPred, CardWar, Logic, AdvMath), lite WM (284 nodes, 1892 edges), 2.8 min.
- **MSI: 5.30** (K=1.920, E=1.105, A=2.500). Math 98.7%, Facts/Category/Sequence 100%, Calibration/GapDetection 100%, Creativity 100%. Zero dilution.
- **Sandbox observation**: 5/5 pages, 52 unique actions, 5 nav actions, 1 absorption, 191 game attempts (25.1% accuracy), 0 tokens written. 95.5% game, 1.5% reading, 1.5% converse, 1.0% home, 0.5% writing. Agent explores briefly (steps 1-9), then locks into game page. Game accuracy near-random despite high MSI — sandbox token formatting differs from training environments.
- **Leading model infrastructure**: `scripts/train_leading_model.py` + `scripts/observe_sandbox.py` + updated `src/training/checkpoint.py`. Train-once-observe-many workflow. Architecture spec documented in `docs/ARCHITECTURE_SPEC.md`.
- **WM scaling bottleneck**: 180 nodes = ~5s/domain, 380+ nodes = ~30s+. Graph traversal cost now blocking.
- Next session: P1 — IDF refinement, WM query optimization becoming critical.

---

### 2026-10-14 (Session 28 continued) — Variable-Width State Tensor

- **Variable-width state tensor implemented** (TOP PRIORITY — user-elevated): WM `get_compact_state_structured()` returns `(context[69], options[N, 9])` tuple with any N. AN uses sinusoidal positional encoding instead of fixed `nn.Embedding(5)` — same trained network handles 2, 3, 5, 10+ options without reinitialization.
- **Three input formats**: AN accepts flat tensor (backward compat), tuple `(ctx, opts)`, or two-arg `forward(ctx, opts)`. All existing callers work unchanged.
- **WM helper methods**: `compact_context_size()` → 69, `compact_num_signals()` → 9. Structured format separates context embedding from per-option signals cleanly.
- **Tests passed**: Flat backward compat, structured 3/5/8/10 options, batched, gradient flow, end-to-end WM→AN, regression with existing FactsQA pipeline.
- **New environments**: `true_false.py` (2 options — statement verification), `ranking.py` (variable 3-7 options — pick superlative from N candidates). Plus earlier: `advanced_math.py`, `logic_puzzles.py`, `trivia_quiz.py`.
- **Mixed-width training experiment** (`experiments/variable_width_test.py`): 4 conditions, 200 eps.
  - **Zero regression**: Structured format = flat format (Δ = +0.0% on Facts and Math)
  - **Mixed-width trains**: Single AN trained on 2-opt + 5-opt + 3-7-opt simultaneously — no crashes, stable PPO
  - **Cross-width transfer**: Math (unseen in mixed condition) still 77.4% — variable-width training doesn't hurt
  - **Facts 100% across all conditions** — rock-solid
  - TrueFalse ~50% / Ranking ~21%: near-random because WM lacks true/false discrimination signal (options "true"/"false" aren't in graph). WM signals confirmed correct when relevant content exists.
  - **PPO with variable widths**: group-by-width batching strategy — steps grouped by option count, batched per-group, globally normalized advantages
- **Multi-round Llama** (Session 28 earlier): 3 rounds, R1=60%, R2=60%, R3=80%, cumulative=67%, R1 retroactive=60% (zero dilution).
- **Roadmap updated**: "Fixed Option Count" challenge marked RESOLVED. Architecture diagram updated. Environments now 27 domains.
- **P4 Cross-domain synthesis benchmark** (`experiments/cross_domain_synthesis.py`): Tests whether the AN can combine knowledge from 2+ WM domains (geo × taxo, geo × sci, sci × taxo). **100% emergent cross-domain synthesis** — unified WM bridges domains without cross-domain training. Single-domain: 30-55%. All domains: 100% direct AND 100% cross. Creativity delta: **+80.0%** over random. Strongest creativity signal measured. Validates unified WM as natural domain bridge.
- **P5 Confidence head** added to TransformerActionNetwork. Dedicated `nn.Linear → Sigmoid` outputs P(correct), trained via BCE. Backward compatible: `logits, value = an(state)` still works; confidence cached in `an.last_confidence`. Explicit: `an.forward_with_confidence()` returns 3-tuple.
- **Confidence head calibration test** (`experiments/confidence_head_test.py`): 4 conditions. BCE training cuts ECE from 0.564→0.078 (mixed domains). Confidence gap doubles (+0.246→+0.655). Math correlation +0.873. No accuracy regression. **BCE weight 0.5 + mixed domains = best calibration.**
- **P6 MSI sweep**: MSI 5.32 (K=1.925, E=1.106, A=2.500). No regression from variable-width or confidence head. Creativity 100% in sweep (up from 76.9%). All domains within expected ranges.
- **P7 Adversarial confidence gating** (`experiments/adversarial_confidence_test.py`): Confidence gate doesn't filter novel-domain deception (gate trained on geo, tested on sci — no discrimination signal). Geo retention 100% despite adversarial absorption (zero dilution). Finding: confidence gating needs same-domain training or diverse-domain pre-training to generalize.
- **Multi-agent research**: Identified interaction targets — ollama models (Mistral, Gemma, Phi), HuggingFace local models, PettingZoo RL agents, self-play with divergent WMs.
- **P8 Kinship reasoning** (CLUTRR-style): `kinship_reasoning.py` — 15 composition rules, 13 relations, 3 hop levels. Trained on d2 (1+2 hop), tested on d3 (3 hop OOD). **1-hop 100%, 2-hop 68.3%, 3-hop 63.7%** — compositional generalization via WM pivots. 31 environments total.
- P9/P10 skipped (mostly validated/scouting — no blocking items).
- Next session: P11 sandbox observation with new training domains (kinship, logic, advanced math). Integrate BCE confidence as standard training parameter. Full priority cycle complete.

---

### 2026-10-13 (Session 28) — P5/P11 Book Absorption + WM-AN Coupling + Game Library

- **Book absorption pipeline** (`experiments/book_absorption.py`): 5 Gutenberg books, 439,655 tokens, WM grew 180→6,282 nodes. **Zero fact dilution** (4/4).
- **WM-AN coupling isolation** (`experiments/wm_an_coupling_test.py`): **Landmark finding**: WM content variation produces **zero behavioral change** (distance 0.0). AN training produces **207x more impact** (distance 20.7). Math training → most diverse stochastic behavior (4 pages, 46 actions). Novelty training → teaches absorption. RoomNav → no transfer.
- **Game library built** (5 new environments): RockPaperScissors, TicTacToe, NumberGuessing, CoinPrediction, CardWar. All use standard 5-option WM compact state interface.
- **3 new WM signal channels**: Per-option coverage (A), absolute affinity (B), option familiarity (C). Added to `token_graph_world_model.py`.
- **Signal + games experiment** (`experiments/signal_games_test.py`): 4 conditions tested.
  - Extended signals (12ch) **unlock converse page** (7%) and more navigation (5 nav actions vs 1)
  - Game training **massively increases action diversity** (14→49 unique actions)
  - Game training shifts behavior: reading 71%→1.5%, game 28%→96% — active engagement over passive absorption
  - Games are the bigger lever; extended signals help with page exploration
- **Expanded game library** to 8 games + ConfidenceChoice: Added TwentyQuestions (info-theoretic), MazeSolve (spatial nav), TradingGame (buy/sell). ConfidenceChoice env (Signal D) trains AN to pick most-WM-familiar option.
- **Expanded games test** (`experiments/expanded_games_test.py`): 4 conditions (standard, +5 games, +8 games, +8+conf). NumGuess 97.6% with 8 games. GapDetect jumps 20→39% with more game diversity. **5 games is current sweet spot** for sandbox diversity (4 pages, 43 actions, 9% converse). 8 games causes interference at 100 eps. Writing page accessed (2%) for first time with 8 games.
- **200 eps results** (expanded_games_test at 200 eps/domain):
  - Standard (4 domains): 3/5 pages, 16 actions, 0 tokens written
  - **+5 games: 5/5 pages (FIRST TIME), 52 actions, 14 tokens written**, 5 nav actions
  - +8 games: 4/5 pages, 53 actions, 2 tokens written — interference persists (TicTacToe 65→26%, CardWar→0%)
  - +8+ConfChoice: 3/5 pages, 45 actions — ConfChoice at 100 eps doesn't help, may need more
- **Writing output**: "the the the the the the and the and the the the the and the and" (16 tokens, steps 35-50). Repetitive but agent chose to produce output — emergent from game training transfer.
- **5 games at 200 eps is the validated sweet spot**: all 5 sandbox pages, maximum behavioral diversity, no interference.
- **Sandbox home page enriched**: Added explainer text (agent sees what sandbox is) + rotating news bulletin. News fetcher script (`scripts/fetch_news.py`) pulls real BBC headlines + date into `data/news_bulletin.json`. Agent sees different news each home visit.
- **Coding domain planned**: Added to roadmap as PLANNED item — coding envs for training/benchmarks + sandbox coding page. Start with expression evaluation, build toward code completion.
- **P1 Raw teaching at higher difficulty** (`experiments/raw_difficulty_test.py`): Tested raw vs structured at d1/d2/d3 across 8 domains. **No regression >5% at any difficulty.** TextPred shows consistent small drag (-1 to -3%) from function words but doesn't worsen with difficulty. Format independence confirmed under stress. Key finding: Math drops 98.8→55.0% and Sequence drops 100→21.8% at d3 — real difficulty scaling that affects both formats equally.
- **README fully updated**: Architecture (114d/9ch), MSI 5.33, 25 environments, all Sessions 23-28, game library, sandbox milestone, format independence.
- **P2 Focus + confidence-gated write-back** (`experiments/focus_confidence_combined.py`): 7 conditions across 3 topics. **Confidence-gated write-back (gate=0.7) is the best single mechanism** (+9.2% avg). Focus alone hurts (-11.3%). Focus + gate underperforms gate alone. Ancient civilizations: 56.2%→81.0%. Gate filters ~half of writes, keeping only high-confidence answers.
- Next session: Continue priority cycle (P3). Integrate confidence-gated write-back as standard training parameter.

---

### 2026-10-13 (Session 27) — P10 Research + P1 Query Decomposition + P11 Integration & Sandbox

- **P10 External research scouting**: COOPER (learned reputation), IDF-aware sparse retrieval (validates our approach), catastrophic forgetting immunity confirmed. **User directive: no pruning/forgetting — only additive research.**
- **P1 Query decomposition**: Built `experiments/query_decomposition_test.py`. WM pivot discovery **84.4%** raw accuracy. AN ignores pivot channel with direct-only training (9.4%). **5% curriculum → 79.7%, 25% → 90.6%** (exceeds pivot ceiling). Tiny compositional signal unlocks general multi-hop.
- **P11 Integration & Sandbox** (NEW priority tier):
  - **Pivot affinity integrated** as 9th compact state channel in `get_compact_state_tensor()`. State now 114d (was 109d). MSI regression check: no domain >3% drop. Creativity improved to 95.3%.
  - **Navigation + novelty envs built**: `room_navigation.py` (6-room graph, 100% exploration at 200 eps), `novelty_search.py` (absorb novel content, rewards unknown tokens).
  - **Sandbox redesigned** as zero-reward observation environment. 5 page types (home, reading, game, converse, writing). Agent navigates freely, all actions logged.
  - **Sandbox baseline observed**: Stochastic policy → agent goes to game page, plays 198 games (30 unique actions, some correct facts). Baseline (no nav training) → absorbs conversation on loop (199 absorptions). Greedy → stays home. **Navigation skills don't transfer** — room-specific patterns don't generalize to sandbox vocabulary. This is the starting behavioral snapshot. Will re-observe periodically as WM grows richer.
- **Roadmap**: Added P11 with validated results + next steps. CLAUDE.md cycle updated to P1→P11. Rotated P1, P10 items.
- Next session: P2 cycle. Sandbox observation periodic — richer WM content (books, stories) expected to improve behavioral complexity.

---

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
- **Coverage report** (`experiments/coverage_report.py`): WM vocab, relation density, and chat query coverage analysis.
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
