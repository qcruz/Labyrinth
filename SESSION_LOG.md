# Session Log

Reverse chronological — newest first. Sessions 1-26 archived in `docs/session_archive.md`.

---

## Session 58 — 2026-11-04 | WordRelations D1-D7, relational meta-vocabulary, Logic breakthrough

**Tasks accomplished:**
- **WordRelations expanded to 7 difficulty levels**: D1 synonyms, D2 +antonyms, D3 +definitions, D4 +analogies ("A is to B as C is to ?"), D5 +two-hop chains ("synonym of opposite of X"), D6 +odd-one-out (group outlier detection), D7 +relationship identification (meta-relational reasoning).
- **New word data**: Intensity scales (14 scales, e.g. content→happy→joyful→ecstatic→euphoric), part-whole pairs (30 pairs, e.g. wheel/car, page/book), category membership (9 categories with 7-10 members each). Teaching sequences: 758→1477. WM: 714→866 nodes, 9932→12264 edges.
- **Relational meta-vocabulary**: Taught WM that relational terms themselves are synonymous — "opposite"/"not"/"antonym" linked as synonyms, "synonym"/"means"/"same_as" linked, "defined_as"/"is"/"definition" linked. 48 meta-sequences.
- **WordRelations added to incremental training**: WordRel_lv1 added to ALL_DOMAINS in train_incremental.py. Domain count 15→16.
- **Focused training script**: `scripts/train_focused_wordrel_logic.py` — resumable focused training on WordRel + Logic with per-epoch breakdown.

**Training / Testing / Benchmark Results:**

Focused training on WordRel + Logic, 45 epochs total (ep 247→312), loaded from incremental v17 checkpoint:

| Phase | Epochs | WordRel Level | WordRel Avg | WordRel Peak | Logic D1 Avg | Logic Peak |
|-------|--------|---------------|-------------|-------------|-------------|------------|
| 1 (D1 syn only) | 247-257 | D1 | 49.5% | 59% | 14.5% | 16% |
| 2 (D1→D3 chained) | 257-267 | D3 | 72.2% | 80% | 19.0% | 27% |
| 3 (D3 continued) | 267-282 | D3 | 70.2% | 85% | 20.6% | 26% |
| 4 (D4 analogies) | 282-292 | D4 | 67.3% | 77% | 31.1% | 37% |
| 5 (D7 all types) | 292-312 | D7 | 48.1% | 54% | 35.7% | 45% |

Key observations:
- **WordRel D7 at 48% = +28pp above random** with all 7 question types (synonyms, antonyms, definitions, analogies, chains, odd-one-out, relation ID)
- **WordRel D3 peaked at 85%** — strong synonym/antonym/definition recognition
- **Logic D1 broke through** from ~20% plateau to sustained 30-45% range (+15-25pp above random)
- Logic improvement correlated with expanded WM vocabulary (866 nodes with categories, intensity, part-whole data)
- Analogy questions learned quickly (D4 recovered from 46% dip to 77% within 5 epochs)

**Control usage / environment interaction:**

| Epoch Range | Top Combo | Submit Rate | Retrieve Trend |
|-------------|-----------|-------------|----------------|
| 247-267 | optionState→submit (95) | High | Low (~100/ep) |
| 282-292 | optionState→submit (63) | Medium | Rising (~140/ep) |
| 302-312 | optionState→submit (69) | Medium | High (~200+/ep) |

Retrieve usage climbed steadily as training progressed — model learning to query WM before answering. Decompose and review used as enrichment steps in secondary combos.

**Ideas & concepts tested:**
- Relational meta-vocabulary hypothesis validated: teaching WM that relationship terms are synonymous improves cross-phrasing generalization
- Expanded WM vocabulary (intensity/part-whole/categories) appeared to help Logic D1 break through its plateau
- D7 question types (chains, odd-one-out, relation ID) are fundamentally harder — require multi-step reasoning the architecture is learning gradually
- Logic D1 still architecturally limited for negation/conditional structure (identified last session)

**Next session:** Run WordRel D7 in main incremental training. Consider adding higher WordRel difficulties to domain list. Investigate what's driving Logic improvement — is it WM size, training time, or the combined training signal from WordRel? Update ROADMAP with validated results.

---

## Session 57 — 2026-11-04 | Context stripping fix, Memory redesign, 4 new domains

**Tasks accomplished:**
- **Context stripping bug fix (CRITICAL)**: Removed all context stripping from `_do_submit` in `control_env.py`. Old code used `set(candidates)` filtering which stripped problem tokens that matched distractors (e.g., "13" in "13-2=?" when 13 is a distractor). WM handles self-exclusion internally — graph channels use per-option filtered context, positional channels use full context.
- **Memory D1 redesign**: Swapped D1 from random sequences (unsolvable by WM) to ordered domains (days/months from WM teaching data). D2 becomes random sequence recall requiring absorb. Created `ORDERED_DOMAINS_WM` (days/months) and `ORDERED_DOMAINS_ALL` (5 domains). Weighted question distribution toward after/before/next/previous (3x) over ordinal/last (1x).
- **Diagnostic script**: `scripts/diag_scoring_channels.py` — dumps MLP channel importance, per-option channel values, DISCRIMINATES/ANTI flags. Key finding: seq_fwd is #1 channel at 11.4%.
- **WikiCompletionEnv** (NEW): Fill-in-the-blank passage completion from corpus. D1: same-topic distractors, D2: cross-domain distractors, D3: multi-token gaps. `src/environments/wiki_completion.py`.
- **SelfTrainEnv** (NEW): AN-directed learning. Three-phase rounds: pick topic → study passage → quiz. 10 topic pools (chemistry, physics, biology, etc.). Absorption bonus (+0.5) incentivizes absorb→quiz connection. `src/environments/self_train.py`.
- **Added 4 domains to incremental training**: AdvMath_lv1, Logic_lv1, WikiComp_lv1, SelfTrain_lv1. Domain count 11→15.

**Key bugs fixed:**
- Context stripping in `_do_submit` was the PRIMARY cause of Equiv/TokenMath stuck at 30%. Set-based filtering removed problem tokens matching distractors, zeroing all WM signal.

**Training Results — Focused test (4 new domains, 10 epochs, NOT saved to checkpoint):**

| Domain | Ep 1 | Ep 5 | Ep 10 | Random | Trend |
|--------|------|------|-------|--------|-------|
| Logic_lv1 | 15% | 6% | 35% | 20% | Strong late surge |
| WikiComp_lv1 | 23% | 22% | 19% | 20% | Flat (needs leading WM) |
| AdvMath_lv1 | 13% | 17% | 21% | 20% | Slight climb |
| SelfTrain_lv1 | 26% | 31% | 12% | 20% | Volatile, peaked ep 4-5 |

**Training Results — Incremental v17 (ep 238-247, 15 domains, 3/epoch):**

| Domain | Session Avg | Previous (ep 223-227) | Delta |
|--------|-----------|----------------------|-------|
| GapDetect D1 | 87.2% | 91% | -4pp |
| TokenMath D1 | **55.5%** | 30% | **+25.5pp** |
| Kinship D1 | 55.7% | 51% | +4.7pp |
| FactsQA D1 | 53.8% | — | — |
| SelfNoise D3 | 52.6% | 40% | +12.6pp |
| Category D1 | 51.5% | 55% | -3.5pp |
| Equiv D1 | **49.2%** | 31% | **+18.2pp** |
| Sequence D1 | 32.8% | 35% | -2.2pp |
| SelfTrain D1 | 26.1% | — | NEW (+6pp) |
| Memory D1 | 24.0% | 24% | 0pp |
| AdvMath D1 | 21.2% | — | NEW (~random) |
| Logic D1 | 16.8% | — | NEW |
| WikiComp D1 | 12.5% | — | NEW (below random) |
| LlamaConvo D1 | 100% | 100% | 0pp |

**Control usage (avg per epoch):**

| Control | Count/ep |
|---------|----------|
| optionState | 1137 |
| submit | 821 |
| review | 493 |
| decompose | 472 |
| absorb | 436 |
| evaluate | 321 |
| retrieve | 320 |
| generate | 30 |

**Top control combos:** optionState→submit (1340), submit alone (321), optionState→optionState→submit (181), optionState→review→submit (180), decompose→optionState→submit (164), absorb→optionState→submit (164).

**Ideas & concepts tested:**
- Context stripping was the root cause of math domain stagnation — not MLP dilution as initially hypothesized. The MLP already weighted seq_fwd as #1 channel (11.4%), but the signal was being zeroed by the bug.
- Memory D1 ordinal questions (first/last) still unsolvable because cyclic WM wrapping makes all day/month tokens identical. After/before/next questions work via sliding window. User decided to let MLP learn patterns through training rather than hand-feeding ordinal data.
- WikiComp needs the leading WM (45K nodes) — enriched WM (393 nodes) has insufficient corpus coverage for passage fill-in.
- SelfTrain's multi-phase flow is complex for the AN; needs more training time.

**Next session:** Continue incremental training. Consider running with leading WM for WikiComp/SelfTrain. Fresh MSI/CLS run. Investigate Sequence stagnation. Explore difficulty escalation for TokenMath/Equiv (now >45%).

---

## Session 56 — 2026-11-02 | LlamaConversation full pipeline, D2 design, training roadmap

**Tasks accomplished:**
- **Full-response TextGen flow**: Rewrote `_do_generate` — TextGen called with `"format a response from this context:" + context`, produces complete response string stored as selectable option. Multiple generates accumulate options. `optionState` selects one full response. `submit` sends to Llama.
- **Removed grading/prompting**: Llama replies naturally — no grade scoring, no system prompts. Transcript records raw conversation.
- **TextGen integration**: Loaded trained TextGen from `leading_model.pt`, extracted standalone to `checkpoints/textgen.pt`. Passed to LlamaConvo envs via `set_tools(wm, an=an, textgen=textgen)`.
- **Retrieve fallback for sparse WM**: Random WM node sampling when pivot candidates return nothing. Sorted by edge count ascending (outliers/less common nodes preferred).
- **Removed content fallback lists**: `_get_content_options` returns empty if no candidates — no hardcoded stopword fallbacks.
- **Integrated LlamaConvo as standard domain**: Added `LlamaConvo_lv1` (D1) and `LlamaConvo_lv2` (D2) to `train_incremental.py`. Same structure as all other domains — interleaved rotation, same controls, same PPO updates.
- **D1 reward**: `0.5 + 0.1 * min(len(output), 10)` content+length bonus + 0.3 different-content bonus.
- **D2 implemented**: WM growth reward (`0.3 base + 0.1 * new_nodes + 0.01 * new_edges`). AN controls absorb (no auto-absorb). 5 exchanges per episode. `_wm_snapshot` tracks pre-exchange WM size.
- **"hello" seed**: Both model-first and llama-first episodes seed with `["hello"]`.
- **Generate + retrieve enabled on ALL domains**: `ENABLED_CONTROLS` includes both for every environment.
- **Created `docs/TRAINING_ROADMAP.md`**: Difficulty progression plan for LlamaConversation (D1-D5) and all 9 standard domains (D1-D3), with escalation rules and training config.
- **Created `scripts/train_llama_conversation.py`**: Standalone conversation training script (superseded by incremental integration but retained).

**Key bugs fixed:**
- AN forward returns `(logits, value)` tuple, not dict — fixed unpacking in conversation training
- Dual-mode output_buffer/working_buffer prevented submit — unified to always build output_buffer
- `_is_control_available` filtered generate when TextGen not passed to env
- Median edge-count filter in retrieve eliminated all candidates at small WM scale
- Scoring head trained on math domains scored all content words identically (-0.660) — mitigated by full-response selection

**Training Results — Incremental v17 (10 epochs, 3 domains/epoch):**

| Domain | Accuracy (when sampled) |
|--------|------------------------|
| FactsQA | 60% |
| Category | 40% |
| TokenMath | 20% |
| Equiv | 20% |
| Sequence | 20% |
| Kinship | 40% |
| GapDetect | 60% |
| Memory | 20% |
| SelfNoise | 60% |
| LlamaConvo | 0% (multi-exchange metric issue) |

**Control usage (typical epoch):**
| Control | Count/epoch |
|---------|------------|
| optionState | ~8 |
| submit | ~5 |
| generate | ~3 |
| retrieve | ~2 |
| review | ~2 |
| absorb | ~1 |

**Ideas & concepts tested:**
- Full-response generate flow works — TextGen produces complete sentences, AN selects from multiple options. Quality limited by TextGen corpus (science-heavy regardless of topic).
- Scoring head bias toward math tokens is structural — trained on math/category domains. Full-response selection mitigates by operating on multi-token options.
- LlamaConvo acc=0% is a metric artifact — `collect_episodes` tracks per-step accuracy, but conversation correctness is per-exchange. Need conversation-specific metrics.

**Next session:** Test D2 conversation training. Run incremental training with LlamaConvo_lv2 and observe WM growth. Update ROADMAP.md with current status.

---

## Session 55 — 2026-11-01 | AN/MLP merge test — parallel training + weight averaging

**Tasks accomplished:**
- **Designed and ran AN/MLP merge experiment**: Trained two specialized models on same enriched WM — Model A (TokenMath, Equiv, Sequence) for 20 epochs, Model B (FactsQA, Category, Kinship) for 20 epochs
- **Tested MLP merge via weight averaging**: Averaged scoring_head weights from A+B, then trained on standard incremental setup (3 shuffled domains/epoch, all 9 domains) for 10 epochs
- **Created merge checkpoint pipeline**: `checkpoints/absorb_test_A.pt`, `absorb_test_B.pt`, `incremental_merged.pt`

**Training Results — Specialized Models (20 epochs each):**

| Model | Domain | Final Epoch Acc |
|-------|--------|----------------|
| A (Math) | TokenMath | 36% |
| A (Math) | Equiv | 33% |
| A (Math) | Sequence | 23% |
| B (Lang) | FactsQA | 69% |
| B (Lang) | Category | 48% |
| B (Lang) | Kinship | 54% |

**MLP Merge Results — 10 epochs incremental training (avg across appearances):**

| Domain | Control (fresh) | MLP Merge | Delta |
|--------|----------------|-----------|-------|
| FactsQA | 39% | 44% | +5pp |
| Category | 26% | 43% | **+17pp** |
| Sequence | 16% | 29% | **+13pp** |
| TokenMath | 17% | 24% | +7pp |
| Equiv | 20% | 17% | -3pp |
| Kinship | 43% | 48% | +5pp |
| GapDetect | 71% | 67% | -4pp |
| Memory | 23% | 23% | 0pp |
| SelfNoise | 56% | 59% | +3pp |

**Ideas & concepts tested:**
- **MLP merge works**: Averaged scoring_head from two domain-specialized models gives a fresh transformer a significantly better starting point. Category +17pp, Sequence +13pp — the MLP learns WM signal patterns that generalize across domains
- **Partial condition 3 (MLP + transformer merge)** also looked promising (Category 40%, Kinship 57% in first 5 epochs) but had timing anomalies — needs further investigation
- **Key insight**: The scoring MLP is the most transferable component. It learns to read WM channels in a domain-general way. Merging two specialized MLPs creates a scorer that handles both math and language signal patterns

**Next session:** Review llama absorb environment status. Consider full merge test (conditions 3+4). Update roadmap.

---

## Session 54 — 2026-11-01 | TokenMath regression fix, split sliding window, sleepstate analysis

**Tasks accomplished:**
- **Diagnosed TokenMath regression root cause**: Sliding window backward extensions overwrote forward scores (`-2 < +5` is true, so backward replaced forward). All options scored -1.0 after normalization — zero discrimination. Confirmed with chain trace: correct answer had valid forward match but got destroyed by backward match from other sequences.
- **Fixed sliding window forward/backward overwrite**: Split into separate `fwd_scores` and `bwd_scores` arrays. Forward wins when present, backward fills gaps. TokenMath recovered 15.7% → 42.1% over 20 epochs.
- **Split slide_win into two channels (v16)**: Channel 13 = `seq_forward` (positive, forward chain extension), channel 14 = `seq_backward` (positive, backward chain extension). Both normalized 0-1 independently. MLP learns when each matters. Scoring MLP input 14→15 channels, option tensor 15→16 wide.
- **v16 migration**: AN policy weights carried from v15, scoring_head + option_proj reset for new dimensions. Recovery to v15 levels in ~20 epochs.
- **Created docs/WM_SIGNALS.md**: Living document tracking all 15 WM channels, limitations, proposed additions (edge_distance, transition_prob, relative_position), ablation plan, signal interaction hypotheses. Includes full WM data store inventory.
- **Sleepstate analysis**: Tested `sleepstate_consolidate` on enriched WM. Created 5,000 transitive edges (+80% edges, avg neighbors 15.8→39.4). Category +10pp, Equiv +5pp, TokenMath +5pp. But Sequence -3pp, Kinship -4pp. New edges are weak (avg 0.52 vs 11.49) and distant (avg 4.1 vs 2.3). 32% math↔math, 50% other↔other. Helps broad connectivity domains, hurts precise sequential domains.

**Ideas & concepts tested:**
- Forward/backward sliding window signals are complementary, not conflicting — splitting them lets the MLP learn each independently
- Memory D1 "before" queries need seq_backward; "after" queries need seq_forward. With split channels, absorb→submit gives 60% on Memory (10% without absorb)
- Sleepstate creates useful category associations (France↔Italy, Thailand↔Japan) but also noisy cross-domain links (7↔followed_by, second↔liter, 36↔26). Need targeted consolidation that avoids polluting sequential structure.

**Training / Testing / Benchmark Results:**

v16 training (split sliding window, migrated from v15 epoch 170):

| Domain | v16 ep 180 | v16 ep 190 | v16s ep 200 (sleepstate) |
|--------|-----------|-----------|--------------------------|
| FactsQA | 41.9% | 66.9% | 66.5% |
| Category | 40.0% | 56.3% | 66.2% |
| Sequence | 25.8% | 39.3% | 36.1% |
| TokenMath | 18.0% | 33.3% | 38.1% |
| Equiv | 19.5% | 41.1% | 45.6% |
| Kinship | 49.6% | 50.9% | 46.8% |
| GapDetect | 75.9% | 93.9% | 93.8% |
| Memory | 22.4% | 23.6% | 21.9% |
| SelfNoise | 51.3% | 43.5% | 41.7% |

Sleepstate WM impact:

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Edges | 6,228 | 11,228 | +80% |
| Avg weight/edge | 11.42 | 6.66 | -42% |
| Avg neighbors/node | 15.8 | 39.4 | +149% |
| New edge avg dist | — | 4.1 | (vs 2.3 original) |

**Control usage (v16s ep 191-200):**

| Control | Per epoch |
|---------|----------|
| optionState | 1735 |
| submit | 1288 |
| absorb | 820 |
| review | 825 |
| decompose | 700 |
| evaluate | 322 |

**Next session:**
- Implement targeted sleepstate that avoids creating sequential noise (filter by edge type or limit to high-confidence category associations)
- Continue v16 training to see full convergence with split channels
- Add edge_distance and transition_probability channels (highest priority from WM_SIGNALS.md)
- Investigate Memory domain workflow — AN needs absorb→optionState→submit pattern consistently

---

## Session 53 — 2026-11-01 | Absorb ungating, directional sliding window, NoiseExploration, model integration roadmap

**Tasks accomplished:**
- **Discovered absorb was gated OFF in all environments**: Every training env had `CTRL_ABSORB` in `_is_control_available` return False. This is why absorb was never selected across 90+ epochs. Removed gate from all 8 training envs.
- **Added absorb cost controls**: Consecutive absorb penalty (-0.5), per-episode escalating cost (-0.05 * call_number), hard cap at 6 per episode. Prevents absorb spam that caused 180s/epoch slowdown.
- **Directional sliding window fix**: Backward chain extensions in `compute_sliding_window_signal` now score negative instead of same as forward. Normalization uses max absolute value to preserve sign. Fixes Sequence domain where predecessor scored same as successor.
- **New NoiseExplorationEnv**: Pure AN decision-making without WM context. D1=any selection (100%), D2=different from last (~55%), D3=pick unused (~7% raw). Difficulty is cumulative mix (D3 = 33% each lv1/lv2/lv3). Tests baseline AN competency.
- **Model-to-model integration roadmap**: Added 5-layer plan to P7 — WM merge, MLP merge, head integration (undetermined, preserves model identity), conversational knowledge extraction, generalized AI interaction.
- **Cyclic knowledge representation bug identified**: WM teaching data for days/months creates uniform positional coverage (every token at every position). Sliding window can't discriminate because intersection always finds overlap. Interesting architectural finding — logged for future investigation.

**Ideas & concepts tested:**
- Absorb creates co-occurrence edges but not ordinal structure — Memory D1 (ordinal recall) doesn't benefit because random word sequences have no pre-existing WM relationships
- Directional sliding window helps Sequence (21%→26-29%) but not a full breakthrough — other channels (nb_overlap, edge_rec, etc.) saturated at 1.0 for all day/month options, drowning the signal
- SelfNoise D3 level-3 (pick unused) is essentially unsolvable without episodic memory — the AN has no mechanism to remember previous round selections
- Model identity preservation: head weights encode behavioral identity, merging may erase individuality. Left as undetermined research question.

**Training Results:**

v15 checkpoint progression (loaded from v13 epoch 90, absorb ungated):

| Domain | Ep 91-100 | Ep 101-110 | Ep 111-120 | Ep 131-140 | Ep 141-150 |
|--------|-----------|------------|------------|------------|------------|
| GapDetect | 83.1% | 90.8% | 94.5% | 86.4% | 93.7% |
| FactsQA | 44.5% | 68.2% | 68.2% | 62.5% | 56.2% |
| Category | 44.6% | 53.2% | 61.3% | 52.4% | 51.4% |
| Kinship | 38.7% | 38.6% | 45.5% | 43.7% | 42.5% |
| Sequence | 20.7% | 22.6% | 21.8% | 29.0% | 24.9% |
| Memory | 20.7% | 24.3% | 21.6% | 23.0% | 22.1% |
| Equiv | 39.4% | 40.7% | 46.6% | 20.6% | 21.2% |
| TokenMath | 34.6% | 31.7% | 43.0% | 20.1% | 15.7% |
| SelfNoise | — | — | — | 40.5% | 38.5% |

Note: Ep 121-130+ added SelfNoise and switched to 3 random domains/epoch (no fixed). Equiv and TokenMath dropped after reduced training frequency.

**Control usage (ep 141-150 avg):**

| Control | Uses/ep |
|---------|---------|
| optionState | 1,687 |
| submit | 1,227 |
| decompose | 756 |
| review | 666 |
| absorb | 637 |
| evaluate | 589 |

**Key combos:** optionState→submit (dominant), absorb→optionState→submit (stable pattern), decompose→optionState→submit.

**Absorb trajectory:** 0 (gated) → 1,500/ep (ungated, no constraints) → 1,086/ep (with constraints) → 637/ep (stabilized). Healthy integration into workflow.

**Focused SelfNoise D3 test (v15, 10 epochs):** D1=100%, D2=40.1% (18%→55% climbing), D3=6.8% (stuck, needs episodic memory).

**Files changed:**
- `src/environments/control_env.py` — absorb consecutive penalty, escalating cost, episode cap
- `src/environments/*.py` (8 envs) — removed CTRL_ABSORB from gating
- `src/environments/noise_exploration.py` — new env
- `src/world_model/token_graph_world_model.py` — directional sliding window
- `scripts/train_incremental.py` — v15/v16 configs, NoiseExploration import, domain groups
- `ROADMAP.md` — model-to-model integration (P7)

**Next session:**
- Investigate TokenMath regression (15.7%, below random)
- Consider restoring fixed domain inclusion or increasing DOMAINS_PER_EPOCH to ensure coverage
- Continue v15 training or start v17 with adjusted config
- Logic puzzles domain (roadmap item)
- Model-to-model integration Layer 1 (WM merge) test when ready

---

## Session 52 (part 2) — 2026-10-31 | Live WM observation + performance diagnosis + architectural solutions

**Tasks accomplished:**
- Diagnosed Memory D1 stuck at random: WM has zero signal for episode-internal sequences (word pool tokens never observed together). All channels return 0.0 or noise.
- Implemented live WM observation: `observe_sequence(context_tokens)` at each step in ControlEnv. Base weight 0.1, boosted by AN confidence. Gives the WM live edges from the episode's token stream.
- Verified Memory D1 signal: sliding window correctly ranks answers 1st in 5/5 test trials (was 0.0 before).
- Discovered severe performance regression: one epoch went from ~80s to ~506s (6.3x slower) due to WM edge growth during training.
- Profiled leading WM (45K nodes, 2.8M edges) to isolate bottleneck sources.
- Tested 3 optimization approaches (cache, thinning, sampling) — none sufficient.
- Designed 2 long-term architectural solutions: parallel array edge storage + incremental embedding sums.
- Designed sleepstate concept: transitive edge creation pass (A-B + B-C → weak A-C).

**Performance diagnosis:**

| Metric | Before live obs | After live obs |
|--------|----------------|----------------|
| Epoch time (8 domains) | ~80s | ~506s |
| WM edges (start→end of epoch) | 6.7K→6.7K | 6.7K→23.6K |
| get_compact_state_structured avg | ~5ms | 15.8ms |
| observe_sequence avg | 0ms | 2.7ms |

**Bottleneck breakdown (TokenMath, 5 episodes):**

| Component | Time | % | Calls |
|-----------|------|---|-------|
| get_compact_state_structured | 37.5s | 70% | 2380 (15.8ms avg) |
| observe_sequence | 5.5s | 10% | 2000 (2.7ms avg) |
| Other (AN forward, PPO) | 10.2s | 20% | — |

**Per-channel costs inside get_compact_state_structured (at ~6.6K edges):**

| Channel | Time (5 opts) | % of total |
|---------|--------------|------------|
| multihop_recency | 1.41ms | 27% |
| pivot_affinity | 1.34ms | 26% |
| seq_cooccurrence | 0.89ms | 17% |
| rich (positional) | 0.35ms | 7% |
| unpositioned | 0.34ms | 7% |
| All others | 0.11ms | 2% |
| **TOTAL** | **5.22ms** | |

Top 3 channels (multihop, pivot, seq_cooc) account for 70% of query time. All involve neighbor traversal that scales with edge density. As WM grows from 6K to 20K+ edges, these become 3-4x slower.

**Deep profiling — leading WM (45K nodes, 2.8M edges):**

| Operation | Time | Details |
|-----------|------|---------|
| observe_sequence (bulk=True, edge creation only) | 0.0ms | Dict updates are O(1) per edge |
| observe_sequence (full, with embeddings) | 56.5ms | 56.4ms is `_update_embeddings` |
| _update_embeddings per call | 56ms | Iterates ALL neighbors of each observed token |

**Hub token neighbor counts (leading WM):**

| Token | Neighbors |
|-------|-----------|
| "the" | 30,846 |
| "is" | 8,729 |
| "what" | 4,740 |
| "of" | ~20K+ |

Root cause: `_update_embeddings` does `for nb_id in neighbors:` for each observed token. Hub tokens with 30K+ neighbors → 30K+ dict lookups × 2 (bidirectional edges) per call. Edge creation itself is O(context_window²) per observation and takes ~0ms.

**Edge growth from 40 observations at leading WM:** Only ~90 new edges created (existing edges just strengthened). The cost is NOT new edge creation — it's iterating existing neighbors for embedding convergence.

**Two time drains identified:**
1. `get_compact_state_structured`: 70% of epoch time. Neighbor traversal in multihop/pivot/seq_cooc channels. Scales with edge density per token.
2. `_update_embeddings` in `observe_sequence`: 56ms per call at leading WM. Iterates ALL neighbors of observed tokens for embedding convergence step.

**Sliding window uses positional sequence index, NOT edges:** `_token_pos_sequences` is a parallel data structure mapping `(token_id, position) → set[sequence_ids]`. This was flagged — all signal channels should eventually use WM edge data exclusively. The positional index is a shortcut that doesn't scale with the rest of the graph.

**Optimization approach comparison (v13 checkpoint, 3 domains × 5 eps each):**

| Approach | TokenMath | Memory | FactsQA | Total Time | Speedup |
|----------|-----------|--------|---------|------------|---------|
| Baseline | 33% | 30% | 36% | 123.4s | — |
| Cache (skip if ctx unchanged) | 36% | 35% | 34% | 122.1s | 1% |
| Thin20 (threshold 50→20) | 32% | 29% | 28% | 117.8s | 5% |
| Sample30 (cap 30 nb/token) | 33% | 38% | 28% | 106.9s | 13% |

- Cache: 9.9% hit rate — context changes almost every call, cache rarely fires
- Thin20: Modest speedup but accuracy hurt across all domains
- Sample30: Best speedup, best Memory, but FactsQA dropped 8pp from lost edge info
- None are dramatic wins — the fundamental issue is neighbor iteration scaling

**Architectural solutions designed (implementing next):**

1. **Incremental embedding sums**: Maintain running `_nb_embedding_sum[node_id]` and `_nb_total_weight[node_id]` per node. When a new edge is created or weight updated, adjust the running sum incrementally. `_update_embeddings` becomes O(sequence_length) instead of O(total_neighbors). Eliminates the 56ms bottleneck at leading WM scale.

2. **Sleepstate — transitive edge creation**: A WM update pass that creates edges from sequence-mediated paths. If A-B and B-C have edges, create weak A-C edge with discounted properties (weight = min(A-B, B-C) × discount, avg_distance = sum of component distances). Consolidates multi-hop relationships into direct edges, potentially replacing expensive multihop/pivot computation at query time. Could be implemented as a control token (AN decides when to "consolidate").

**Next:** Implement incremental embedding sums, create moderate WM for testing, implement sleepstate.

---

## Session 52 — 2026-10-31 | Sliding window channel + MemoryTestEnv + v13 training

**Tasks accomplished:**
- Built `compute_sliding_window_signal` — position-aware sequential matching in WM. Each option scored by chain depth up to its position (not full chain length). For chain `[1,+,8,=,9]`: option `8` scores 3, option `9` scores 5.
- Integrated as WM channel 13 (sliding_window). Option tensor now (N, 15): 14 WM channels + 1 control token ID.
- Updated scoring MLP input: 13 → 14 channels (481 params). Updated all channel slices in control_env.py and train_focused.py.
- Built `MemoryTestEnv` (src/environments/memory_test.py) — working memory and temporal reasoning:
  - D1: Random word sequence + ordinal/temporal recall (first, second, last, before, after)
  - D2: General knowledge ordering (days, months, seasons, numbers, alphabet) — no priming
  - D3: Historical temporal ordering (STUB, falls back to D2)
- Added answers_ready flag (env_flag in context tensor, dim 70) so AN detects when optionState has loaded answers
- Ran 40 epochs of v13 incremental training (8 domains, fresh checkpoint due to dimension change)

**Training Results (v13, 8 domains, epochs 1-40):**

| Domain | Ep 1 | Ep 10 | Ep 20 | Ep 30 | Ep 40 | Avg (31-40) |
|--------|------|-------|-------|-------|-------|-------------|
| FactsQA | 13% | 60% | 82% | 64% | 82% | 72.2% |
| Category | 29% | 42% | 58% | 44% | 55% | 52.1% |
| Sequence | 24% | 26% | 27% | 24% | 20% | 22.7% |
| TokenMath | 24% | 29% | 42% | 37% | 37% | 38.1% |
| Equiv | 19% | 34% | 46% | 39% | 33% | 40.5% |
| Kinship | 40% | 48% | 51% | 56% | 51% | 49.6% |
| GapDetect | 11% | 82% | 94% | 89% | 89% | 91.2% |
| Memory | 22% | 20% | 19% | 24% | 19% | 20.1% |

**Key findings:**
- Sliding window channel broke TokenMath out of random: was stuck at ~20% for 50 epochs in v12, now 38-44% in v13
- Equiv similarly improved: 20% → 40-48%
- Memory stuck at random (20%) through 40 epochs — needs investigation
- GapDetect near ceiling (91%+), FactsQA strong (72%+), Kinship stable (50%+)
- Sequence still at random — may need different WM signal approach

**Control usage (ep 31-40):**

| Combo | Count |
|-------|-------|
| optionState→submit | 5724 |
| submit (bare) | 3647 |
| optionState→optionState→submit | 1491 |
| decompose→optionState→submit | 1095 |
| evaluate→optionState→submit | 1044 |
| optionState→review→submit | 1034 |

**Architecture changes:**
- Channel layout: 0-12 unchanged, 13: sliding_window, 14: control_token_id
- compact_num_signals: 14 → 15
- Scoring MLP: Linear(14,32)→ReLU→Linear(32,1), 481 params
- Context tensor: 70d (69 + env_flag)
- New checkpoint: incremental_v13.pt (incompatible with v12)

**Next session:** Diagnose Memory domain — why stuck at random. Then continue training.

---

## Session 51 (part 5) — 2026-10-30 | Scoring MLP — parallel A/B/C/D test of 4 channel weighting approaches

**Tasks accomplished:**
- Designed and implemented 4 approaches to learned WM channel weighting, all in one test script (`scripts/test_channel_approaches.py`)
- Added `_submit_scorer` pluggable callback to `ControlEnv._do_submit` for testing alternative scoring functions
- Ran all 4 approaches in parallel on TokenMath D1 (20 epochs each, fresh AN, enriched WM)
- Identified Approach 2 (scoring MLP) as winner; Approach 4 (two-pass blend) as future enhancement
- Updated roadmap with validated scoring MLP, known gaps for context-independence, and Approach 4 as deferred item
- Updated README with scoring MLP in architecture diagram and submit spec

**4 approaches tested:**

| # | Approach | Architecture | Input |
|---|----------|-------------|-------|
| 1 | Feature weights | Linear(39,64)→ReLU→Linear(64,13)→Sigmoid | Per-channel range, entropy, max-vs-mean gap |
| 2 | Scoring MLP | Linear(13,32)→ReLU→Linear(32,1) per option | 13 normalized WM channels |
| 3 | Rank elimination | Same MLP but used in evaluate to eliminate worst option | 13 normalized WM channels |
| 4 | Two-pass blend | MLP + AN logits × learned alpha | WM channels + AN policy logits |

**Results (TokenMath D1, 20 epochs, random baseline = 20%):**

| Approach | Best Epoch | Avg (last 5) | Trend (1st→2nd half) | Verdict |
|----------|-----------|-------------|---------------------|---------|
| 1. Feature weights | 30% (ep 5) | 24.4% | -1.1% (declining) | Peaked early, regressed |
| **2. Scoring MLP** | **35% (ep 14)** | **25.5%** | **+3.2% (climbing)** | **Winner — best peak, positive trend** |
| 3. Rank elimination | 23% (ep 16) | 20.2% | +0.6% (flat) | Failed — stuck at random |
| **4. Two-pass blend** | **32% (ep 13)** | **25.8%** | **+6.7% (strongest climb)** | Future enhancement — alpha stuck at 0.5 |

**Key findings:**
- Nonlinear per-option scoring (Approach 2) outperforms all linear weight approaches (v3-v9 from part 4)
- The scoring MLP learns channel interactions that linear weights cannot express
- Approach 4's blend showed strongest trend but alpha didn't learn — the internal MLP did the work, AN logits were still random
- Approach 3 (adding evaluate complexity) hurt rather than helped — simpler is better
- Both winners use the same core: `Linear(13,32)→ReLU→Linear(32,1)` per option with shared weights

**Architecture decision:**
- Scoring MLP (Approach 2) adopted as the submit scoring mechanism
- 449 parameters, separate optimizer at lr=0.01, CE loss decoupled from PPO
- Pluggable via `_submit_scorer` callback for future experimentation
- Approach 4 deferred — revisit when AN policy matures and logits carry meaningful signal

**Next session:** Consolidate scoring MLP into core architecture. Fresh checkpoint with full 7 domains + full controls. Resume 10-epoch incremental training.

---

## Session 51 (part 4) — 2026-10-30 | Per-option exclusion fix, positional channel fix, channel weight head experiments

**Tasks accomplished:**
- Verified per-option self-exclusion implementation in WM `get_compact_state_structured`
- Discovered per-option exclusion breaks positional matching for Sequence domain — excluding a context token shortens the positional match, inflating "outside" scores for context tokens appearing as options
- **Fixed: split positional vs graph channels** — positional channels (blended, outside, match_count) use full unfiltered context; graph channels (affinity, overlap, etc.) use filtered context with per-option exclusion. Preserves positional accuracy while preventing graph self-boosting.
- Added roadmap item for longer-term positional match quality improvements
- Ran 6-domain training (v2 checkpoint, ep 1-20): FactsQA 86%, Category 84%, Kinship 79% learning well; TokenMath 22%, Equiv 21%, Sequence 14% stuck at random
- Focused training on 3 stuck domains (ep 21-30): all flat at random despite high WM ceilings (TokenMath 96%, Equiv 98%, Sequence 56%)
- **Per-channel diagnostic**: identified that channels 0,1 (blended/outside) pick correct answer 96-100% alone, but naive 13-channel sum drowns discrimination in 8-10 noise channels
- **Channel weight head experiments** (v3-v9):
  - v3: MLP head on transformer context, shared optimizer — no movement (weights stay ~0.5)
  - v4: Dedicated AN forward pass on answer options in submit — same issue, gradient too indirect
  - v5: Per-channel min-max normalization before weighting — better score separation but still flat
  - v6: Context-dependent MLP head (original design restored) — same as v3
  - v7: Detached context to decouple from PPO — still flat, gradients flow but too slow at lr=5e-4
  - v8: Separate optimizer at lr=0.01 for head — weights move but learn WRONG channels (zeroed blended, kept noise)
  - v9: Variance-based input (per-channel variance across options) — flat, variance patterns don't distinguish good channels

**Ideas & concepts tested:**
- Shared optimizer at PPO lr (5e-4) is too slow for channel weight convergence — needs ~20x higher lr
- But higher lr with transformer context representation learns wrong channels — PPO shapes the context for control selection, not answer discrimination
- Detaching context output prevents backprop interference but still feeds PPO-shaped features
- Channel variance across options is not a sufficient signal — same channels have similar variance whether they discriminate or not
- The fundamental challenge: gradient signal for "which channels discriminate" is indirect and context-dependent. Simple heads learn correlations that don't generalize.

**Training / Testing / Benchmark Results:**

WM ceilings (per-option exclusion with positional fix):

| Domain | WM Ceiling | Random |
|--------|-----------|--------|
| TokenMath D1 | 96% | 20% |
| Equiv D1 | 98% | 20% |
| Sequence D1 | 56% | 20% |
| FactsQA D1 | 100% | 20% |

Per-channel diagnostic (TokenMath/Equiv):

| Channel | TM picks correct | Equiv picks correct | Helps? |
|---------|-----------------|-------------------|--------|
| blended | 96% | 100% | HELPS |
| outside | 98% | 100% | HELPS |
| seq_cooc | 70% | 75% | HELPS |
| match_ct | 7% | 19% | HURTS |
| affinity | 2% | 9% | HURTS |
| nb_overlap | 2% | 9% | HURTS |
| edge_rec | 2% | 9% | HURTS |
| multihop_rec | 2% | 9% | HURTS |
| familiarity | 2% | 9% | HURTS |

6-domain training (incremental_v2, ep 1-20):

| Domain | Ep 1-10 Avg | Ep 11-20 Avg | Last Ep |
|--------|-------------|-------------|---------|
| FactsQA | 68.9% | 85.8% | 91% |
| Category | 56.2% | 84.4% | 88% |
| Kinship | 47.8% | 78.8% | 77% |
| TokenMath | 18.8% | 21.7% | 24% |
| Equiv | 19.5% | 20.9% | 23% |
| Sequence | 27.8% | 13.6% | 15% |

**Control usage:**
- optionState→submit dominant combo by ep 20 (4297 occurrences)
- Bare submits dropped from 4569 (ep 1-10) to 1724 (ep 11-20)
- AN learns workflow but not answer discrimination

**Next session:** Resolve learned channel weighting — core architecture feature needed for continual learning. See detailed plan below.

---

## Session 51 (part 3) — 2026-10-30 | Unified context architecture + evaluate control token

**Tasks accomplished:**
- Redesigned optionState/submit architecture: answer options injected directly into context as raw tokens, no separate AN forward pass for content selection
- Submit now reads highest-activated answer token via WM signal (sum of 13 channels)
- Removed content selection training step from `collect_episodes` — AN is purely a workflow controller
- Implemented `evaluate` control token: runs AN forward pass on answer tokens, removes lowest-scored (one per call). Inverse of review.
- Added control combo tracking to `collect_episodes` — tracks full control sequences per submit cycle
- Fresh checkpoint (`incremental_unified.pt`) trained from scratch with new architecture

**Architecture change — unified context:**
- **Before:** optionState ran a separate AN forward pass on content options. Two-pass architecture (AN for workflow + AN for content).
- **After:** optionState injects raw answer tokens into context. Submit reads WM activation to pick the answer. Single-pass — AN controls workflow only, WM does content reasoning.
- **evaluate:** AN forward pass available as optional control token. Removes weakest answer token from context (one per call). AN learns WHEN its evaluation is worth the step cost.

**Training results — Unified context, 7 domains D1 (epochs 1-40):**

| Block | TokenMath | FactsQA | Category | Sequence | GapDetect | Kinship | Equiv |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1-10 | 18.9% | 40.9% | 44.1% | 22.7% | 20.4% | 21.7% | 30.2% |
| 11-20 | 19.7% | 42.4% | 43.2% | 23.4% | 21.2% | 19.3% | 29.6% |
| 21-30 | 19.9% | 45.5% | 43.9% | 23.3% | 19.2% | 19.4% | 29.3% |
| 31-40 (+evaluate) | 21.5% | **57.6%** | **64.1%** | 20.0% | 20.5% | 20.7% | 29.7% |

**Control usage (ep 31-40 avg/ep):**

| Control | Count/ep |
|---------|----------|
| optionState | 4891 |
| submit | 3478 |
| decompose | 1841 |
| review | 1740 |
| evaluate | 542 |

**Key findings:**
- WM signal alone gives FactsQA 41% and Category 44% from epoch 1 (double random) — no AN content training needed
- evaluate token caused major accuracy jump: FactsQA 45.5%→57.6%, Category 43.9%→64.1%
- Evaluate being used ~542/ep — AN is learning when it's valuable
- GapDetect, Kinship, Sequence, TokenMath still near random — may need WM enrichment or more epochs
- Equiv stable at ~30% (above random) across all blocks

**Next steps:**
- Run 20 more epochs to check if stuck domains improve
- Track control combo sequences to understand workflow patterns
- If no improvement on stuck domains, investigate WM data coverage

---

## Session 51 (continued) — 2026-10-29 | Review unblock, 7-domain mixed training, transfer test

**Tasks accomplished:**
- Discovered review was blocked by `_is_control_available` in ALL 22+ environments — it could never be selected
- Removed CTRL_REVIEW from block lists across all environments (kept in envs that use it for special logic: text_fidelity, text_review, text_production, llama_interaction, source_evaluation, facts_gen)
- Added full code review as high-priority roadmap item
- Trained epochs 211-260 with review unblocked
- Transfer test: ran GapDetect, Kinship, Equiv at D1 with existing checkpoint
- Mixed all 7 domains (4 at D2 + 3 at D1) for combined training
- Added CLAUDE.md rule: new domains start at D1
- Documented per-epoch training process

**Training process breakdown (per epoch, per domain):**
1. **Collect 5 episodes** — each episode runs environment to completion with stochastic policy (sampled actions). WM observes problem tokens read-only. AN sees 14-channel compact state for context + control token options.
2. **Control selection** — AN outputs logits over control tokens, samples one. Environment executes it (decompose adds tokens, review removes lowest-scoring, optionState triggers content selection, submit delivers answer).
3. **Content selection** — when optionState fires, a second AN forward pass ranks the 5 answer options. Selection stored for submit. This generates an extra training step injected into the trajectory.
4. **GAE advantage computation** — rewards processed backward (discount=0.99, lambda=0.95) to compute per-step advantages.
5. **PPO update (4 passes)** — policy loss (clipped PPO), value loss (smooth L1), entropy bonus, confidence loss (BCE on correctness), novelty loss (MSE on WM familiarity). Gradients clipped at 0.5, Adam optimizer.
6. **Reported accuracy** = stochastic training accuracy on content selections across 5 episodes.

**Training results — Review unblock + mixed training (epochs 211-260):**

| Block | TokenMath D2 | FactsQA D2 | Category D2 | Sequence D2 | GapDetect D1 | Kinship D1 | Equiv D1 | review/ep |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 201-210 (pre-unblock) | 24.7% | 93.5% | 91.9% | 10.5% | — | — | — | 0 |
| 211-220 (review unblocked) | 22.9% | 80.7% | 70.7% | 17.1% | — | — | — | 2967 |
| 221-230 | 22.3% | 82.0% | 71.3% | 13.9% | — | — | — | 2899 |
| 231-240 (transfer test) | — | — | — | — | 20.0% | 21.3% | 31.1% | 950 |
| 241-250 | — | — | — | — | 20.8% | 20.5% | 28.4% | 944 |
| 251-260 (all mixed) | 21.5% | 78.9% | 71.7% | 17.4% | 20.2% | 20.4% | 30.7% | 3634 |

**Key findings:**
- Review was impossible to select for 90 epochs due to env-level blocking — not an exploration problem
- Once unblocked, review immediately adopted (~3000-4000/ep) and self-regulated via escalating cost
- Initial accuracy regression from review introduction, followed by recovery
- Transfer test: Equiv at 31% (above random) with stable control usage — previous review-looping trap is gone
- GapDetect/Kinship at random baseline (~20%) — need more training or stronger WM signals
- 7-domain mixed training shows no catastrophic forgetting

**Next steps:**
- Full code review (high priority) to catch similar hidden issues
- Continue mixed 7-domain training
- Discuss optionState redesign: unified context (no content/context separation), inject answer options into context tokens

---

## Session 51 — 2026-10-29 | Incremental training: progressive domain/control introduction

**Tasks accomplished:**
- Continued incremental training from epoch 110 to 210 (10 blocks of 10 epochs)
- Added domains progressively: TokenMath D2 + FactsQA D2 (ep 110) → +Category D2 (ep 141) → +Sequence D2 (ep 161)
- Added review control token at epoch 121 (alongside decompose, optionState, submit)
- Attempted entropy bump (0.15 → 0.25) at ep 201 to encourage review exploration
- Updated `train_incremental.py` with D2 combined reporting and session averages
- Added CLAUDE.md rules: single-domain iteration, domain difficulty ranking, difficulty mix definitions, new-domains-start-at-D1, always confirm before running, always save checkpoints, incremental training workflow
- Identified best environments for review training: Equiv > KinshipReasoning > GapDetection

**Ideas & concepts tested:**
- Progressive domain addition: add one domain at a time, observe transfer and regression
- Transfer learning confirmed: Category hit 63% on first epoch (workflow transfer from FactsQA/TokenMath training)
- FactsQA near ceiling despite domain additions — no catastrophic forgetting
- Review token never selected (0 usage across 90 epochs) — trained controls dominate logits, even 0.25 entropy insufficient
- Entropy alone cannot force exploration of a control with vanishingly small initial logit probability
- New domains should start at D1 (Sequence was introduced at D2, showed poor results ~8%)

**Training results — Incremental training (epochs 111-210):**

| Block | TokenMath D2 | FactsQA D2 | Category D2 | Sequence D2 | Controls |
|-------|:---:|:---:|:---:|:---:|----------|
| 111-120 (os+sub+dec) | 22.8% | 79.8% | — | — | dec=1614 os=3751 sub=2482 |
| 121-130 (+review) | 22.8% | 65.3% | — | — | dec=1614 os=3751 sub=2482 rev=0 |
| 131-140 | 23.7% | 79.8% | — | — | dec=1261 os=3585 sub=2927 rev=0 |
| 141-150 (+Category) | 22.8% | 84.1% | 79.1% | — | dec=2673 os=4749 sub=4487 rev=0 |
| 151-160 | 24.6% | 95.6% | 85.0% | — | dec=2197 os=4784 sub=4820 rev=0 |
| 161-170 (+Sequence) | 23.4% | 88.1% | 84.8% | 8.6% | dec=4691 os=5786 sub=5521 rev=0 |
| 171-180 | 24.0% | 89.0% | 82.1% | 6.8% | dec=4369 os=6340 sub=5290 rev=0 |
| 181-190 | 23.7% | 93.0% | 82.7% | 8.1% | dec=2523 os=7671 sub=5762 rev=0 |
| 191-200 | 24.1% | 88.1% | 80.3% | 8.3% | dec=2840 os=7524 sub=5525 rev=0 |
| 201-210 (ent=0.25) | 24.7% | 93.5% | 91.9% | 10.5% | dec=3395 os=6827 sub=5508 rev=0 |

**Key observations:**
- FactsQA: stable 88-96%, near ceiling
- Category: strong transfer, peaked 91.9% at ep 201-210
- TokenMath: plateaued ~23-25%, needs different approach or more WM signal
- Sequence: stuck at 6-10%, introduced at D2 (should have been D1)
- Review: zero usage across all 90 epochs — requires scaffolding or forced exploration
- Decompose usage trending down, optionState trending up — AN learning more direct workflow

**Next steps:**
- Test GapDetection D1 with review to find environment where review provides clear value signal
- Consider scaffolding review (temporary forced exploration) or dropping decompose temporarily
- Sequence needs D1-only training to build base competency
- Investigate TokenMath plateau — may need WM enrichment or architectural change

---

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
