# Graph-only progress review

Start with the checkpoint lineage, score version, action range, active settings and completed sleeps. Distinguish saved defaults from the running configuration. Compare equal windows within a tier or environment. Separate frontier wins, review passes, unique IDs, correct submissions / attempts, early and forced submissions, and choices changed by noise. Include any errors or recoveries.

## Compression before curriculum gains

Compare literal counts before and after sleep, reuse and confirmed outgoing predictions across comparable data volumes. Distinguish scheduled consolidation from forced capacity cuts. A smaller graph alone is insufficient evidence of compression quality. Check whether predictive accuracy holds on fresh examples as retained size stabilizes.

## Sample the saved graph and preview sleep

Run `python3 -m scripts.graph_sleep_review` from the project root. This loads the saved graph into memory without writing it or running training. Record the saved action count separately from the live counters. The default seed is that count. Use `--seed 4179` for reproducible sampling on the same snapshot, and `--nodes 5 --edges 4` to preview alternative rates. Older checkpoints without an independent edge setting use the previous 75% ratio unless overridden.

Trace three random literals, five random associations and up to two additional credited associations. Check activation, recall, connections, outgoing hits and trials, credit and rank (weakest first). Report the mature unused pool, predicted removals, newly dormant dependents and losses of activated, recalled or credited nodes. Separate edges removed with nodes from capacity losses and incremental percentage losses. Inspect a sample of credited cuts for lag and reliability. This is a snapshot estimate. Later observations may change the ranking before sleep.

## Five observations to report every time

For each row give a concrete trace or count, a plausible alternative explanation and the next observation that would distinguish them. Use **unobserved** when the evidence is missing. A dashboard total cannot establish a causal link.

| Question | Look for | Check against |
|---|---|---|
| Generalization | Same requested role, different bytes, positions or wording | Last-byte copying and answer frequency |
| Useful paths | Forecast hits, relative use and survival of links preceding later success | Equally frequent links into failures or review loops |
| Abstraction | Compounds shared across contexts, relation preserved on new pairs | Shared literals, depth alone and reversed roles |
| Learnable novelty | Later improvement on fresh structured examples after exploration | Matched shuffled inputs, repeat exposure and frozen baseline |
| Reusable procedures | Independent ordered controls, correct timing and recovery in a changed setting | Forced actions, noise changes and familiar prompts |

Trace one acquisition through later reuse when possible. Record the control, observed bytes, candidate links or compounds, subsequent forecast, output and outcome after sleep. Mark gaps explicitly. Compare next-byte predictions made before observation separately from task accuracy. Report numerator and denominator, including losses on previously successful examples. Label any hand-built comparison as a probe. End with the strongest finding and smallest useful next check.

[Roadmap](../ROADMAP.md) · [Milestones](../MILESTONES.md) · [Scoring](../README.md#graph-scoring-equation)

---

## Historical evaluation rubric for the encoded trainer

Use complete training blocks from one checkpoint lineage. Record the epoch range, active domains, question format and head target version. For `direction_fingerprint_v1`, the immediate objective is sustainable intrinsic feedback from reliable predictions. Measure the effect of sandbox experience separately from long-term training accuracy.

Run `python3 scripts/review_progress.py` from the repository root for the current TextProd history. Use `--end 100` to reproduce a specific completed boundary in the same run. Read the live log separately for incomplete epochs. Compare the last two complete ten-epoch blocks. Check control usage over 50 epochs. Ten-epoch reporting windows can cross trainer restarts. For a single TextProd domain, use the current cumulative counts when their sum equals that epoch’s action count. Otherwise subtract the preceding epoch, including at a window boundary. Reject negative differences or inconsistent totals. Check the latest logged occurrence of each epoch when an earlier partial run was replayed. Report missing observations as unavailable.

---

## Primary KPI · Sandbox transfer

Lead with **Sandbox transfer**, the mean of post-session accuracy minus pre-session accuracy in percentage points for the last five complete applied sessions. Show the actual sample count while the window fills. Compare against the preceding five applied sessions. Exclude trials and incomplete sessions. Report the latest individual session separately. With 100 matched prompts this equals gains minus losses. Report the latest result, the mean of up to five recent completed sessions, the all-session mean, the number improved and pooled retention (retained successes divided by total initial successes). If there were no initial successes, retention is unavailable.

The cross-checkpoint history in `dashboard/sandbox_transfer.json` includes the E105 pilot and each automatic learning session, even when an epoch repeats in a later run. This local dashboard file contains aggregate results and panel hashes. Raw questions stay local. Incomplete runs are shown separately and excluded from averages. Use `python3 scripts/transfer_kpi.py` to recover from saved trials and archived comparison logs when the trainer is idle. A single positive result is preliminary evidence. Review repeated gains together with retention.

## Sandbox autonomy review

Run `python3 -m scripts.sandbox_progress` on the desktop. Record the epoch ranges and any gaps. Check network outcomes, opened passages, comparison prompts and delayed exact recall separately. See [Session 107](reviews/S107-training-pipeline.md).

Alongside paired transfer, follow the [capability protocol](SANDBOX_LEARNING.md#what-counts-as-progress). Compare five complete applied sessions with the [baseline](reviews/E3275-autonomy.md) and the preceding comparable window. Separate voluntary actions, scheduled arrivals, substitutions and forced submissions. Show eligible attempts, successes per 100 sandbox actions, retry outcomes and missing observations for each activity. Record one success and one failure trace when available. Check later retention and any intervening exposure. Identify the earliest failing skill before proposing a change.

## 1. Head Performance (5 heads)

The AN's heads are the core learning signal. If heads aren't learning, nothing else matters.

| Metric | Source | What It Measures | Good Direction |
|--------|--------|-----------------|----------------|
| Confidence by outcome | `conf_correct`, `conf_wrong` | Predicted familiarity direction on correct and incorrect submissions | Report both counts and their difference only when both exist |
| Confidence verification | `conf_verification_acc` | Predicted vs observed increase in familiarity. Ties count as no increase | Above 70% and above `conf_baseline` |
| Direction balance | `conf_up_rate`, `conf_actual_up_rate` | Predicted and observed shares of increases | Check for constant predictions |
| Novelty by outcome | `nov_correct`, `nov_wrong` | Predicted magnitude of activation change | Descriptive, no required ordering |
| Novelty MAE | `nov_mae` | Error against sigmoid(L1 change in activation summary − 2) | Lower |
| Value MAE | `value_mae` | Error against the mean of the next 64- and 256-action net reward rates, including the current action | Lower (toward 0.0) |
| Value explained var | `value_explained_var` | Explained variance of matured forward rates | Higher (toward 1.0) |
| Reward MAE | `step_reward_mae`, `nonterminal_reward_mae`, top-level `reward_mae` | Immediate error across all actions, nonterminal actions and submits respectively | Lower (toward 0.0) |
| Reward pred corr | top-level `reward_corr` | Correlation with the immediate submit outcome. Report class counts and omit undefined correlations | Higher (toward +1.0) |
| Reward @ correct | `rew_correct` | Predicted reward when answer is right | Higher |
| Reward @ wrong | `rew_wrong` | Predicted reward when answer is wrong | Lower |
| Confidence MAE | `perplexity` (legacy field name) | Error against sigmoid(10 × change in familiarity) | Lower |

Compare `rate_model_mae` with `rate_baseline_mae` on `value_baseline_samples` matched targets. The baseline uses the previous 256 actions. Overlapping targets are dependent. Compare confidence and novelty MSE with their context-only versions on the same transitions. A correlation measured entirely on misses cannot establish reward discrimination on successes. Review policy behavior in sections 4 and 6. Confirm both dedicated heads update and their optimizer steps survive a restart.

## 2. Closed-Loop Readiness

Tracks whether the system is approaching self-sufficient operation.

| Metric | Source | What It Measures | Good Direction |
|--------|--------|-----------------|----------------|
| WM growth rate | `wm_growth_rate` | Normalized WM expansion rate (0-1, sigmoid) | >0.5 during learning, 0.5 = flat |
| Mean intrinsic reward | `mean_intrinsic_reward` | What self-generated reward would look like | Report mean and number of positive epochs |
| Intrinsic blend | `intrinsic_blend` | Current blend ratio (0.0 = all env reward) | Manual — increase when heads are accurate |
| Conf verification % | `conf_verification_acc` | Prerequisite for intrinsic reward accuracy | >70% before considering blend increase |
| Value MAE | `value_mae` | Prerequisite for reducing env reward dependence | Steadily decreasing trend |

**Readiness checks before considering an increase in intrinsic blend**

Observation can run at zero blend. Intrinsic reward uses confidence agreement with actual familiarity change plus growth. Novelty, reward and value are monitored separately.
- Conf verification >70% and above the majority-direction baseline
- Value MAE declining over 20+ epochs and matched rate error below baseline in both completed blocks
- Reward pred corr >0.3
- Mean intrinsic reward consistently positive
- WM growth rate >0.5 (still learning)

---

## 3. Composite Scores

Overall system capability.

| Metric | Computation | What It Measures |
|--------|-------------|-----------------|
| **Avg composite** | mean(all domain accuracies) | Overall task performance |
| **PI (Progress Index)** | avg distance from random across all domains | Learned capability above chance |
| **MSI** | Full benchmark sweep (greedy) | Official multi-domain score |
| **CLS** | Same AN at 4 WM levels | Continual learning benefit |

**Per-domain breakdown (always include):**

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|

Status values: OK (above random), Marginal (+1-3pp), Stalled (at random 10+ eps), Dead (below random 10+ eps), Climbing (clear upward trend), Just escalated

---

## 4. Control Token Usage

Workflow health — what the AN is actually doing.

**Per-control table (always include):**

| Control | Count | % | Category |
|---------|-------|---|----------|
| (sorted by count, highest first) | | | Workflow/Query/Buffer/Activation/Signal/Combo |

**Key ratios:**

| Ratio | Computation | Healthy Range |
|-------|-------------|---------------|
| optionState / submit | Draft saves per explicit submit, including unsuccessful requests | Descriptive since environment options preload |
| (query_* + decompose + rephrase) / submit | Exploration per round | >0.3 |
| Total controls / explicit submit | Excludes forced outcomes from denominator | Compare with actual steps per round |
| Dead controls (<0.1% over 50ep) | Shelve candidates | Report any |

**Top 5 combo sequences** (control chains before submit):

| Sequence | Count | % of submits |
|----------|-------|-------------|

---

## 5. Per-Domain Accuracy

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|

From E3266, break out recognition and generation by modality and question type. Report exact label hits separately from rendered matches. Separate copy, repeat and reverse tasks from lines and tones. Exclude generation from textual answer swapping. Keep these questions in the primary matched comparison.

For text answers, TextProd checks for a complete case-insensitive token or contiguous answer phrase in the selected output. Report exact matches separately. Extra characters cost reward. Report attempts, correct answers, first successes, empty submissions and forced submissions. Exclude TextProd from chance-based PI and escalation. Report optionState usage only where enabled. No chance baseline applies.

Multiple-choice baselines by option count: 2-opt=50%, 3-opt=33%, 4-opt=25%, 5-opt=20%

---

## 6. Behavioral Metrics

| Metric | Value | Good Direction |
|--------|-------|----------------|
| Steps per round | `behavior.steps_per_round` | Check empty submissions before interpreting shorter rounds as efficient |
| Buffer hit rate | `behavior.buffer_hit_rate` | Fraction with nonempty output, regardless of correctness |
| Control diversity | `behavior.control_diversity` | Stable (not collapsing to 1-2 controls) |

---

## 7. WM State

| Metric | Value | Notes |
|--------|-------|-------|
| Live nodes | | Compare with gross creations and removals. Include whole tokens, controls and learned chunks |
| Edges | | May fluctuate with sleepstate |
| Growth rate | | >0.5 = actively growing |
| Epoch time (s) | | Compare at matched action counts and domain mix |
| Bytes per selected symbol | | Use `byte_shutter.epoch_bytes_per_symbol` for the epoch. The unprefixed field is cumulative |
| Gross turnover | | Report `new_nodes`, `removed_nodes` and `nodes_per_mb` per million input bytes. Annotate initial registration and sleepstate |
| Chunk reuse | | Compare `chunks` with cumulative `promotions` and inspect subsequent use |
| Memory | | Track serialized size, edge count and peak resident memory separately from symbol reduction |

Record the node ceiling and the shutter marker in the saved graph. Compare complete blocks because promotion occurs before a new block. Raw node IDs can change after compaction. Use labels to compare retained links. The baseline for the byte experiment is its own epoch zero.

---

## 8. Period Comparison

Compare two epoch windows (e.g., last 10 vs previous 10, or early vs late within a difficulty level):

| Metric | Period A | Period B | Direction |
|--------|----------|----------|-----------|
| Avg accuracy | | | |
| Confidence separation | | | |
| Conf verification % | | | |
| Value MAE | | | |
| Reward pred corr | | | |
| Steps per round | | | |
| WM growth rate | | | |

---

### Matched sandbox comparison

At each 25-epoch milestone, use one trained model copy and one session-specific benchmark. Read `logs/sandbox_comparisons.jsonl` and check the protocol. The original E50 and E100 rows are frozen 32-question observations. Keep those separate from `reward_head_online_v1`.

1. Draw 100 distinct active TextProd questions uniformly without replacement. Keep the same IDs, prompts, answers and order until both passes finish. Record the panel hash. Score greedily on an evaluation copy without database writes or parameter updates.
2. Run one sampled sandbox session on the working model. The world model can absorb content. The chosen action’s predicted reward drives policy learning and the forward reward-rate targets. The predictor learns against observed sandbox costs plus the measured intrinsic signal. No benchmark labels enter these updates.
3. Apply updates after each 64 actions and at session end. For the planned 320 actions, expect five updates and 65 mature value targets. Report actual counts and flag timeouts. The scoring network and TextGen remain fixed.
4. Re-evaluate the same 100 questions greedily under matching evaluation conditions. Report before and after correct and exact counts, percentage-point change, gained and lost IDs, retention, absorption count, reward error and mature value samples. Check `learning_mode` and `applied`. Separate older copy-only trials from continual sessions. Confirm the checkpoint save after the applied-session log. Compare successful, capped and empty absorbs, voluntary exits, forced submissions, and page outcomes. Track subsequent pre-session accuracy and retention on repeated panels independently.

The automatic dashboard snapshot reuses the learning trace. Manual observation sessions have no paired score. A single increase is preliminary evidence of transfer. Repeat on fresh samples and check retention. Active database questions can have prior training exposure. A separate held-out evaluation is needed for a generalization claim.

## Review Checklist

- [ ] Head performance: all 5 heads reported with trend direction
- [ ] Closed-loop readiness: all prerequisites assessed
- [ ] Composite scores: PI and avg reported
- [ ] Control usage: full table with ratios and dead control check
- [ ] Per-domain: full table with status for every active domain
- [ ] Period comparison: current vs previous window
- [ ] Anomalies flagged: any head degradation, control collapse, accuracy regression

## Reproduce the short compression comparison

Run `python3 -m scripts.graph_compression_review --seed 1019 --count 3` against the same saved graph and question pool for each code version. One sleep precedes alternating previously seen and unseen pool indices. The probe uses the Byte instruction and 45–85 byte frames. Frame boundaries clear transient activity. Learning continues in memory without control actions or saves. Compare correct bytes divided by total trials in each group, elapsed replay time and graph sizes. This measures prediction during reading. Evaluate control timing and submissions separately.
