# Evaluation Rubric

Use complete training blocks from one checkpoint lineage. Record the epoch range, active domains, question format and head target version. For `direction_fingerprint_v1`, the immediate objective is sustainable intrinsic feedback from reliable predictions. Measure the effect of sandbox experience separately from long-term training accuracy.

Compare the last two complete ten-epoch blocks. Check control usage over 50 epochs. Control counts accumulate within a block, so use counter differences or the individual epoch log. Report missing observations as unavailable.

---

## 1. Head Performance (5 heads)

The AN's heads are the core learning signal. If heads aren't learning, nothing else matters.

| Metric | Source | What It Measures | Good Direction |
|--------|--------|-----------------|----------------|
| Confidence by outcome | `conf_correct`, `conf_wrong` | Predicted familiarity direction on correct and incorrect submissions | Report both counts and their difference only when both exist |
| Confidence verification | `conf_verification_acc` | Predicted vs observed increase in familiarity. Ties count as no increase | Above 70% and above `conf_baseline` |
| Direction balance | `conf_up_rate`, `conf_actual_up_rate` | Predicted and observed shares of increases | Check for constant predictions |
| Novelty by outcome | `nov_correct`, `nov_wrong` | Predicted magnitude of activation change | Descriptive, no required ordering |
| Novelty MAE | `nov_mae` | Error against sigmoid(L1 change in activation summary − 2) | Lower |
| Value MAE | `value_mae` | Value prediction error vs actual GAE returns | Lower (toward 0.0) |
| Value explained var | `value_explained_var` | How much return variance the value head explains | Higher (toward 1.0) |
| Reward pred MAE | `rew_pred_mae` | Error against redistributed submit reward | Lower (toward 0.0) |
| Reward pred corr | `rew_pred_corr` | Correlation with redistributed submit reward. Report class counts and omit undefined correlations | Higher (toward +1.0) |
| Reward @ correct | `rew_correct` | Predicted reward when answer is right | Higher |
| Reward @ wrong | `rew_wrong` | Predicted reward when answer is wrong | Lower |
| Confidence MAE | `perplexity` (legacy field name) | Error against sigmoid(10 × change in familiarity) | Lower |

Compare value MAE and explained variance against the same value return, including the growth bonus. A correlation measured entirely on misses cannot establish reward discrimination on successes. Review policy behavior in sections 4 and 6. Confirm both dedicated heads update and their optimizer steps survive a restart.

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
- Value MAE on decreasing trend for 20+ epochs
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
| optionState / submit | Should be ~1.0 | 0.7 - 1.3 |
| (query_* + decompose + rephrase) / submit | Exploration per round | >0.3 |
| Total controls / submit | Steps per round | 2-5 |
| Dead controls (<0.1% over 50ep) | Shelve candidates | Report any |

**Top 5 combo sequences** (control chains before submit):

| Sequence | Count | % of submits |
|----------|-------|-------------|

---

## 5. Per-Domain Accuracy

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|

TextProd uses exact case-insensitive next-token production. A longer output containing the answer is incorrect. Report attempts, correct answers, first successes, empty submissions and forced submissions. Exclude TextProd from chance-based PI and escalation. Mark optionState ratios and random baselines unavailable.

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
| Nodes | | Additive growth expected |
| Edges | | May fluctuate with sleepstate |
| Growth rate | | >0.5 = actively growing |
| Epoch time (s) | | Scales with WM size |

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

At positive multiples of 50 epochs, the next training block evaluates greedy and sampled sandbox sessions on separate graph copies. Read `logs/sandbox_comparisons.jsonl`. Each row compares greedy TextProd performance on up to 32 matching prompts with and without sandbox exposure. No optimizer step occurs. The training graph stays isolated.

Report panel IDs or overlap, pre/post accuracy, change in percentage points, gains, losses, retention among earlier successes, new vocabulary matches, buffer coverage, mean intrinsic reward and prediction errors for each mode. A missing panel or no earlier successes makes the relevant metric unavailable. The panel comes from active questions and is not a held-out generalization test. Repeat comparisons before attributing a trend to sandbox experience.

## Review Checklist

- [ ] Head performance: all 5 heads reported with trend direction
- [ ] Closed-loop readiness: all prerequisites assessed
- [ ] Composite scores: PI and avg reported
- [ ] Control usage: full table with ratios and dead control check
- [ ] Per-domain: full table with status for every active domain
- [ ] Period comparison: current vs previous window
- [ ] Anomalies flagged: any head degradation, control collapse, accuracy regression
