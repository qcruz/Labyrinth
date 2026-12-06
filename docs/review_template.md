# Evaluation Rubric

Standard review format for all training progress assessments. Sections are ordered by priority — always report in this order.

---

## 1. Head Performance (5 heads)

The AN's heads are the core learning signal. If heads aren't learning, nothing else matters.

| Metric | Source | What It Measures | Good Direction |
|--------|--------|-----------------|----------------|
| Confidence @ correct | `conf_correct` | Confidence when answer is right | Higher (toward 1.0) |
| Confidence @ wrong | `conf_wrong` | Confidence when answer is wrong | Lower (toward 0.0) |
| **Confidence separation** | conf_correct - conf_wrong | Gap between right/wrong confidence | Wider = better calibration |
| Conf verification % | `conf_verification_acc` | % of steps where conf correctly predicted familiarity direction | Higher (toward 1.0) |
| Novelty @ correct | `nov_correct` | Familiarity when right | Higher (more familiar = right) |
| Novelty @ wrong | `nov_wrong` | Familiarity when wrong | Lower |
| Novelty MAE | `nov_mae` | Novelty prediction error vs actual WM familiarity | Lower (toward 0.0) |
| Value MAE | `value_mae` | Value prediction error vs actual GAE returns | Lower (toward 0.0) |
| Value explained var | `value_explained_var` | How much return variance the value head explains | Higher (toward 1.0) |
| Reward pred MAE | `rew_pred_mae` | Reward prediction error at submit | Lower (toward 0.0) |
| Reward pred corr | `rew_pred_corr` | Correlation between predicted and actual rewards | Higher (toward +1.0) |
| Reward @ correct | `rew_correct` | Predicted reward when answer is right | Higher |
| Reward @ wrong | `rew_wrong` | Predicted reward when answer is wrong | Lower |
| Perplexity (conf MAE) | `ppl` | Mean |conf_pred - transition_actual| | Lower (toward 0.0) |

**What to watch for:**
- Confidence separation widening over time = confidence head is calibrating
- Conf verification >60% = confidence head is predictive of state transitions
- Value MAE decreasing = value head is learning to estimate returns
- Reward pred corr >0.3 = reward head tracks actual reward signal
- Nov MAE decreasing = novelty head tracking WM familiarity

**Red flags:**
- conf_correct ~= conf_wrong (no discrimination)
- Value explained var stuck at 0 or negative
- Reward pred corr near 0 or negative after 50+ epochs

---

## 2. Closed-Loop Readiness

Tracks whether the system is approaching self-sufficient operation.

| Metric | Source | What It Measures | Good Direction |
|--------|--------|-----------------|----------------|
| WM growth rate | `wm_growth_rate` | Normalized WM expansion rate (0-1, sigmoid) | >0.5 during learning, 0.5 = flat |
| Mean intrinsic reward | `mean_intrinsic_reward` | What self-generated reward would look like | Positive = heads are consistent with each other |
| Intrinsic blend | `intrinsic_blend` | Current blend ratio (0.0 = all env reward) | Manual — increase when heads are accurate |
| Conf verification % | `conf_verification_acc` | Prerequisite for intrinsic reward accuracy | >70% before considering blend increase |
| Value MAE | `value_mae` | Prerequisite for reducing env reward dependence | Steadily decreasing trend |

**Readiness criteria for sandbox observation:**
- Conf verification >70%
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

Random baselines by option count: 2-opt=50%, 3-opt=33%, 4-opt=25%, 5-opt=20%

---

## 6. Behavioral Metrics

| Metric | Value | Good Direction |
|--------|-------|----------------|
| Steps per round | `behavior.steps_per_round` | Lower = more efficient |
| Buffer hit rate | `behavior.buffer_hit_rate` | Higher = better retrieval |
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

## Review Checklist

- [ ] Head performance: all 5 heads reported with trend direction
- [ ] Closed-loop readiness: all prerequisites assessed
- [ ] Composite scores: PI and avg reported
- [ ] Control usage: full table with ratios and dead control check
- [ ] Per-domain: full table with status for every active domain
- [ ] Period comparison: current vs previous window
- [ ] Anomalies flagged: any head degradation, control collapse, accuracy regression
