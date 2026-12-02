# Training Review & Analysis Template

Use this template for periodic training progress reviews. Always refer to **composite scores (PI)** and **KPIs** — raw accuracy alone is misleading due to difficulty escalation resets.

---

## 1. Composite Score & KPIs

**Start here. These are the ground truth indicators.**

| KPI | Description | How to Read |
|-----|-------------|-------------|
| **PI (Progress Index)** | Avg distance from random across all domains. D4+ = 100%. | Primary progress metric. Sustained 100.0 = model is consistently above random at every active difficulty. |
| **Difficulty Level** | Current difficulty tier (D1-D19) | Higher = harder questions. Escalation = progress, not regression. |
| **Running Average** | EMA (alpha=0.3) of epoch accuracy at current difficulty | Resets to 0 on escalation. Compare within same difficulty level only. |
| **Epoch Accuracy** | Single-epoch accuracy | Noisy. Use running average for trends, epoch accuracy for variance. |
| **Reward MAE** | Value head prediction error | Lower = value head better calibrated. Should decrease over time within a difficulty level. |
| **Reward Correlation** | Correlation between predicted and actual rewards | Higher = value head tracking reward signal. Target >0.5. |
| **Perplexity** | TextGen perplexity on generated text | Lower = better text generation quality. |

**Key rule:** When accuracy drops, check if a difficulty escalation just occurred. If yes, the drop is expected — refer to PI for the real picture.

---

## 2. Escalation Timeline

Track when the model graduated to each difficulty level and what running average it achieved before escalating.

| Transition | Epoch | Avg Before | Episodes at Level | Threshold |
|------------|-------|-----------|-------------------|-----------|
| D(N) -> D(N+1) | | | | random + 10pp |

**Escalation rules:**
- Threshold: `random_baseline + 10pp` (D4+ with 5 options: 20% + 10% = 30%)
- Minimum episodes: 10
- Running average resets to 0.0 on escalation
- PI should remain stable or increase through escalations

**What to watch for:**
- Healthy: Consistent 30-35% before each escalation, 10+ episodes at each level
- Concern: Escalating with barely-met threshold (<31%), or taking 50+ epochs at one level

---

## 3. Control Token Usage

**Workflow health indicator.** The AN should use a productive workflow (optionState -> submit with exploration controls mixed in).

| Control | Count | % | Role |
|---------|-------|---|------|
| submit | | | Round completion (forced at round cap) |
| optionState | | | Answer viewing — must stay near submit count |
| retrieve/query_* | | | WM exploration |
| generate/writeText | | | Text generation |
| absorb | | | WM learning |
| others | | | Context manipulation |

**Key ratios to monitor:**
- `optionState / submit` — should be close to 1.0. Below 0.7 = model skipping answer viewing.
- `(retrieve + query_*) / submit` — exploration ratio. Higher = more WM usage per round.
- Total controls / submit — average steps per round. Higher = more deliberation.

**What to watch for:**
- Healthy: optionState ~= submit, diverse exploration controls
- Concern: optionState << submit (submitting blind), single control dominating >50%

---

## 4. Head Alignment

**Are the AN's internal heads providing useful signal?**

| Head | Metric | Healthy Signal |
|------|--------|---------------|
| **Confidence** | `conf_correct` vs `conf_wrong` | Correct > Wrong (head distinguishes right from wrong answers) |
| **Novelty** | `nov_correct` vs `nov_wrong` | Should diverge — novel items scored differently from familiar |
| **Reward prediction** | `rew_correct` vs `rew_wrong` | Correct > 0, Wrong < 0 (predicts reward direction) |
| **Value explained variance** | `value_explained_var` | > 0 means value head explains some reward variance. 0 or negative = not useful yet. |

**Trend analysis:** Compare early-in-difficulty vs late-in-difficulty. Heads should improve as the model trains longer at a fixed difficulty.

**What to watch for:**
- Healthy: conf_correct > conf_wrong gap widening, rew_correct positive, value EV > 0
- Concern: conf_correct ~= conf_wrong (confidence head not discriminating), value EV stuck at 0

---

## 5. Question Type Performance

**Where is the model strong and weak across question categories?**

| Category | Attempts | Accuracy | vs Random (20%) | Trend |
|----------|----------|----------|-----------------|-------|
| (by volume, top types first) | | | | |

**Groupings to track:**
- **Arithmetic** (single_step, two_step, three_step, basic): Core math capability
- **Word problems** (word_problem, nl_arithmetic): Natural language understanding
- **Advanced math** (solve_x, fraction, exponent, percentage, equivalence, identity): Symbolic reasoning
- **Logic** (logic_*): Deductive reasoning
- **Physics** (physics_*): Applied math + domain knowledge

**What to watch for:**
- Healthy: Most categories at or above random (20%), top categories >30%
- Concern: Any high-volume category below random, physics/logic categories at 0%

---

## 6. WM State

| Metric | Value | Notes |
|--------|-------|-------|
| Nodes | | Should grow steadily (additive only) |
| Edges | | May fluctuate with sleepstate/decay |
| Nodes/epoch growth | | Healthy: 20-50 new nodes/epoch |

**What to watch for:**
- Edge count dropping significantly = aggressive decay or sleepstate pruning
- Edge count exploding = edge splitting running away
- Node growth stalling = environment not introducing new tokens

---

## 7. Training Efficiency

| Metric | Value |
|--------|-------|
| Epoch time (seconds) | |
| Steps per round (total controls / submit) | |
| Episodes per difficulty level before escalation | |

---

## 8. Period Comparison

Compare two windows (e.g., early D10 vs recent D10, or last 10 epochs vs previous 10):

| Metric | Period A | Period B | Direction |
|--------|----------|----------|-----------|
| Epoch accuracy | | | |
| Running average | | | |
| Reward MAE | | | |
| Reward Corr | | | |
| Perplexity | | | |
| Conf gap (correct - wrong) | | | |
| optionState/submit ratio | | | |

---

## Review Checklist

Before concluding any review:

- [ ] Checked PI / composite score (not just raw accuracy)
- [ ] Identified any recent escalations that explain accuracy resets
- [ ] Verified optionState usage is healthy (ratio to submit)
- [ ] Checked head alignment trends (especially confidence gap)
- [ ] Reviewed question type breakdown for weak spots
- [ ] Compared current period to previous period for directional trends
- [ ] Noted WM growth trajectory
- [ ] Flagged any anomalies (crashes, control token shifts, head degradation)

---

## Example Review Summary

```
Epoch 235 | D10 | PI: 100.0 | RunAvg: 30.4%

COMPOSITE: PI stable at 100.0 since D4 (epoch 51). Model at D10, 10th
difficulty level reached in 181 epochs.

PERFORMANCE: D10 running avg 27.4%, climbing from 12.8% (early D10).
Epoch accuracy averaging 29% over last 10 epochs. Approaching 30%
escalation threshold for D11.

CONTROLS: optionState/submit ratio = 0.96 (healthy). 24 control tokens
active with good distribution. No single non-core control above 5%.

HEADS: Confidence gap minimal (0.305 vs 0.304) — not yet discriminating.
Novelty slightly higher for correct (0.83 vs 0.79). Reward head directionally
correct (+0.07 vs -0.02). Value EV at 0.0 — value head not yet useful.

QUESTIONS: 28 question types active. Top performers: logic_chain (57%),
physics_ohm (48%), logic_conditional (47%). Weak spots: physics_work (0%),
physics_density (9%), logic_ordering (18%).

WM: 13,693 nodes / 108K edges. Steady growth ~50 nodes/epoch.

TREND: D10 accuracy doubled from early period (16.9% -> 29.4%). Reward
MAE slightly worse (0.30 -> 0.38) — expected at harder difficulty.
```
