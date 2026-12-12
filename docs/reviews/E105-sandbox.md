# E105 · Online sandbox learning trial

**5/100 before → 3/100 after** (-2 percentage points). Gained 0 correct answers and lost 2. Retained 60% of previous successes. Both lost answers still had nonempty output and all their target words remained in the vocabulary. One trial gives a preliminary observation. More sessions are needed to estimate a repeatable effect.

## Test design

A copy of the epoch 105 checkpoint completed the initial evaluation. The sandbox started from the same saved parameters and world model. One session allowed absorption and online weight updates. The retest used the resulting graph and weights. Both evaluations used greedy actions with seed 105 and the same 100 randomly drawn, distinct active TextProd items in the same order. The prompts were drawn once, and the answer keys were only used for grading. These questions may have appeared in prior training.

Panel SHA-256 `165f094abd87229deb9ff0284ab2549ba05cc2b6bead4df3aa36030eb3373467`. The ordered prompts, paired results and step trace stay local under `logs/sandbox_trials/epoch105-165f094abd87`. This trial did not modify the live model, training history or database counters.

| Measure | Before | After |
|---|---:|---:|
| Correct | 5 | 3 |
| Exact answers | 0 | 0 |
| Nonempty output | 100 | 95 |
| All answer words in vocabulary | 79 | 79 |

## Learning during the session

The model took 320 sampled actions and recorded 1 absorption events. It updated the policy and prediction heads five times, at intervals of 64 actions. The value head received 65 mature forward targets. The scoring network and TextGen stayed fixed. The sandbox used fresh Adam optimizers on the working copy.

The reward head forecast drove policy and value. The separate calibration target combined measured sandbox costs and intrinsic feedback from familiarity direction and local graph growth. Each group below covers different actions, so a change in error can reflect a changed action mix.

| Actions | Mean generated reward | Mean measured feedback | Mean absolute error |
|---|---:|---:|---:|
| 1–64 | -0.2204 | -0.0085 | 0.2194 |
| 65–128 | -0.0514 | -0.0095 | 0.1011 |
| 129–192 | -0.0219 | -0.0072 | 0.1029 |
| 193–256 | +0.0211 | -0.0079 | 0.1040 |
| 257–320 | +0.0563 | -0.0077 | 0.1414 |

The mean generated reward was -0.04324 per action. Mean measured feedback was -0.00817. The sign differed during the last two groups. Check whether that gap recurs on another random panel and whether any gains survive later sessions.

[Review protocol](../review_template.md#matched-sandbox-comparison) · [Roadmap](../../ROADMAP.md)
