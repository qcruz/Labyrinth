# Summertalk project review · 19 December 2026

Session 111 covers the local direct_v1 run through E4265. The question database and example library were read separately around E4270. The [roadmap](../../ROADMAP.md) lists decisions. This documentation release describes the running checkout. The trainer and dashboard changes since e86b51a remain local. Checkpoints, training logs, question data and saved demonstrations are local too.

## Is the model still improving?

The cumulative dashboard score rose from 2.630 at E3365 to 2.980 at E4265. Recent exact accuracy stayed near 4%. A cumulative average rises whenever the new results exceed the earlier average, even if the latest windows are flat. The score spans changes in scoring and sampling. Use equal recent windows to judge the current policy.

| Epochs | Exact answers out of 48,000 | Accuracy | First correct answers | End composite |
|---|---:|---:|---:|---:|
| 3366–3665 | 2,166 | 4.51% | 20 | 2.780 |
| 3666–3965 | 2,017 | 4.20% | 13 | 2.890 |
| 3966–4265 | 1,990 | 4.15% | 19 | 2.980 |

Each row sums exact_matches and n_first_correct in the epoch history. The first-correct counter records the first success in a question's stored history. A second success on a later visit would give stronger evidence of retention. The moving question pool makes these descriptive comparisons. They cannot establish that a particular change caused the trend.

## Where the attempts go

Selected question types from E3966–4265, using the recorded type labels.

| Type | Exact | Attempts | Accuracy |
|---|---:|---:|---:|
| Cloze | 42 | 19,815 | 0.21% |
| Natural-language arithmetic | 535 | 1,725 | 31.01% |
| Single-step arithmetic | 226 | 3,431 | 6.59% |
| Two-step arithmetic | 181 | 1,979 | 9.15% |
| WikiComp | 7 | 1,594 | 0.44% |
| Word problems | 0 | 714 | 0% |

Cloze used 41.3% of attempts and produced 2.1% of successes. Natural-language arithmetic produced 26.9% of successes from 3.6% of attempts. First inspect cloze output lengths, empty or forced submissions and target availability on a frozen copy. Separating these cases will help distinguish a missing answer from a failure to select or submit it.

## TextProd and the starting library

At 683,520 recorded attempts, 14,552 of 25,622 questions were active. Of those, 525 had a success (3.61%). The 11,070 retired questions comprised 8,276 never solved, 2,794 curated and zero retired for mastery. A question meeting the threshold enters a draw. Only retirement for mastery counts as Mastered.

The mean lifetime accuracy across attempted active questions was 0.964%. Recent accuracy averaged 0.915% across 14,384 active questions with history, using up to ten attempts each. On those same questions, the average change was −0.060 percentage points. Training accuracy counts attempts, so frequently sampled questions have greater influence there. The dashboard averages individual question rates equally. The separate difficulty-weighted series remains diagnostic only.

The [starting library](../experience-pretraining.md) held 75 distinct direct prompts, 171 action steps and zero labeled ranking examples. Collection works. The first 12-example pilot did not establish an accuracy benefit. Evaluate the larger library on isolated copies using identical starting weights, paired seeds, a shared unseen panel and equal training budgets. Report exact answers at initialization and after equal numbers of attempts, with empty and forced submissions separately.

## Sandbox and capacity

Across the twelve paired sessions E3975–4250, all 3,840 actions completed with no timeouts. The 1,200 paired observations yielded 14 correct before and 10 after, with one gain and five losses. All twelve updates were applied. These sparse outcomes give no clear evidence of positive transfer. Prompts can recur across panels. Keep this baseline separate from sessions with earned time.

The local [tripwire experiment](../SANDBOX_LEARNING.md) adds an opportunity to earn time without changing reward or value targets. E4250 predates the feature. At E4275 the first live session with the tripwire completed and saved 320 actions, five updates and zero hits. The matched benchmark was 0/100 both before and after. A simulated final-step hit verified the extension. An isolated hit in training would show the phrase was produced. Repeated requests after receiving time and improved use of the extra actions would be stronger evidence.

The graph reached the configured 15,000-node limit in 115 of the last 300 epoch records. At E4265 it held 1,175,673 edges. Check which nodes survive pruning and whether answer loss follows turnover before increasing capacity. Reaching the limit alone does not explain the accuracy trend.

## Decision

Continue the owner's current run. At E4565 compare the next 48,000 attempts with the windows above. Give priority to first successes that recur and accuracy on a fixed panel. If both stay flat, investigate cloze failures before changing sampling or adding intermediate training. Keep the value head, reward policy and Sleepstate unchanged during observation.

The isolated local suite passed 202 tests, including retirement thresholds, rolling windows, checkpoint-budget handling and a forced-submit rejection followed by a voluntary request on step 320. These are implementation checks. Learning benefit remains an empirical question.
