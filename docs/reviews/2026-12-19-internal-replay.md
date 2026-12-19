# Internal observations and sleep reflection

Historical experiment, disconnected from both automatic and manual Sleepstate on 19 December 2026. See [starting examples](../experience-pretraining.md) for the current workflow.

## Dashboard

Sleepstate is the single control. Every training block gathers observations and saves eligible routes. With Sleepstate enabled, automatic reflection runs at the first block boundary after 50 new epochs since the previous reflection. It uses learned selection, prediction correction and the experience library together. Disabling automatic Sleepstate pauses sleep updates while training continues to collect evidence.

Run Sleepstate also performs reflection if new training epochs are available, then restarts the 50-epoch interval. Repeated clicks without further training cannot apply the same reflection twice. The details on Home are collapsed by default. Training history reports the latest reflection on the next recorded epoch.

Existing checkpoints carry forward their tier, epoch counters, ranking examples and policy recipes. The library lives at ~/SummertalkTrials/experience01. Sleep imports the 1,918 training examples among 2,149 sets and leaves the 231 validation examples out of the import. The original questions can overlap online experience. Candidate representations are rebuilt with current graph features. Missing libraries are reported in history. The original frozen library stays unchanged.

## Observation model

Summer stores a typed observation subgraph under wm_state.internal_observations. It keeps internal ranges separate from the output vocabulary and graph packing budget. The direct policy input shape stays compatible with old checkpoints. Each completed TextProd trajectory links its prompt hash, ordered actions, eight strongest pre-action activations, raw signals and fractional memberships in adjacent ranges. Reward and predictions have distinct node names. Association weights accumulate by action. Context-token and action pairs track experienced remaining reward, independent of their predicted value.

Five levels cover each signal. Signed ranges center on zero. Endpoints are ±3.5 for step reward and reward forecasts, ±4 for reward errors and remaining return, ±1 for value, realized rate and value error, and ±0.5 for changes in confidence and value. Confidence and novelty span zero to one. Only range membership saturates. Numeric observations retain their original values.

A realized rate matures after 256 recorded TextProd decisions. It averages the first 64 and first 256 rewards per action including the original action. This is a separate TextProd stream. It does not include sandbox interactions. The graph retains 2,048 recent actions and up to 8,192 context-action pairs. The dashboard shows cumulative range activations and reasons exact answers were accepted or excluded.

## Reflection and safeguards

- Database maintenance retires conflicting text labels. Verification and trimming are manual. The model and sandbox sample active questions. Sleep respects database retirements for older library entries.
- The policy bank stores up to 256 distinct voluntary exact answers whose targets were absent from the prompt. It prefers shorter routes. Each sleep checks up to 64 routes. Local actions including writePivot, probe and decompose run on a disposable graph. Up to two routes that write memory get separate copies per reflection. Recorded Python and generator results require matching inputs. The replay code does not execute those tools. Unsupported effects remain recorded only. A route must reproduce an exact answer before imitation.
- Ranking uses up to 1,024 recent local questions and optional library questions. Sleep selects up to 256. Ranking labels may come from missed questions. They never qualify a failed action sequence for policy imitation.
- Stable prompt hashes separate the guard panel from gradient updates. Each model needs six fitting prompts and two guard prompts. A clipped step survives only when guard loss decreases and top-choice accuracy holds or improves.
- Priorities use experienced return, prediction error, novelty, efficiency, realized rate, value change, action associations, prior successful replays and context credit. A quarter of the training slots are reserved for exploration. The learned selector uses the change in held-out loss after a candidate step as feedback, with no positive credit for rejected updates. This is a separate linear selector for Talk's replay batches. It has no authority to award correctness or change task rewards. Its feedback measures immediate usefulness, not long-term retention.
- Prediction correction stores every eighth pre-action input, capped at 240. It revisits high-error examples with mature labels and keeps a separate recent evaluation window with a 256-action gap. Only the reward and value heads are adjusted. Both validation errors must hold or improve and at least one must improve.

## Verification

The manual trim removed 408 of 25,692 rows, including 324 active rows at application. It retained 32 for 8 × 4 and removed 8 and 46. All 25,284 remaining records and historical counters were verified against the backup. Other unsupported single-label errors can remain.

A frozen E2650 check used the previous eight-epoch trial's 37 exact text answers. Of these, 33 contained the answer in the prompt and one repeated a successful route. All three distinct writePivot routes reproduced. The policy correctly skipped the update for insufficient prompts. The library supplied 247 usable ranking prompts from 256 selected. Guard loss fell from 6.5916 to 6.5770 and the ranking step was accepted. Historical traces lacked the new observation stream, so correction was exercised separately in tests.

On a disposable copy of E2775, manual Sleepstate loaded 1,918 library questions and used 199 library and 36 local prompts. Guard loss fell from 6.7203 to 6.7025. No policy routes or mature correction samples existed yet. The saved checkpoint reloaded at E2775 with its 64 local ranking examples and tier 1 intact. A second reflection was ineligible. The live checkpoint stayed unchanged.

All 189 isolated tests passed. Dashboard JavaScript passed syntax checks. These results establish functionality. Track voluntary exact answers with targets absent, verified routes, calibration and transfer over subsequent epochs to assess learning.

## Periodic database review

Run `python3 scripts/curate_textprod.py --trim-conflicts` to preview removals. Add `--apply` while training is stopped to create a verified database backup and remove the records. The review checks explicit and masked labels. It removes provably wrong integer expressions and all versions of unresolved conflicting text prompts. Database metadata keeps removed IDs and label fingerprints to prevent reimport and reuse by historical replay.

On normal database saves, conflicting text answers for the same normalized prompt are automatically retired and excluded from random retries. This maintenance pass compares labels without trying to decide which answer is correct. Math imports skip blanks with a required suffix, since removing that suffix changes the question.
