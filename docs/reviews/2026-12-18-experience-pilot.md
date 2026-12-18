# AN experience pilot · 18 December 2026

## Decision

Keep experimental weights separate. A short offline curriculum taught the current policy architecture to retrieve adjacent tokens. General text generation remains unresolved. The offline training times exclude collection, model loading and final rollout tests. No matched online time-to-accuracy baseline was measured.

## Retrieval

The source is a local frozen copy of epoch 5,115. Across 517 indexed prompts, 500 passed verification. Each answer was absent from the two-word prompt. The two accepted paths staged the anchor with writeText, called query_forward or query_backward, then used writeTop and submit. Removing individual actions or reversing direction failed. The library contains 2,000 demonstrated actions. Training used 440 prompts and validation used 60, grouped by anchor. A separate test sampled 200 additional anchors before checking whether the learned procedure could solve them.

| Initialization and training | Offline policy fitting | Exact on fresh 200 | Matches on separate 99 text questions | Exact on 99 |
|---|---:|---:|---:|---:|
| Source policy | — | 0 | 9 | 0 |
| Fresh, 12 passes | 11.37 s | 199 | untested | untested |
| Source, 6 passes | 4.84 s | 196 | 3 | 2 |
| Source, 6 passes with retention | 6.57 s | 168 | 16 | 0 |

Retention used 812 unrelated packed training states with the source policy as teacher and excluded the comparison panel. A text match includes any answer containing the target as a contiguous sequence. The text panel came from the epoch 4,660 review, excluding one non-text item. The 200 lookup prompts used one template per direction, the same graph and unseen anchor tokens relative to this curriculum. The pre-existing graph contains the answer associations. This measures a simple learned lookup procedure. The bounded evaluator marks unsupported actions and non-submission by six steps as incomplete. All results are from a single seed.

The original policy produced 78 broad matches and zero exact answers on those 200 lookups. One of the 200 scratch-policy attempts chose an extra query. The ranking network trained separately on retrieval examples reached 36/57 correct, compared with 33/57 from picking the most activated candidate. Scoring performance on listed alternatives is distinct from producing a free answer.

## Navigation issue

The fallback in ControlEnv._navigate compares numeric activation IDs against a set of control names. In a test without a staged anchor, navigation selected a control-associated sequence. The demonstrations explicitly stage the anchor. Correct the type mismatch in an isolated branch and regenerate demonstrations to see whether writeText remains necessary. The active environment was left unchanged.

## Local artifacts

The trial root is ~/SummertalkTrials. The frozen source and text library are in experience01, the verified retrieval data in retrieval03, and the fresh, source-initialized and retention models in lookup-AN, lookup-warm and lookup-mixed. The earlier pilot01, text1000, retrieval01 and retrieval02 directories are exploratory runs. See [the workflow](../experience-pretraining.md) for collection, training and evaluation commands.

## Text production and scoring

From 2,537 historically successful prompts attempted, 1,000 replays matched under the environment rule. All 28 exact matches copied an answer present in the prompt using writeTop and submit. The other 972 matches had extra output. These records are useful for diagnosing the reward signal but do not establish productive problem solving. The explicit retrieval curriculum was collected separately.

The 2,149 candidate sets come from labeled database alternatives. Six passes over 1,918 training examples took 0.92 seconds per model, excluding loading and collection. On 231 held-out prompt groups with usable choices, a fresh scoring AN moved from 56 to 131 correct (56.7%), and the epoch 5,115 scorer moved from 49 to 120 (51.9%). Maximum candidate activation got 98 (42.4%). Weights and metrics are in text-final and text-warm. The question pool was selected for historical successes. Broader validation on independently generated drafts is still needed.
