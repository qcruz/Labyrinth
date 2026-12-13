# Reward calibration and activation controls

13 December 2026 · Session 98 · Summertalk

## Live training

Each window includes 16,000 TextProd attempts. The price per non-whitespace character beyond the target length rose from 0.002 to 0.005 at E2281. Ten excess characters now cost 0.05 even on a miss. The precision bonus stayed fixed.

| Epochs | Correct | Exact count | Mean characters | Steps | Empty | Forced |
|---|---:|---:|---:|---:|---:|---:|
| 2181–2280 | 8.74% | 1 | 60.88 | 5.10 | 5.61% | 5.85% |
| 2281–2380 | 8.33% | 0 | 49.01 | 4.28 | 8.71% | 4.58% |
| 2461–2560 | 8.41% | 2 | 41.46 | 4.81 | 10.47% | 9.56% |

Outputs shortened by 32% between the first and last windows. Empty submissions nearly doubled. The model kept learning during these windows, so the comparison cannot isolate the effect of the price. Hold the price steady and track abstention alongside precision.

| Epochs | Reward correlation | Step reward MAE | Value MAE | Confidence accuracy | Novelty MAE |
|---|---:|---:|---:|---:|---:|
| 2181–2280 | .116 | .208 | .0413 | 63.86% | .0203 |
| 2281–2380 | .143 | .234 | .0427 | 66.02% | .0240 |
| 2461–2560 | .099 | .213 | .0381 | 64.50% | .0238 |

Immediate reward prediction remains weak. The value head estimates longer-run reward per action. Rolling sums now compute the 64 and 256 action windows. No additional hand-coded inputs were added. A trial rewarding novelty prediction improvement scored 13/100 before and after sandbox exposure on seed 198. Keep that measure diagnostic only.

## Sandbox transfer

Each trial started from a copy of E2265, tested 100 questions, ran 320 sandbox actions with five updates and repeated the same panel. Local conversation was offline. The audit found 12 mislabeled actions on seed 198 and zero after correcting forced submissions.

The dashboard retains raw transfer as the primary KPI. **Gain over swapped answers** measures the change in the gap between the actual hit rate and the mean hit rate against different answers from other rows of the same question type, target character length and scoring mode. Only rows with alternatives count. Media require exact matches. This tests whether longer outputs also hit unrelated answers. **Output characters** counts non-whitespace characters across the full panel.

| Seed | Learning rate | Correct before → after | Adjusted change (pp) | Mean characters before → after |
|---|---:|---:|---:|---:|
| 198 | .0005 | 13 → 12 | −1.49 | 76 → 142 |
| 198 | .0001 | 13 → 12 | −0.75 | 76 → 126 |
| 199 | .0005 | 11 → 18 | −2.49 | 89 → 316 |
| 199 | .0001 | 11 → 14 | +1.28 | 89 → 146 |
| 200 | .0005 | 11 → 11 | −0.44 | 87 → 88 |
| 200 | .0001 | 11 → 14 | −1.37 | 87 → 127 |

Only one trial improved the adjusted score. Keep the current learning rate and check five automatic sessions before drawing conclusions. Earlier sessions lack the new diagnostic.

## Activation coverage

Direct packing retained 16,875 of 24,266 active node observations and 16,288 of 482,714 link observations. Reserving six link slots for wider coverage represented 51% more distinct endpoints but scored 11/100 versus 12/100 after three short updates. Keep the existing ranking.

The isolated handler audit exercised 30 controls on 20 inputs each, including controls outside the current policy. All 503 activation changes were visible in packed input. Visibility alone cannot establish that the policy uses them well. A future experiment could compare draft rewind with activation restoration. No new control was enabled.

Pair and triple sampling now selects combination indices without constructing the full candidate list. Regression tests check sampled order and random state across 117 cases and exercise a 10,000-item input.

| Control | Activation changes out of 20 | Visible changes |
|---|---:|---:|
| `retrieve` | 20 | 20 |
| `query_direct` | 12 | 12 |
| `query_compare` | 12 | 12 |
| `query_sequence` | 7 | 7 |
| `query_forward` | 15 | 15 |
| `query_backward` | 15 | 15 |
| `decompose` | 7 | 7 |
| `rephrase` | 2 | 2 |
| `focus` | 19 | 19 |
| `suppress` | 20 | 20 |
| `boost` | 20 | 20 |
| `dampen` | 20 | 20 |
| `scatter` | 20 | 20 |
| `sharpen` | 20 | 20 |
| `normalize` | 20 | 20 |
| `gate` | 20 | 20 |
| `isolate` | 20 | 20 |
| `query_edge` | 20 | 20 |
| `amplify` | 20 | 20 |
| `contrast` | 20 | 20 |
| `sweep` | 20 | 20 |
| `probe` | 6 | 6 |
| `converge` | 20 | 20 |
| `equilibrate` | 20 | 20 |
| `spread` | 20 | 20 |
| `bridge` | 8 | 8 |
| `cluster` | 20 | 20 |
| `sortByEdge` | 20 | 20 |
| `consensus` | 20 | 20 |
| `histogram` | 20 | 20 |
