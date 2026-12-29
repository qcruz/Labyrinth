# Digit replay at action 18,610

Offline comparison on a fixed copy of the stopped Graph only checkpoint. Each arm used the same 10 previously seen digit prompts in the same order, seed 42, and no dashboard worker. The production checkpoint is unchanged.

## Outcomes

| Scorer | Bytes read / 968 | Mean fraction read per prompt | Early submits | Forced submits | Single digits | Passes |
|---|---:|---:|---:|---:|---:|---:|
| Current | 409 | 51.0% | 8 | 2 | 0 | 0 |
| Overlap only | 511 | 63.2% | 9 | 3 | 1 | 0 |
| Bound only | 968 | 100.0% | 0 | 2 | 0 | 0 |
| Both | 857 | 78.9% | 5 | 2 | 0 | 0 |

A forced submission can also be early. A single digit only passes at full input. The mean weights each question equally.

## Per-question read positions

Each cell gives the bytes read at submission. An asterisk marks a forced submission at the 30-action limit.

| Pool index | Length | Current | Overlap only | Bound only | Both |
|---:|---:|---:|---:|---:|---:|
| 144 | 75 | 29 | 28 | 75* | 75* |
| 111 | 161 | 20 | 45 | 161* | 161* |
| 105 | 50 | 50 | 50* | 50 | 1 |
| 151 | 104 | 44* | 77 | 104 | 104 |
| 121 | 53 | 25 | 40* | 53 | 23 |
| 119 | 48 | 19 | 25 | 48 | 48 |
| 118 | 238 | 78* | 65 | 238 | 237 |
| 112 | 54 | 24 | 47 | 54 | 24 |
| 162 | 136 | 71 | 94 | 136 | 135 |
| 110 | 49 | 49 | 40* | 49 | 49 |

## Method and limits

- Overlap correction divides each incoming control vote among the distinct source ticks it covers. The strongest share per tick survives. Literal chunks cover their contiguous byte positions. Nested associations use the union of their constituent ticks. Simultaneous state and recall events share a tick. This is a conservative approximation of shared information. Inhibition and graph learning rules were unchanged.
- The bound is P / (1 + P) after deterministic scoring and before ordinary exploration. The minimum threshold changes from 2 to 2/3. Each arm rebuilt its adaptive threshold statistics from scratch. Ordinary exploration settings remained in place, so their effective strength and the distribution of learned thresholds change with score scale.
- Each variant starts from the same saved graph. The in-memory graph learns between questions within an arm. The replay enforces the same prompt schedule across arms, bypassing regular review selection. These are short paired probes, not independent training runs.
- Raw incoming support for submit summed across baseline decision checks was 9,735.65. Keeping the strongest share per tick on those same checks gives 3,042.98, a 68.7% reduction. This is a change in evidence before logarithmic compression and inhibition, not a 68.7% change in submission probability.

## Reproduction

Run from the repository root against an identical checkpoint snapshot.

```sh
for mode in base overlap bound both; do
  python3 -B -m scripts.graph_overlap_probe /path/to/snapshot "$mode" --count 10 --seed 42
done
```

Snapshot SHA-256 `06a568e31c0d12b39ce3a11d6d55b48e4dfd2b94fc184c79e29b210eb3bf0781`
