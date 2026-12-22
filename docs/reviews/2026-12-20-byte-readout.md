# Byte prediction audit · 20 December 2026

Frozen copies of the same run at E121, E150 and E880. No live training changes. At E880 the live self-test ledger showed zero hits in 1,133 tests across sources. The offline study below uses text only.

## Does the graph contain usable next-byte information?

| Epoch | Transformer hits / 400 | Median rank of target | Graph hits / 400 | Graph hits / 5,000 |
|---|---:|---:|---:|---:|
| 121 | 0 | 119 | 225 | 2,822 |
| 150 | 3 | 65 | 231 | 2,863 |
| 880 | 0 | 233 | 228 | 2,939 |

The transformer used the existing persistent prefix reader. The graph diagnostic used stored directed shutter counts to recover continuations across adjacent chunks and inside the destination chunk. It selected the most frequent continuation of the longest available suffix up to eight bytes with at least three observations. Ties favor the lowest byte. Missing predictions count as misses. On E880 the 5,000-position results for suffix lengths capped at 1, 2, 3, 4 and 8 were 1,490, 1,949, 2,472, 2,818 and 2,939 hits. Always guessing a space scored 1,019. There were 1,994 hits on 3,981 non-space targets.

The graph encoder in src/world_model/direct_pack.py includes five edge fields per direction. It omits the shutter adjacency count at index 7. At E880 the last byte's node appeared in the correct candidate's neighborhood on 334/400 positions, but only four positions had a positive single-byte to single-byte shutter count for that pair. Many transitions live in merged chunks. Ranking by the packed incoming edge weight scored 6/400. Rotating the eight-byte graph guesses by one sample reduced hits from 228 to 29. The evidence supports testing explicit byte-continuation information. It does not establish that any single input omission explains the entire failure.

## Pre-training and retention

800 separately sampled positions, 400 test positions. Three shuffled passes of byte cross-entropy through the shared policy, AdamW at 0.0003, zero weight decay, batches of 16, gradient norm capped at 0.5. E121 reached 69/400 and E150 reached 75/400. Space alone achieved 76/400. The E121 model went from 18/160 exact answers to zero on a separate matched greedy text panel. Forced submissions increased from 10 to 160. E150 started at zero on this panel, so it was unsuitable for measuring retention.

On E121, 800 sequential updates with the existing self-test loss and step size produced 0/400 hits. Top-five hits rose from 9 to 12. The same 18 questions remained correct. In a separate experiment, fitting only two coefficients on frozen byte logits and log(1 + suffix count) gave 226/400 hits at E121 and 228/400 at E150. Compare those results with the graph-only column before introducing more learned parameters.

## Reproducibility and limits

Run python3 -m scripts.audit_byte_readout with --checkpoint and --db to repeat the graph-only comparison. TextProd snapshot SHA-256 was 2c25b736757a76093f9b4718dbfb93b82663fa1f05e2f74d1ed3839df2bc3e0b. The live DB changes. Sampling used seed 114, distinct active prompt strings, weights proportional to eligible byte positions and sampling with replacement. Prompt sets were disjoint across the 800 fitting, 400 primary and 5,000 confirmation positions. The confirmation panel included 4,140 distinct prompts. These prompts could have been seen by the original learner. This is a recoverability test, not evidence of transfer to unseen sandbox inputs.

Next compare a byte-only readout with the existing predictor on the same live exposures before reveal, without changing the policy or reward ledger. Track hit rate, calibration, latency and retention by source.
