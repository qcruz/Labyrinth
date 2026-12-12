# Evaluation of the byte-based text model

**Measurement window** · 12 December 2026 · First 30 completed epochs of the byte-enabled text training run. Earlier checkpoints and isolated repetitions of a fixed byte stream are excluded.

[Project overview](../../README.md) · [Model specification](../ARCHITECTURE_SPEC.md) · [Evaluation protocol](../review_template.md#matched-sandbox-comparison)

## Training observations

The local training history contains one row per epoch. The following counts aggregate three non-overlapping intervals. The input encoder processes reconstructed UTF-8 text. Symbol counts refer to the selected byte groups. The graph also holds complete text tokens.

| Epochs | Actions | Attempts | Target present | Exact | Input bytes | Selected units | Live nodes at end | Directed links at end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–10 | 16,933 | 1,600 | 15 | 0 | 82,826 | 82,826 | 4,517 | 9,914 |
| 11–20 | 17,186 | 1,600 | 38 | 0 | 79,291 | 40,598 | 7,440 | 99,336 |
| 21–30 | 16,828 | 1,600 | 55 | 1 | 79,864 | 27,414 | 11,211 | 233,289 |

- **Answer matching.** Sum correct and incorrect submissions to obtain attempts. Divide matched targets by attempts. Exact matches are a subset of those matches. A result counted as correct may contain additional text.
- **Representation.** Divide the interval’s total input bytes by its total selected units. Subtract successive cumulative counters at interval boundaries. The first interval begins at zero. This ratio measures sequence length reduction. It excludes node labels, embeddings, edges, indices and other memory costs.
- **Comparison.** Sampling favors less frequently seen questions. Training examples can recur, and the three intervals used different samples. No controlled comparison isolates the effect of byte processing from other learning.

## Paired evaluation

The first evaluation used the saved state at epoch 25. The 100 prompts came from the active training pool. The agent selected the highest-ranked action in both evaluations. Between evaluations, the working copy sampled 320 actions and performed five updates. The live trainer remained independent. The evaluation scored the same prompt identifiers in the same order.

| Outcome | Questions |
|---|---:|
| Correct on both passes | 2 |
| Correct only before | 3 |
| Correct only after | 0 |
| Incorrect on both passes | 95 |

Exact matches were zero on both passes. Retention was 2/5, or 40%. The change was (2 − 5) / 100, or −3 percentage points. This comparison measures the combined effect of changes to memory and network weights. It does not isolate either mechanism or establish performance on unseen tasks.

## Arithmetic label audit

**Correction on 12 December 2026.** The table below records the audit before repair. Both arithmetic generators now apply multiplication before addition and subtraction in the local implementation. The repair corrected 258 questions in each database, including two retired text records. Independent verification checked all 1,771 two- and three-operation expressions in each database, including inactive rows. Every corrected answer agreed with standard precedence and was absent from the alternative choices. Historical results below retain the original scoring.

A read-only check compared stored integer answers with standard arithmetic precedence for expressions containing three or four nonnegative integer operands and the operators `+`, `-` and `*`. Multiplication takes precedence over addition and subtraction. The check covered these prompt forms only.

| Active records at audit time | Checked | Disagreements |
|---|---:|---:|
| Source arithmetic database, two operations | 1,171 | 0 |
| Source arithmetic database, three operations | 600 | 258 |
| Text training database, two operations | 1,162 | 0 |
| Text training database, three operations | 595 | 256 |

The training rows are imported from the source database. The two tables of questions overlap. Active counts change as questions are retired and reactivated.

The original three-operation generator evaluated a running total from left to right and printed the expression without parentheses. For example, it stored 62 for `13 + 10 + 8 * 2`, equivalent to `((13 + 10) + 8) * 2`. The displayed expression evaluates to 39 under standard precedence. The two-operation generator restricts the second operator to addition or subtraction, so its running total agrees with standard precedence for the cases checked.

All 100 identifiers on the epoch 25 panel were matched to database records. None belonged to the identified discrepancies. Incorrect training labels could still have influenced learned behavior. The training counts above retain the original scoring. Rescoring individual submissions requires the actual outputs.

## Evidence and reproducibility

These summaries come from the local files `checkpoints/training_history.json`, `logs/sandbox_comparisons.jsonl`, `data/math_db.json` and `data/textprod_db.json`. The paired question set has identifier `27fd66be748374be85cdfdb350035b42777a6234529aa6187515f965cd897f20`. The repository includes aggregate measurements. Reproducing the run also requires the corresponding local implementation, data, model weights and sampling state.
