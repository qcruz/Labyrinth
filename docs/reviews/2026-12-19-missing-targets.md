# E4440 missing targets and registered control replay

## Implementation check

The two controls from the [ordered recall study](2026-12-19-control-study.md) are now registered for local training and sandbox use. An in-memory E4490 resume check loaded both networks and their optimizers, preserved the old transition rows and Adam moments and verified zero initialization of the two new rows. E4490 filled the 15,000-node budget. In the migration test, ordinary utility ranking freed the slots occupied by Chu and captains. Registration does not rewrite saved files. The E4493 training log extends past the last saved epoch.

On the original 2,000 prompts, a scripted recallSuffix → writeTop → submit sequence produced 82 exact answers, 76 on prompts omitting the target. Inserting suppressContext produced 78 exact answers. All 81 original unfiltered prototype hits survived. One additional arithmetic item succeeded. The registered lookup excludes controls before ranking, iterates continuations by position and keeps at most 64 candidates. The prototype and production graph also differ by the two slots reserved at registration. This measures available routes. The trained policy has yet to choose those routes itself.

## Missing targets

Among the original 1,884 questions with answers outside their prompts, 572 lacked a matching single case-insensitive vocabulary token. Those questions had 486 unique normalized answers and zero stored successes over 12,228 attempts. The median question had 16 attempts.

| Answer form | Questions | Examples |
|---|---:|---|
| Letters only | 241 | grateful, undergrowth |
| Letters with surrounding punctuation | 141 | ho!, perfection. |
| Negative numbers | 83 | -17, -8 |
| Other numbers | 68 | 180, 187 |
| Mixed or symbolic | 39 | Formula fragments and expressions |

- 92 of 141 punctuated answers already have an unpunctuated base word in memory. Removing punctuation from the expected answer would change the task.
- 247 targets occur as full words in other active prompts. A database occurrence does not prove the checkpoint had seen that prompt.
- 54 targets were present at E3251 or E3937. E4490 held 34 of the 572. These counts use questions as the denominator and may overlap. They establish vocabulary turnover without identifying the mechanism for every missing target.
- 316 had an entry in the separate TextGen vocabulary, but E4440 marked that generator untrained.
- 133 legacy masked prompts include a question mark with text after the gap. An operation anchored at the final input token addresses a different position. Flag these for manual review. The experiment made no database edits.

## Next experiment

Using the known answers for offline decomposition only, the byte shutter round-tripped all 572 targets. Of these, 287 took two chunks, 172 took three, 77 took four and 36 took more. The current text scoring path joins separate draft tokens with spaces. For instance, gr + ate + ful must become grateful. The existence of the pieces gives no evidence that the policy can retrieve them in order.

Test a voluntary action for appending a piece without inserting a space. Keep ordinary word append available. Evaluate exact reconstruction, then measure retrieval from prompts without exposing the correct pieces. For the 133 interior gaps, separately compare a query anchored immediately before the gap. Leave labels, scoring and the live question pool unchanged.

## Local artifacts

The per-question report is in logs/control-study-e4440/missing-targets.csv. It contains prompts, target form, attempts, presence across checkpoints, other prompt coverage and byte segmentation. Formula-like text is escaped for spreadsheet import. The script scripts/audit_missing_targets.py accepts the original frozen model, database, ranks JSONL, a new CSV output path and optional comparison checkpoints via --compare. The raw registered replay is logs/control-study-e4440/registered4440.jsonl, with question ID, exact hit, hit with suppression and suffix depth in each row.
