# Ordered successor recall on the E4440 graph

## Question

Can one graph operation rank a correct answer that is absent from the prompt? Should it always discard prompt words?

## Method

The checkpoint and database were copied while the trainer continued. Seed 191226 sampled 2,000 unique active text prompts without replacement after excluding media, empty contexts and multiword answers. The first 1,000 prompts formed the discovery panel. The other 1,000 were reserved for checking the choice of method. Both panels may contain sequences seen during training. This measures retrieval from memory, not generalization to unseen text.

Only the evaluator used the answer, matching case-insensitively as in exact TextProd scoring. The analysis counted a target as present if it occurred as a whole word in the prompt. Of 1,884 absent targets, 572 lacked even a matching single vocabulary node. All of these remain in the denominator. The remaining 116 prompts with answers in context measure the downside of suppressing context.

## Results for absent targets

Each cell gives first-place hits / top-ten hits. The baseline starts with prompt activation. Existing controls run one step before ranking. Experimental controls produce their own candidate activation maps. Equal scores retain insertion order, or node order for dense arrays. The ten slots count distinct normalized strings. No policy trained during the experiment.

| Route | Discovery (938) | Check (946) |
|---|---:|---:|
| Initial activation | 0 / 2 | 0 / 3 |
| Existing query_forward | 0 / 19 | 0 / 13 |
| Existing spread | 0 / 5 | 0 / 4 |
| Existing query_edge | 0 / 18 | 0 / 16 |
| Shared neighbor count | 0 / 33 | 1 / 28 |
| Weighted shared neighbors | 0 / 27 | 2 / 16 |
| Weighted neighbors with degree penalty | 5 / 14 | 5 / 15 |
| Immediate successor of last word | 7 / 48 | 3 / 34 |
| Ordered suffix lookup | 44 / 60 | 31 / 47 |
| Ordered lookup plus shared neighbors | 43 / 68 | 31 / 55 |

The combined ranking had the best unmasked top-ten coverage. Ordered lookup alone led on first-place hits in discovery and tied in the second panel. The simpler operation thus deserves the first policy test.

## Proposed control behavior

1. **recallSuffix** reads the last four tokens of the input stream in original order. Try lengths four through one. Match contiguous positions within the same stored sequence and count immediate successors at the longest length with evidence. Divide by the largest vote count and return candidate activations. If no stored continuation exists, return an empty candidate map. The draft is untouched.
2. **suppressContext** optionally removes literal prompt tokens from the candidate map only. The input stream and graph remain available. The model must choose the action without being told whether the answer appeared in the prompt.
3. Existing **writeTop** and **submit** produce and score the answer. The test supplied the first operation's activation map, with or without the second operation, then executed these two real controls in a disposable ProbeEnv. Every first-place prediction agreed with the resulting exact-match flag, across both conditions.

| Prompt group | Count | Recall alone | Recall then suppress |
|---|---:|---:|---:|
| Target absent | 1,884 | 75 | 77 |
| Target present | 116 | 6 | 0 |
| All | 2,000 | 81 | 77 |

All 75 absent-target successes had zero prior successes in the copied database. Of these, 71 were cloze questions (71 of 522, 13.60%). The second panel alone recovered 31 of 261 absent-target cloze questions (11.88%). Across the 75 successes, 66 used four matching words, five used three and four used two. This is strong evidence for local sequence recall. It provides little evidence for arithmetic reasoning.

Suppression gained two answers and lost six on ordered lookup. On query_forward it raised absent-target first-place hits from zero to 11, while losing 12 previously correct present-target answers. A permanently enabled filter would discard useful options. Keep it optional.

## Next experiment

Compare a baseline with recall alone and with both independent controls on copies. Let the policy choose among actions without a question-type rule, target-presence flag or automatic suppression. Measure voluntary use, how often the retrieved token reaches the draft, exact submissions and regressions on repeated prompt words. The test batch index accelerates offline lookup by materializing only queried suffixes. A production implementation should use a bounded index updated on sequence writes and pruning. No new actions have been registered in the live network.

## Reproduction

From the project root use trusted frozen copies of the same checkpoint and TextProd database. Choose new output files.

```sh
python3 -m scripts.study_controls model.pt db.json ranks.jsonl
python3 -m scripts.probe_suffix model.pt db.json submits.jsonl
python3 -m unittest scripts.test_study_controls
```

Local per-question outputs are under `logs/control-study-e4440/`. A rank of zero means the target was outside the top ten. The files contain question IDs and measurements, without the prompt or target text.
