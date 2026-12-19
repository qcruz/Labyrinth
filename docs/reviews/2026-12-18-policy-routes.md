# Why the policy bank stayed empty

18 December 2026 · The live history through E1880 recorded 15,108 exact answers and no saved policy recipes. History lacks per-answer rejection reasons. The following counts come from a separate four-epoch continuation of a copied E1880 checkpoint and database. They cannot be applied retrospectively to the live run.

## Collection audit

Wrapped scripts.continual.observe on the copy, passing each answer through the original collector and recording exact outcomes, normalized target presence, forced submission and controls outside scripts.experience_library.SAFE. The 640 TextProd answers yielded 11, 18, 22 and 17 exact outcomes by epoch, matching the copied training history. All four epochs ended with an empty policy bank.

- 66 of 68 exact answers had the target as a case-insensitive word sequence in the prompt. This triggers the early return before tier credit or policy storage. Target presence alone cannot establish how the model found the answer.
- The first audit checked only the answer field. The two remaining records used masked_tokens, so their target presence is unknown from this trace. The collector skips both before checking the route. One reached the step limit and the other used controls outside the replay allowlist.
- Across all 68, 22 submissions were forced and 67 routes contained excluded controls. These counts overlap. Relaxing either the prompt check or the allowlist alone would admit just one example at most.

## Positive control

On a separate E1880 model in memory, generated indexed adjacency prompts with scripts.retrieval_experience.targets using seed 110. Used collect to verify that direct lookup, reversing direction and dropping individual actions failed. Passed the first 32 successful demonstrations through observe and reflect. All 32 entered the bank and reproduced exact answers. The guarded policy step passed with held-out loss falling from 3.739435 to 3.736968. These were supplied demonstrations. This checks the pipeline and does not measure independent discovery or transfer. All five scripts.test_continual tests passed.

## Follow-up on the existing question pool

The E1905 database snapshot contained 8,601 active questions. Using the same answer fallback as TextProd, 7,467 had the target absent from the prompt, 1,062 had it present and 72 were media. Tier 1 contained 739 target-present and 122 target-absent questions. It receives half the draws and ranks questions by historical target hits, including partial answers. Applying the sampler weights to this snapshot gives a 50.53% overall probability of drawing a target-absent question.

TextProd uses the first masked token when answer is missing. The collector reads only answer and drops 1,058 active questions, including 987 with targets absent from the prompt. This also removes them from tier advancement accounting. The remaining 6,480 target-absent questions have explicit answers.

Over 640 subsequent live attempts, database counters showed 5 target hits in 319 target-absent attempts and 152 in 297 target-present attempts. The remaining 24 were media. These counters combine partial and exact answers.

A new trace on the isolated E1884 copy logged all 320 attempts over two epochs using both answer formats. With the target absent, 4 of 166 answers contained the target and none were exact. With the target present, 62 of 139 contained the target and 40 were exact. The other 15 were media with no hits.

Prioritize tracing retrieval, drafting and selection on the existing target-absent questions. Align the collector with the environment’s answer fallback and test both formats. This sample provides no evidence of a shortage of questions.
