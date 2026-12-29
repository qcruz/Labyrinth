# Can graph novelty tell a new question from a review?

**29 December 2026 · Graph-only v10 · Action 20,985 · Offline study**

## Question and measurement

A miss can bring another page of text just as a pass can. If new pages offer more learning opportunities, can the graph distinguish them from review pages using only its own signals? This study tests familiarity as a proxy. It does not measure whether a policy learns to pass questions.

The ranking statistic (AUC) is the probability that a uniformly sampled new question scores above a uniformly sampled review, with half credit for ties. A random ranking scores 50%. Each question has equal weight regardless of byte length. AUC is independent of the absolute size of a reward difference.

## Frozen comparison

The original graph at action 19,229 was overwritten. The stopped v10 graph at action 20,985 had 30,000 nodes and 3,586,696 edges. I reconstructed the original shuffled pool from the saved seed and the active TextProd database. The review set used indices 0–357 excluding 226, the active review at the original sample. The three reconstructed average stream lengths match the earlier run to five decimals.

- Original comparison uses the same 357 reviews and indices 358–714. By the time of the saved snapshot, 17 of those new questions had been offered.
- Refreshed comparison uses the same reviews and indices 375–731. The two comparisons overlap substantially. They are not independent replications.
- A question body includes the supplied answer in the stream, as in this control curriculum. The primary metric ends immediately before the instruction. Secondary comparisons use the first 16 body bytes (or fewer if shorter) and the full stream with identical A–N instructions.
- The probe starts each frozen read with Submit as its sole active source. Traces, use counts and recognized associations advance within a read and reset between questions. The forecast uses strict incoming votes for the byte actually observed. Connections, outgoing uncertainty and compound membership remain fixed. This excludes control interrupts, earlier prompt context and feedback from graph growth.

| Observation signal | Original body AUC | Refreshed body AUC | First 16 bytes, refreshed | With instruction, refreshed |
|---|---:|---:|---:|---:|
| Current v10 | 48.0% | 47.6% | 48.4% | 50.4% |
| Prediction surprise | 57.0% | 57.2% | 54.7% | 55.2% |
| Inverse literal length | 57.4% | 57.9% | 54.2% | 61.4% |
| Adjacent link rarity | 54.5% | 55.1% | 52.8% | 56.7% |
| Structural average | 56.4% | 57.1% | 54.1% | 59.9% |
| Proposed four-factor blend | 55.8% | 55.8% | 54.1% | 55.6% |
| Surprise + inverse length | 59.7% | 59.9% | 55.7% | 58.7% |

The surprise and inverse length combination was chosen after looking at the individual measures. Its refreshed body AUC had a descriptive 95% bootstrap interval of 55.8–64.4%. The mean scores were 0.6664 versus 0.6561, a gap of only 0.0103. A higher ranking score does not guarantee meaningful changes in control selection. The combined AUC was 53.2% for bodies up to 30 bytes, 58.5% for 31–70 bytes and 68.0% for longer bodies. Matching the instruction text does not match the fraction of the stream it occupies.

## Signal definitions

All formulas operate on graph observations. The evaluation groups and prompt boundaries are used only to compare their outputs.

- V10 uses the existing discovery value from maximum byte or completed literal novelty and prior strict byte support.
- Surprise is one minus that support. It measures weak predictive evidence, not calibrated probability.
- Inverse length is one divided by the longest completed literal length, with one for an unmatched byte. Short match indicates a length below three.
- Link rarity is one divided by the square root of one plus the existing lag-one co-occurrence count from the previous byte (or Submit initially) to this byte. Missing links score one.
- Structure averages inverse length and link rarity. Activation averages inverse recency and inverse square-root familiarity of the longest matched literal or byte. Uncertainty uses v10 outgoing edge trial scarcity for that same node.
- The proposed blend uses 25% activation, 25% surprise, 35% structure and 15% uncertainty. The exploratory pair averages surprise and inverse length equally.

## Repeated exposure

I sampled 32 refreshed new and 32 review bodies with seed 121. Each of three shuffled passes starts each body with a clean reader boundary and a Submit activation. The in-memory graph retains normal edge learning, usage, timing and replacement across exposures. No policy decisions, writes to the checkpoint, sleep or additional node capacity are involved. This tests what the current full graph can learn between sleeps. Literal membership and the initial outgoing uncertainty projection are held fixed, so their scores alone cannot adapt here. Passes share graph state and can affect one another. There is no separate untreated trajectory.

| Signal | Pass 1 | Pass 2 | Pass 3 | Lower by pass 3 |
|---|---:|---:|---:|---:|
| V10 | 0.4331 | 0.4271 | 0.4261 | 44/64 |
| Surprise | 0.8819 | 0.8783 | 0.8772 | 52/64 |
| Link rarity | 0.1062 | 0.0942 | 0.0894 | 64/64 |
| Structural average | 0.2696 | 0.2636 | 0.2612 | 64/64 |
| Proposed blend | 0.5414 | 0.5363 | 0.5349 | 54/64 |
| Surprise + inverse length | 0.6575 | 0.6556 | 0.6551 | 52/64 |

Link rarity fell 15.8% across three passes. The difference between initially new and review scores narrowed for link rarity (AUC 57.2% → 52.8%). The surprise and inverse-length average kept essentially the same separation (59.7% → 60.1%), even though both groups had now been reread. Thus sensitivity to initial familiarity and adaptation on repetition are distinct properties. The suffix length result reflects a fixed literal inventory.

## Recommendation

I also tested an exploratory equal blend of strict prediction surprise, inverse matched length and immediate link rarity. Its refreshed body AUC was 58.6% (original 58.3%). It declined from 0.4737 to 0.4665 on average, with a drop on 62 of 64 prompts. I recommend validating it on a separate checkpoint with normal sleep enabled. Check both whether it distinguishes newly opened streams and whether the difference shrinks after exposure. Include an untouched comparison set. Before integrating any formula, evaluate the actual credit delivered to earlier controls. Whole-body separation can overstate the evidence available at the first following byte.

## Reproduction and files

Run from the project root with the original TextProd pool, v10 code, NumPy, SciPy and the action 20,985 checkpoint. If it has rotated, supply its archive path. The analysis uses a private in-memory graph and writes only the summary CSVs below.

```sh
python3 -m scripts.graph_novelty_probe --checkpoint checkpoints/graph_only/graph.json.gz | python3 -m scripts.graph_novelty_summary
```

[Pairwise ranking results](novelty-20985-separation.csv) include 95% intervals from 1,000 two-group bootstrap samples and paired differences from v10. [Repeated exposure results](novelty-20985-replay.csv) include 95% intervals for mean change from 2,000 paired question resamples. These intervals describe this checkpoint and sample only. They do not account for model-to-model variation, shared replay history or choosing the best formula after inspection.
