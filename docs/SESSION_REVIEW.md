# Continual Learner · Sessions 1–87

**What does a larger World Model buy a fixed Action Network?** Early experiments showed that additional knowledge could improve answers without retraining the agent. Later sessions exposed two separate failure modes. Training could overwrite the agent’s earlier skills, and the agent could fail to retrieve or express knowledge already in the graph. The log does not establish how well the Session 87 system retains earlier skills as its graph grows.

This review follows the [archive](session_archive.md) and [main log](../SESSION_LOG.md). Figures are historical reports. No experiments were rerun. Session links point to the records reviewed, so later edits to the log will not move the citations.

## How the research changed

| Sessions | Decision and evidence | What it established |
|---|---|---|
| [1–6](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L950-L1005) | Build a token graph and alternate teaching with training. Early math accuracy rose from 20% to 69.7%. The text task needed unambiguous answers and preserved word positions. | Test design and the order of exposure mattered from the start. |
| [7–11](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L896-L949) | Add multi-hop retrieval, images and a shared graph. A unified graph helped several tasks. Analogy improved from 31.3% to 53.1% when only correct answers were written back. Writing every answer drove performance toward chance. | Knowledge sharing helped under some conditions. The reliability of new information mattered. |
| [12–18](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L794-L895) | A transformer replaced the earlier decision network in several tests. Graph merging, selective reading, Wikipedia ingestion and recency extended the ways the agent acquired and used knowledge. | The merge test demonstrated use of another graph without retraining. Template matches on unknown topics also exposed misleading retrieval signals. |
| [19–26](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L684-L793) | Test reasoning across fact chains, cooperation, confidence-gated writing and transfer between topics. In one exchange task, access to a cooperative partner raised accuracy from 18.5% to 100%. Cross-topic gains were much smaller. | The exchange test showed the value of shared information in that environment. It did not test whether cooperation generalizes when incentives change. |
| [27–32](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L604-L683) | Compare empty and populated graphs, vary the number of answer options and make TextGen an internal tool. Sequential training on facts drove math from 98% to 20%. A mixed-domain run reported 98.3% on math. | Graph retention and policy retention need separate tests. Interleaving helped when earlier tasks remained available for training. |
| [33–39](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L403-L603) | Extend training to conversation, audio, text review and cooperative acquisition. The full-loop test reported 100% on answer selection and 33% on generation. | Selecting a supplied answer substantially overstated independent production in that test. |
| [40–46](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L174-L402) | Separate workflow decisions from content selection. The agent learned to request options and submit while several answer scores stayed near chance. Evaluation paths also disagreed at the same graph scale. | A correct sequence of actions can still produce the wrong answer. Compare scoring paths before attributing differences to knowledge. |
| [47–50](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L9-L173) | Expand retrieval and review operations and introduce controls progressively. Equiv repeatedly selected review or decomposition in greedy evaluation. | Training performance did not guarantee that the evaluation policy would terminate productively. The historical failure needs a fresh reproduction before being called current. |
| [51–55](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L1665-L2241) | Compare four scoring approaches, split directional sequence signals and test averaging specialized scorers. In the merge test Category gained 17 percentage points while GapDetect lost four. | The scoring network transferred unevenly. The combined transformer and scorer merge had timing anomalies. |
| [56–59](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L1394-L1664) | Extend conversation, memory and word relations. Correct context stripping. Persist the graph and probabilistically remove weak, old, infrequent edges during sleep. | The graph can lose edges by design. The log does not quantify which useful rare facts survive repeated sleep cycles. |
| [60–66](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L1120-L1393) | Add general text training, automatic difficulty changes and scoring based on graph activation. Sessions 60–61 share a record. Session 62 used distractors from the same passage to make simple shortcuts less useful. | Difficulty, answer sets and model inputs changed together. An accuracy change alone cannot isolate the effect of the scoring design. |
| [67–73](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L890-L1119) | Correct answer remapping, binary baselines, stale activation and missing graph signals. Repeated option requests could corrupt labels even after the first index fix. [Session 73](https://github.com/qcruz/Labyrinth/commit/c27848088f4a0eb14d29d148ffc11b4365248c74) restored unreachable neighbor calculations. | Older rounds with affected labels or zeroed signals are unreliable controls for later comparisons. |
| [74–79](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L485-L889) | Investigate stalled domains. Category fell from 78% to 40% around a Sequence difficulty increase. Session 76 introduced replay and lowered the scorer learning rate. Later changes simplified tasks and retired questions. | The log identifies interference as a likely cause. Replay, learning rate and sampling changes need separate comparisons to estimate their effects. |
| [80–83](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L207-L484) | Separate input activation from the text buffer and add edge features. The three Session 81 domains scored below their stated baselines. Session 82 changed tensor sizes, requiring a fresh network checkpoint. Session 83 reviewed TokenMath alone. | These records cannot be read as a continuous three-domain recovery curve. |
| [84–87](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/SESSION_LOG.md#L5-L206) | TextProd switched to exact next-token production without supplied choices. Growth and intrinsic rewards were instrumented. Session 87 changed confidence to predict familiarity direction and novelty to predict activation change magnitude. | The prior 50% binary baseline does not apply to open production. The head redesign still needs post-change evidence. |

## Benchmark checkpoints

The project uses MSI for performance across tasks and CLS for the gain associated with changing World Model knowledge. CLS differences below are in percentage points. Each row describes a distinct setup.

| Record | MSI | CLS | Context |
|---|---:|---:|---|
| [29](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L644-L653) | 2.29 | +57 | Integration run with 17 interleaved domains |
| [38–39](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L403-L448) | 4.41 | +63.7 | 26 domains, 200 episodes each. Previously benchmark-only tasks entered training. |
| [44](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L231-L269) | — | +52.3 | The log flags a discrepancy between the two evaluation paths. |
| [46](https://github.com/qcruz/Labyrinth/blob/e4f8486b6c42ae63d4c7b7f2f814b4ae057be300/docs/session_archive.md#L174-L189) | 1.12 | +6.6 | 50 episodes after the content-selection training change. The log calls convergence incomplete. |

The later score does not establish a loss of 57.1 points of retained knowledge. Training budget, task exposure, selection logic and evaluation changed. The [milestones](../MILESTONES.md) call for holding the Action Network fixed while varying the graph. The [roadmap](../ROADMAP.md) identifies Session 46 as its last paired benchmark.

## Questions the record leaves open

| Question | Evidence that would settle it |
|---|---|
| Does the agent retain earlier skills while acquiring new knowledge? | Score the same held-out items before and after new learning with the same frozen network. Repeat before and after sleep, including infrequent facts. |
| Did replay reduce interference? | Compare matched difficulty transitions with and without replay, keeping the learning rate and question pool fixed. |
| Where does production fail? | For the same prompts, record whether the answer exists in the graph, becomes active, reaches the buffer and matches the submitted token. |
| Did the latest targets improve prediction? | Identify the first checkpoint trained with Session 87 targets. Compare predictions with observed transitions on held-out steps. The earlier 68% verification figure cannot answer this. |
| Which experiments are still inconclusive? | Locate the Session 86 usage window and the Session 55 combined merge follow-up. Report usage separately from task accuracy. |

## Limits of the record

Sessions 67, 68, 71, 73, 85 and 86 contain retrospective material. Session 73 has conflicting dates. The shared Sessions 60–61 entry does not assign every change to a particular day. The archive also contains an empty early Session 43 heading alongside a substantive Session 43 entry. No separate outcome was inferred from the empty heading.

The review ends at Session 87. Later Desktop training history needs its own checkpoint identification before it can extend this timeline.
