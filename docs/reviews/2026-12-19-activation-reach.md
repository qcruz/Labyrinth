# Can the graph surface an absent target?

## Method

Run `python3 -m scripts.audit_activation` from the local project root. The script loads the latest trusted local checkpoint into a separate process, reads the active question pool and writes JSON to standard output. The samples below used E4340 and seed 42. A later run will sample from a changing database and graph.

Both panels contain 100 active single-word questions with the normalized answer absent from the prompt. Lookup in the graph uses the literal answer. Existing tokens are activated on a frozen graph without learning missing prompt tokens. Each control starts with the same prompt activation and an empty draft. This diagnostic uses the current TextProd dispatch and ranks non-control graph tokens. It skips policy sampling, TextGen, Python, media, PPO and final scoring. The second test seeds the draft with readActivation or writeTop, then tries query_direct, query_sequence, query_compare, query_rank, probe or writeSequence. It tests available routes, not how frequently the policy chooses them.

| Observation | Cloze | Natural-language arithmetic |
|---|---:|---:|
| Literal target node exists | 64 | 73 |
| Direct neighbor of any prompt token in either direction | 46 | 46 |
| Initially active | 8 | 0 |
| Initially top ten | 0 | 0 |
| Active initially or after any tested single control | 10 | 3 |
| Mean distinct leading tokens across baseline and 24 controls | 5.56 | 5.71 |
| Top token or exact draft on a single-control path | 0 | 0 |
| Active after any of 12 seeded paths | 9 | 8 |
| Present in a seeded draft | 3 | 0 |
| Leading token or exact draft after a seeded path | 0 | 0 |

The two activation rows overlap. These are separate tests. An absent literal node does not rule out generation by other means. The 31% arithmetic result in the earlier project review covered the full training mixture, including prompts containing answers. It cannot be compared directly to this restricted panel.

## Control coverage

The trainer enables 48 of 60 registered controls before page and state gating. The diagnostic covers 24 first actions. On the cloze panel, eight left the non-control activations and visible draft unchanged on every initial step. Several require an address or an existing option. A control can still leave a control trace that affects later behavior.

- **Threshold and peak selection.** Gate, isolate, contrast, refine and dampen reweight or remove existing candidates. A different score can preserve the original winner.
- **Connectivity.** Converge, equilibrate, cluster, sortByEdge, consensus and histogram often reorder the leading tokens. Inspect equilibrate before tuning. Its global reference samples edge field 1 (distance), while local strength uses field 0 (weight).
- **Expansion.** Spread, query_edge and bridge depend on the current peaks and topology. Query_direct, query_compare, query_sequence, query_rank and probe use draft addresses. Suppress needs options.
- **Readout.** ReadActivation sorts by decreasing activation. WriteSequence reads the last three draft words as ordered context. Check how often those words reproduce the prompt suffix in its original order. ReadFiltered and writePivot favor connectivity.

Next compare a frozen, ordered prompt suffix lookup with existing draft-based lookup on the same target-absent prompts. Measure vocabulary coverage, candidate recall at 1 and 10, exact drafts, and eventual exact submission separately. Only add a control if the alternative reaches new targets at comparable cost. Compare longer paths and held-out prompts before changing the policy.

## Internal observations

E4335 and E4340 both held 194,585 historical observations, 2,048 retained events, 44 range nodes, 1,563 action-to-range associations and 8,192 context/action return entries. These tables are separate from token adjacency. Interpolation distributes one observation across adjacent ranges. A link weight represents accumulated membership and depends on action frequency.

The reward very-high node assigned about 2,000 of 2,002 weight units to submit. Value mass occupied low and neutral ranges. Future returns are stored separately for activated token/action pairs. The pretraining collector sets replay_state to None, disabling observation capture. Live reward and value predictions continue. Re-enabling measurement alone would require a separate observation-only path and a fresh delayed-return window. Leave replay, reward and value training unchanged during this comparison.

## Dashboard

Restart the dashboard server to register the localhost-only world-view endpoint. Open World model. During TextProd, the trainer samples the pre-action state at most once per second while watched. The latest selector is shared among local viewers. Pause to inspect a frame. Search or select a token to pin it. The diagram shows the ten strongest primary directed edges. Expand the table to page through the remaining primary edges. Split edges are excluded. Saved observations and current predictions are labeled separately. When training stops, the last sample ages in place. Sampling expires six seconds after polling stops.
