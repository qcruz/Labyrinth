# Summertalk architecture specification

**Session 88 · 12 December 2026** · [Project overview](../README.md) · [Review protocol](review_template.md) · [Earlier specification](archive/ARCHITECTURE_SPEC-S78-S87.md)

This specification describes the desktop incremental trainer and its experimental byte-enabled checkpoint. Code paths identify the local implementation. Some files and revisions, including the live shutter integration, have yet to be published on this branch. Check the checkpoint mode before interpreting a result.

## World model

Summer is one adaptive graph. A token or recognized chunk maps to a node with an embedding, frequency, recency and stability. Directed edges carry weight, average distance, count, recency, connection strength, threshold and edge activation. Reverse links can differ. Parallel links can retain distinct co-activation contexts. The graph also maintains neighbor sums, sequence indices and transient activation. Learning comes from observation and graph maintenance.

Two kinds of change matter. Registering a prompt can allocate an unfamiliar node without teaching associations. Observing a sequence strengthens links among nearby nodes. The shutter observes selected chunks without adding positional postings for each exposure. The ordinary token path can still maintain those indices.

### Byte shutter

The checkpoint marker is `wm_state["byte_shutter"]`. A counter dictionary, including an empty one, enables this mode. A missing field or null selects the legacy path. The byte-enabled graph starts empty and registers the 256 byte symbols during setup. Whole tokens remain available for text readback.

1. Join the environment’s token strings with one space, encode as UTF-8 and split into frames of up to 512 bytes. This represents the reconstructed text. Original formatting omitted by an upstream tokenizer cannot be recovered.
2. At each offset, match known byte strings in the alphabet and learned compound set. Dynamic programming chooses a minimum-symbol cover of the frame, preferring the longer first match on ties. Pairs cannot span frame boundaries.
3. Training contexts, corpus feeds and automatic sandbox pages teach the selected sequence. A directed edge records immediate forward adjacency count and the byte exposure at the end of the last frame containing the pair. Ordinary neighborhood co-occurrence alone cannot promote a chunk.
4. For direct activation, keep the last eight selected chunks. At distance `d` from the end, raise activation to at least `0.60 × 0.97^d`. Existing stronger activation survives. The full frame contributes to learning. Literal tokens and chunks share the same bands.

### Compound formation

At sleepstate, consider a directed pair with at least four observations. Concatenate the two byte strings and compute

```text
age     = total input bytes − last exposure in bytes
support = forward adjacency count × 0.5^(age / 1,000,000)
```

A new chunk must be at most 32 bytes long and have support strictly greater than its byte length. Known chunks are skipped. Pairs reaching the four-observation check have their counters reset after evaluation. Counts below four carry over while the link survives. Control setup does not advance the byte clock.

For example, learning `th` and `e ` makes `the ` possible after those two chunks occur consecutively. A new compound reuses the matching literal node if available. Otherwise the graph allocates a node. The matching index is rebuilt from node labels. There are no automatic parent links or inherited constituent edges. New associations arise through later observations.

The E25 checkpoint segmented the following 22 bytes into seven symbols. Brackets show boundaries and preserve spaces.

```text
the cat sat on the mat
[the ][ca][t ][sa][t on][ the][ mat]
```

This is sequence compression. Total storage also depends on edges, labels, embeddings and indices. Explicit composition links, activation-driven abstraction, multimodal encoders and a fixed memory budget remain research questions.

### Sleepstate and capacity

The incremental trainer normally runs sleepstate at the start of each ten-epoch block. It consolidates transitive edges, performs byte promotion or legacy recomposition, then applies forgetting. Legacy token splitting is disabled in byte mode. With the standard schedule, the first promotion opportunity after ten epochs is before E11.

**Run controls → Node ceiling** sets `wm_node_limit` beside Corpus Feed. Off is zero. Automatic maintenance requires Sleepstate enabled. Manual maintenance requires training to be stopped.

- Below the selected limit or with the ceiling off, ordinary pressure-based forgetting can remove weak links and orphan nodes. Off leaves this mechanism active.
- At or above a selected limit, ranked pruning replaces random forgetting for that pass. The target is 95% of the selected ceiling, subject to protected controls and byte symbols. The slider covers 1,000–500,000 nodes in steps of 1,000.
- Ranking uses frequency, recency, stability and strongest adjacent link support. Incident edges count toward removing at least 5% of directed links. Additional weak links are considered in opposite-direction pairs with their parallel edges.
- Compaction remaps live IDs, sequence postings and surviving links, clears transient state and rebuilds neighbor sums. Compare nodes across passes by label. Growth between passes and storage per node are unrestricted.

## Action network

Talk uses a two-layer transformer with width 96 and four attention heads. The default reader partitions nodes by ID into eight bands with 59 statistics each. The context has **472 values**. Each candidate has **474 values** consisting of the simulated change in those statistics, control identity and activation rank. The separate eight-value activation summary supplies the novelty target.

The experimental `direct_v1` reader uses the same widths for both networks. Eight context values describe counts, occupancy and overflow. Up to 48 nodes ordered by activation carry scaled ID, activation, frequency, recency and stability. Up to 32 directed links carry source and destination slots, weight, distance, connection strength, threshold and activation. A negative source slot marks a parallel link. Endpoint activations, weight and link activation determine priority. Up to eight places are reserved for parallel links among retained nodes. Empty places are zero-filled.

Each candidate has an eight-value header describing the node, context slot and neighborhood, followed by up to 29 neighbors with primary link features in both directions. Control identity and activation rank remain the final two values. Candidate records replace simulated band changes. The graph retains omitted records. Training history records context coverage under `packing`. The reader is fixed at checkpoint creation because the channels have different meanings. The novelty target remains unchanged.

| Output | Prediction or decision | Training signal |
|---|---|---|
| Policy | Select a control from the available options | PPO |
| Confidence | Will the next state become more familiar? | `sigmoid(10 × change in familiarity)` |
| Novelty | How much will activation change? | `sigmoid(sum of absolute changes in the eight-value summary − 2)` |
| Reward | Immediate reward for each candidate | Error on the executed action against observed feedback |
| Value | Future net reward per action | Mean of the forward 64-action and 256-action reward rates, including the current action |

Transition predictions combine context with action effects. Reward reads context, option features and transition forecasts, with a direct contribution from the raw bands and policy logit. Value reads context, scalar confidence and novelty, and the mean, maximum and standard deviation of preliminary candidate rewards. A reserved input stays zero. The detached value estimate contributes to the final immediate forecast in the same forward pass. No answer labels or realized future rewards enter those forecasts.

The value target matures after 256 actions and spans task boundaries. Pending samples persist across checkpoints. Compare with the trailing 256-action baseline on the same mature samples. A separate scoring transformer learns from labeled content selections by cross-entropy.

## Controls and TextProd

The trainer configures 43 of 55 defined controls. Availability depends on environment and tool state. The [registry](CONTROL_TOKENS.md) covers individual actions. Seven option slots accept environment choices first, then model drafts. Submit scores occupied slots or uses the current draft when the bank is empty. Slots clear on submission.

TextProd activates the prompt and keeps the target separate. The model can use `readActivation` to populate its draft before submitting. Grading compares case-folded whitespace-separated words. For text-only questions the full target must appear contiguously. Image questions require the entire formatted answer described below. Exact matches are reported separately.

| Event | Reward contribution |
|---|---:|
| Each non-submit action, including one that triggers forced submission | −0.02 |
| Correct submission | +3 plus 0.5 divided by one plus the number of extra words |
| Incorrect nonempty submission | −1 |
| Empty submission | −1.5 |
| Each non-whitespace character beyond the target length, including on misses | −0.002 |

The normal TextProd round limit is 12 actions. A forced ending grades the current result. The standard training blend is zero, so measured environment reward drives the policy. The intrinsic diagnostic rewards agreement with familiarity direction and includes a growth bonus. Novelty error trains its own forecast. Adding novelty accuracy to intrinsic reward is still proposed.

### Still image protocol

The desktop image channel uses eight bytes per still. Each byte describes one row of eight pixels, top to bottom. The high bit is the leftmost pixel, 1 means white and 0 means black. For example, `80 40 20 10 08 04 02 01` in hexadecimal draws a diagonal from the upper left. An eight-byte payload is always interpreted as raw rows. Pillow handles single-frame PNG and JPEG inputs up to 4 MiB and 4096² pixels, flattens transparency onto black, rescales luminance to 8 × 8 with a box filter and thresholds without dithering. This loses color, fine detail and the original aspect ratio.

- A TextProd question may include `"image": [128,64,32,16,8,4,2,1]`. Paired probes keep this field. The answer stays private. Existing questions have no new requirement.
- A sandbox host can set `page_images[page]` or supply image data in page content. The automatic sandbox also checks `data/sandbox_images/<page>.png` for registered page names such as `home` and `game`. No default images are installed.
- After reset, a host can call `env.present_image(source)` with eight raw bytes, an eight-integer list, encoded image bytes or a Pillow image. The input buffer clears at the next round or reset. The image is separate from the seven choice slots and the text draft.
- The world model activates shared byte nodes with a 0.97 recency factor per row from the bottom and activates recognized multi-byte chunks. Training and online sandbox exposure can teach the raw frame through the shutter without UTF-8 conversion or inserted spaces. Replaying the still and rendering output only activate it. Repeated rows share nodes, so the activation map alone can lose spatial order. The row cursor gives sequential access to the original frame.
- `imageGen` decodes shutter labels to bytes and ordinary text to UTF-8. It concatenates draft tokens without spaces, falling back to the staged token. It takes the first eight bytes and pads the bottom with black rows. The PNG is available as `env.image_output` during the round. The input still remains unchanged. The trainer replaces `logs/training_image.png` and the automatic sandbox replaces `logs/sandbox_image.png` on successful renders. Only the host chooses the output path. The policy receives activation feedback. No pixel reward, image target or special neural head was added.

### Image classification pilot

**Image scoring · exact_prefix_v1.** For questions with an image, the full submitted output must be `this is an image <label>`. For example, `this is an image 8` is valid for the digit 8. The grader ignores case and whitespace differences. Extra words, punctuation, a bare label or a list of guesses fail. The four-word prefix counts toward the expected length. The environment appends a format cue to the prompt, with a literal placeholder and no label. The prefix is one selectable text token. The output buffer still starts empty.

The check uses the original question, so it also applies when a submit clears the still before grading. Forced endings, saved option selection, scorer supervision, training and frozen sandbox probes use the same rule. The stored label remains a single token. The image channel and the shared byte vocabulary are unchanged. Some pixels still activate the same nodes as text characters. Compare exact performance against swapped images to check whether the model uses the picture.

The desktop TextProd loader imports `data/vision/pilot.json` by stable image ID. Existing attempts, retirement and tier records survive a repeated import. The held-out file `data/benchmarks/image_v1.json` is excluded from the loader. Each split has five images per class across 28 classes. The fixed `image_level` describes task complexity while the ordinary difficulty tier can change during reranking. Standard sampling remains freshness weighted.

Run `python3 scripts/build_image_questions.py` from the desktop project root to rebuild both sets from the local MNIST archives and translated templates. Run `python3 -m scripts.preview_image_questions` to rebuild the offline gallery. Run `python3 -m scripts.review_image_questions` to test the current checkpoint on the held-out panel, then repeat with each image replaced by one of a different class from the same task. Both passes use the same prompts, targets and seed. The routine uses disposable graphs and greedy actions. It leaves the training DB and model unchanged.

### Tools

In TextProd and the sandbox, `generate`, `generateConstrained` and `runPython` return results through activation. They leave the draft intact and expose status in step metadata. A later deliberate read or write can put an activated result into the answer. Constrained generation retains known vocabulary. TextGen requires explicit training.

The [Python editor](python_editor.md) also accepts an explicit submit to run a draft. Forced submission does not execute it. A short-lived process interprets a restricted syntax tree with a one-second deadline. See the editor document for the supported subset, macOS memory limitations and revision rules.

## Sandbox transfer

Every 25 completed epochs, sample 100 active TextProd questions without replacement. Score greedily, run a sampled sandbox session on a working copy, then score the same panel in the same order. Evaluation runs on disposable copies. Benchmark labels never train the sandbox learner.

The planned session has 320 actions with updates every 64 actions and a final partial update if needed. The chosen action’s predicted reward drives policy and value learning. Observed sandbox costs plus measured intrinsic feedback calibrate reward. The world model can absorb experience. TextGen and the content scorer stay fixed. Experimental changes stay on the copy.

Report accuracy change in percentage points, gains, losses, retention and actual updates. Incomplete sessions are excluded from averages. The [review rubric](review_template.md#matched-sandbox-comparison) distinguishes transfer from generalization and manual observation.

## Checkpoint management

The active desktop file is `checkpoints/incremental_v44_rewhead.pt`. It contains the graph, policy and scorer, optimizer states, TextGen state, head target versions, pending value samples and training progress. Check the saved epoch separately from the latest history row.

| Operation | Effect |
|---|---|
| Start Train | Resume the active checkpoint and its stored shutter mode |
| New Checkpoint | Archive the run and reset to the standard empty token graph |
| `python3 scripts/new_checkpoint.py --byte-shutter` | With training stopped, archive and reset into byte mode on the configured desktop |
| Restore | Load an archived run with its original graph mode |

New desktop archives retain one verified model under `checkpoints/archives/<timestamp>/checkpoints/`. The dashboard's `saved_ep…pt` entry is a relative symbolic link to that model where supported. Move the complete checkpoints directory together. When exporting a standalone model, copy the link target. Each successful link creation also checks older local dashboard copies against their matching timestamped models. Only identical files are replaced with links. Cloud-only entries, missing targets, different contents, unrelated legacy files and the active model are excluded. Run `python3 -m scripts.checkpoint_storage` to preview or add `--apply` to compact verified duplicates.

TextProd-only blocks skip article preparation for TextFidelity. Corpus reads retry twice after a filesystem timeout. If the optional scheduled feed still times out, the trainer logs the skipped feed and continues. Required data failures and invalid JSON remain visible.

Question databases and their counters have independent checkpoints. The cross-run sandbox summary also survives resets. The automatic trainer reloads Python code when the next block starts. An already running dashboard server needs a restart for server-side changes.

## Implementation map

| Local path | Responsibility |
|---|---|
| `src/world_model/token_graph_world_model.py` | Observation, activation, bands and serialization |
| `src/world_model/shutter.py`, `capacity.py` | Live byte recognition, promotion and ranked pruning |
| `src/world_model/byte_graph.py`, `scripts/byte_growth.py` | Isolated byte-only pilot |
| `src/neural_net/transformer_action_network.py` | Action and head predictions |
| `scripts/train_focused.py`, `scripts/value_rate.py` | Action collection, supervised targets and updates |
| `scripts/train_incremental.py`, `scripts/sandbox_eval.py` | Training blocks and paired sandbox sessions |
| `scripts/transfer_kpi.py`, `scripts/review_progress.py` | Cross-run history and review |
