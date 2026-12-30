# Control Token Registry

For the active graph, see [the 38 graph controls](GRAPH_DESIGN.md#control-execution-and-timing) and [how to review reusable procedures](review_template.md). A compound can influence selection. Each control must still win separately.

## Earlier encoded trainer

The local incremental trainer configures 59 of 73 defined controls as of 20 December 2026. The [architecture spec](ARCHITECTURE_SPEC.md#tools) describes the local tool paths. The shutter runs during input processing and sleepstate without consuming a control action. Usage figures below are historical snapshots. A configured token may be unavailable on a particular step.

Sparse byte tests run automatically on eligible input. They do not add a control. The [sandbox-only plan](SANDBOX_ONLY.md#does-the-agent-need-a-file-control) describes the gated live sandbox controls `createFile` and `runFile`.

## Sandbox controls

`absorb`, `absorbWeak` and `absorbSelective` share three successful writes per visit. The trace distinguishes saved, empty, unavailable and capped attempts. `skip` advances without committing the draft. A draft containing an available page name selects that destination. Reading and Library interpret `query_forward` and `query_backward` as passage navigation. Web and Wikipedia use those controls after opening a passage. Other pages retain graph navigation. Results enter activation without populating the draft.

Submit a topic or `browse` in Library, Web or Wikipedia. On Web and Wikipedia, `search` followed by a public query can contact an external provider. Results fill the shared slots. Submit a title or use an empty submit to open the selected result. The [search protocol](ARCHITECTURE_SPEC.md#search-and-study) describes the network budget.

## Activation and execution checks

Session 98 updated `suppress` and `sweep` to cover the words in multiword option slots. TextProd preserves the effect through the immediate observation. Subsequent inputs can activate those words again. `rewind` restores a draft and does not restore an earlier activation pattern. Sandbox records distinguish a requested action from a forced replacement. See the [control audit](reviews/E2265-optimization.md).

## Status Key

- **ACTIVE** — Currently enabled in training
- **SHELVED** — Code retained in control_env.py, removed from ENABLED_CONTROLS
- **PLANNED** — Designed but not yet implemented
- **VARIANT** — Derivative of an existing control

---

## Active Controls

### Core Workflow
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `submit` | S40 | Commit answer/output to environment | 46.7% (41,835) | 32.3% (479,700) |
| `optionState` | S40 | Copy the current draft into the next free option slot | — | — |
| `absorb` | S40 | Observe string_buffer tokens into WM, weighted by confidence | 16.1% (14,457) | 10.4% (154,628) |
| `runPython` | S88 | Activate restricted Python results from the draft | — | — |
| `generate` | S40 | Activate TextGen output from the draft | 4.6% (4,140) | 7.5% (111,683) |

### Audio and HTML source · Session 95

| Control | Available when | Action |
|---|---|---|
| `audioState` | An audio frame is present | Reactivate the full second and rewind the slice cursor |
| `audioSlice` | An audio frame is present | Activate the next 125 ms slice and wrap after eight |
| `audioGen` | The model has draft text or a staged token | Synthesize one second of WAV audio and activate its measured spectrum |
| `webState` | The environment supplies HTML | Rewind and activate the first 32 source bytes |
| `webNext` | The environment supplies HTML | Advance by 32 bytes and wrap after the last block |

All five use the existing action cost and leave the answer buffer intact. The host supplies page bytes. Actions cannot choose URLs or file paths. For image and sound classification, write one exact label and select `submit`. No text prefix or separate classification token is required. See the [media protocols](ARCHITECTURE_SPEC.md#audio-byte-protocol).

On [generation questions](ARCHITECTURE_SPEC.md#media-curriculum), prepare the draft, call `imageGen` or `audioGen`, then select `submit`. A new render of the same type replaces the previous attempt. Typing PNG or WAV cannot satisfy the task. The next question clears both outputs.

### Draft formatting · 19 December 2026

These actions operate on the last visible draft item, skipping control history. They are unavailable with an empty draft. The two staged joins require a nonempty token buffer. Case actions are offered only when they would change the item. Rewind restores the previous draft and staging slot.

| Action | Effect |
|---|---|
| joinText | Attach the staged piece without a separator and consume the staging slot. |
| joinTop | Attach the most active content token directly, preserving the staging slot. |
| prependText | Attach the staged piece to the front and consume it. |
| backspace | Delete the last character or one byte of an unfinished UTF-8 sequence. |
| upperText, lowerText | Change the case of the last item. |
| capitalizeText | Uppercase the first character and preserve the rest. |
| space, lineBreak | Append a literal space or newline. Use a join to continue the same item. |

Ordinary appendText still starts a separate item. TextProd scoring still ignores case and splits on whitespace. Formatting is also available in the sandbox, where literal layout can matter. The model chooses each edit without answer access or explicit formatting rewards.

With known pieces supplied in order, scripts/check_text_assembly.py reconstructed 570 of 572 missing E4440 targets in the normal 12 steps. All 572 fit a diagnostic 22-step run. The live step limit is unchanged. This checks rendering only.

### Ordered recall and context suppression · 19 December 2026

- **recallSuffix** replaces the current activation with up to 64 non-control successors from indexed sequences. It matches the last four original input tokens in order, backing off to three, two or one. Candidate activation is the vote count divided by the largest count. No match leaves an empty activation. This operation leaves both draft and input intact.
- **suppressContext** removes currently active words matching the original input without regard to case. It leaves the underlying graph and draft intact. Later actions can reactivate the same words. This is separate from option-slot suppression.

Both controls are independent policy choices. Neither receives the target, an answer-presence flag or an extra reward. See the [frozen replay and missing target audit](reviews/2026-12-19-missing-targets.md).

### Sequence navigation and still images · Session 91

| Control | Action | Availability |
|---|---|---|
| `query_forward` | Activate immediate successors of the anchor in indexed sequences | Training and sandbox |
| `query_backward` | Activate immediate predecessors of the anchor in indexed sequences | Training and sandbox |
| `imageState` | Reactivate the environment still and reset the row cursor to the top | Still supplied |
| `imageRow` | Activate one row byte, then advance the cursor and wrap after row eight | Still supplied |
| `imageGen` | Render draft bytes to PNG and activate the rendered rows | Draft content or a staged token |

The anchor is the last draft token or, for an empty draft, the staged token. If the lookup fails, the reader falls back to the most active indexed non-control node. The reader intersects the anchor's observed sequence IDs at position p with each graph neighbor's sequence IDs at p+1 or p−1. It sums matches across positions, excludes controls and raises activation for up to eight matches in proportion to the strongest count. Sequence positions are available for indexed observations. Shutter-only observations lack this index. The existing `query_sequence` uses connection strength and edge activation and can retrieve both sides at once.

All five controls leave the text draft and answer slots intact. They use the ordinary action cost. See the [image byte protocol](ARCHITECTURE_SPEC.md#still-image-protocol) for input, output and limits.

#### Shared option slots

The shared control environment has seven slots per round. Multiple-choice questions and the sandbox Game page preload their choices before the first action. Game supplies its choices directly to the bank and keeps them separate from the page description. All other sandbox pages start with empty slots. If a labeled question supplies more than seven choices, the environment samples a subset that retains the correct choice. TextProd starts empty and keeps its target private.

- `optionState` copies the current text without control markers. With an empty main buffer it can copy the token staged by `writeText`. Repeated drafts occupy successive slots. Empty writes leave the list unchanged, and a full list rejects further writes.
- `clearText` clears the working text while preserving the slots. For example, with four supplied choices, two saved drafts occupy slots five and six.
- `submit` compares occupied slots with the action network's content scorer. For a phrase, the scorer uses an ordered, weighted average of the word activation features. Only the selected option is submitted. With no slots, TextProd grades the current output as usual. Slot contents are text, not complete world-model snapshots.
- On Converse, `submit` sends committed text to local Ollama. A successful reply activates the world model and clears the draft. Empty submission or the step limit exits without sending. See [local conversation](ARCHITECTURE_SPEC.md#local-conversation).
- On Writing, submitting `edit` can reopen the last note of the session. Otherwise explicit `submit` saves the current committed text even if the agent has stored earlier drafts in slots. `writeText` stages a token and `appendText` commits it. Empty drafts and forced exits create no notes. Python keeps its own execution behavior.
- A new search replaces the bank with result titles. Ordinary page changes and forced submits discard the bank. The next question or page supplies a fresh set. Reset also clears the previous bank.

### Queries
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `query_compare` | S45 | Pick 2 tokens, return comparison vector (shared seqs, neighbor overlap, edge strength) | 9.7% (8,735) | 5.3% (79,233) |
| `query_direct` | S45 | Activate top-K neighbors of string_buffer tokens | 0.2% (152) | 0.7% (10,226) |
| `query_sequence` | S45 | Activate sequence co-occurrence matches | 0.2% (218) | 2.7% (39,754) |
| `query_edge` | S48 | Activate neighbors with high connection_strength + edge_activation | 0.1% (53) | 1.6% (23,152) |

### Context Enrichment
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `decompose` | S43 | Pivot-search string_buffer addresses, activate results | 2.3% (2,105) | 2.0% (29,477) |
| `rephrase` | S48 | Pair-search string_buffer addresses, activate results | 2.3% (2,043) | 1.7% (25,038) |

### Activation Manipulation
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `suppress` | S43 | Remove answer option tokens from activation | 0.8% (686) | 1.2% (17,884) |
| `dampen` | S43 | Reduce all activation weights by decay factor | 1.0% (881) | 2.0% (30,249) |

### Signal Processing
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `gate` | S48 | Hard threshold: zero everything below mean activation | 2.2% (1,986) | 1.3% (19,835) |
| `isolate` | S48 | Keep only local maxima (nodes stronger than all neighbors) | 0.7% (658) | 1.0% (15,077) |

### Text Buffer
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `writeTop` | S61 | Write top-1 activated WM token directly to string_buffer | 7.8% (7,000) | 4.9% (72,957) |
| `writeText` | S48 | Write most-activated token to token_buffer | 0.4% (395) | 1.0% (14,508) |
| `appendText` | S48 | Move token_buffer to string_buffer | 0.3% (236) | 1.0% (14,715) |
| `readActivation` | S48 | Build string_buffer from WM activation state | 0.2% (155) | 2.9% (43,309) |
| `readFiltered` | S61 | Read only convergent nodes (fan-in >= 2 from active set) | 1.7% (1,522) | 1.2% (18,487) |

### Combination Controls
| Token | Introduced | Description | Recent Usage (50ep) | All-Time Usage |
|-------|-----------|-------------|--------------------:|---------------:|
| `converge` | S61 | Re-weight activations by fan-in from other activated nodes | 2.2% (1,949) | 5.5% (82,015) |
| `contrast` | S61 | isolate + dampen: keep peaks, decay non-peaks further | 0.3% (259) | 1.3% (18,833) |
| `probe` | S61 | query_direct + boost: 2-hop neighbor exploration | 0.1% (63) | 0.8% (12,314) |

---

### Additional configured controls

| Token | Operation |
|---|---|
| `clearText` | Clear the text buffer |
| `refine` | Decay weak edges and filter weak activations (historical usage 0.6%) |
| `equilibrate` | Rescale activations using mean edge weight to the active set |
| `spread` | Spread activation one hop from the strongest peaks using edge weights |
| `bridge` | Find a shortest path between peaks and write it to the buffer |
| `cluster` | Weight nodes by local clustering |
| `sortByEdge` | Rank nodes by the number of active connections |
| `consensus` | Filter out nodes with little support in sampled triangles |
| `histogram` | Equalize activations using the distribution of mean edge weights |

#### What `refine` changes

1. **Graph weights.** For each of the 15 most active nodes (or all if fewer), sort its outgoing weights and take the middle entry, using the upper middle for an even count. Multiply each weight strictly below half that entry by 0.8. With a middle weight of 10, a weight of 4 becomes 3.2 and a weight of 5 stays at 5. Repeated calls can compound the decay. No edges are deleted.
2. **Current context.** Compute the mean activation across the entire active set. Clear nodes below that mean and their activation counts. This leaves the graph nodes intact.

The action returns zero direct reward. Inspect `refine_edges_decayed`, `refine_gated` and `refine_remaining` to see its effects. With an empty context, it records `refine_skip` as `no_activation`.

### Variants of High-Usage Controls
| Token | Parent | Description | Status |
|-------|--------|-------------|--------|
| `absorbWeak` | absorb | Always absorb at fixed low weight (0.1), ignoring confidence | ACTIVE |
| `query_rank` | query_compare | Pick most-activated buffer token, write its top-K neighbors to buffer | ACTIVE |
| `writePivot` | writeTop | Write token with most shared neighbors with current context (highest fan-in) | ACTIVE |
| `writeSequence` | writeTop | Write next token from best-matching WM positional sequence | ACTIVE |
| `generateConstrained` | generate | Activate only WM-known TextGen tokens | ACTIVE |

### Undo
| Token | Description | Status |
|-------|-------------|--------|
| `rewind` | Restore string_buffer to state before last buffer-modifying control (undo) | ACTIVE |

---

## Shelved Controls

### Shelved S83 (low usage, overlapping functions)
| Token | Description | Peak Usage | Reason |
|-------|-------------|-----------|--------|
| `skip` | Leave a sandbox page without submitting | — | Optional destination from draft |
| `focus` | Narrow activation to top-K strongest nodes | — | Overlaps with gate/isolate |
| `sharpen` | Square activations: strong stronger, weak weaker | — | Overlaps with gate |
| `normalize` | Rescale all activations to 0-1 range | — | No clear learning signal |
| `scatter` | Lightly activate random WM nodes | — | Random noise, no learning signal |

### Shelved S84 (near-zero recent usage)
| Token | Description | Recent Usage | All-Time | Reason |
|-------|-------------|-------------|----------|--------|
| `prune` | Decay weak edges around activated nodes | 0.0% (6) | 0.5% (7,742) | Dead in TextProd-only training |
| `sweep` | retrieve + suppress combo | 0.0% (10) | 1.5% (22,649) | Dead recently despite historical use |
| `amplify` | gate + boost combo | 0.0% (16) | 0.9% (13,986) | Dead recently |
| `retrieve` | Spread activation to WM neighbors | 0.0% (22) | 6.3% (93,667) | Was core; collapsed in TextProd-only. Reactivate when multi-domain resumes |

### Shelved S86

The S86 experiment replaced `absorbSelective` (absorb only the strongest buffer tokens) and `sampleBuffer` (activate a random buffer token and its neighbors) with `equilibrate` and `spread`.

---

## Usage Snapshots

### S84 — TextProd-only (epochs 498-541, 50 epochs)
Single domain. 89,633 total actions. Top 5: submit 46.7%, absorb 16.1%, query_compare 9.7%, writeTop 7.8%, generate 4.6%.

### All-Time (epochs 0-541, 585 epochs)
Multi-domain + TextProd. 1,483,907 total actions. Top 5: submit 32.3%, absorb 10.4%, generate 7.5%, retrieve 6.3%, converge 5.5%.

---

## Design Rules
- Control tokens are **never domain-specific** — every token must be useful across multiple environments
- Introduce **one new control at a time** with scaffolding, then reduce scaffolding as AN learns
- **Confidence flows through absorb** — AN confidence head value becomes WM edge weight_multiplier
- Track usage per session; shelve controls that drop below 0.1% over 50+ epochs
- Variants inherit the parent's WM channel (ctrl_id) range unless behavior is fundamentally different
