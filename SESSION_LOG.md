# Session Log

Reverse chronological — newest first. Sessions 1-50 archived in `docs/session_archive.md`.

## Session 126 · Shared MLP scoring and graph training

**1 January 2027** · [Quick download](README.md#quick-start) · [Scoring and optimizer](docs/GRAPH_DESIGN.md#experimental-mlp)

### What changed

- V17 shares backward credit across confirmed and newly observed routes. The primitive and compound groups compete by peak evidence, then split their budgets by contribution. Familiar confirmed paths retain a 5% floor. Fresh-only credit scales with squared discovery.
- The graph now offers 39 controls. Recent-byte retrieval and two buffer edits replace alternating rank pulses. Connected controls can receive focus and must win selection to execute.
- Training accepts valid partial-stream actions. Misses repeat the challenge, with a mastered review available every fifth miss. The first four tiers have shorter prompts. A round allows 64 controls and eight idle decisions after input. Default node and edge trimming are 10% and 20%.
- The optional v3 MLP assigns scores directly with 1,729 shared parameters. It receives 36 features per node. Mirrored perturbations compare frontier progress plus bounded accuracy, compression and size-efficiency terms. Review passes earn no direct credit.
- The standalone Python archive enables MLP training by default. The fixed scorer remains the dashboard default. Rebuild the archive after changing worker modules.

### Evidence and open questions

A controlled Exact N replay showed positive backward use on both the full prompt and the shared instruction after an explicitly selected write and submit. This verifies credit delivery only. In an early MLP run at 1,514 actions, 48 unique questions had passed, with 1,747 correct byte forecasts in 2,991 trials and 3,079 bytes represented by 598 symbols. The preceding fixed run had 45 unique passes by 680 actions. These runs differ in length and trajectory. Neither establishes a policy advantage.

Next compare matched seeds and budgets, inspect action cost on precision tasks and test transfer to different target positions. Do not change sleep policy during the initial comparison.

## Session 125 · A smaller scoring equation

**31 December 2026 · Design proposal · No change to the running policy**

[Full scoring equation](README.md#graph-scoring-equation) · [Pocket Graph](examples/pocket_graph.py) · [Walkthrough](README.md#one-file-experiment)

### Why simplify

The local v14 worker combines prediction, prior-relative surprise, novelty, uncertainty, utility, activation and timing inhibition with several sources of exploration noise. Session 124 describes the published v13 baseline. This proposal asks whether a smaller decision rule can preserve learning while making it easier to tell why a control won.

Pocket Graph provided a useful caution. On two small synthetic pages, 2,000 decisions at seed 7 and exploration 0.5 reached the same 94 distinct file positions at widths 1 and 6. Next-byte accuracy rose from 59.4% to 95.2%. Repeated filenames, listings and page contents contribute to accuracy. Better prediction alone does not establish broader discovery or transfer.

At action 944 in the local v14 run, the agent had reached Submit with zero wins. Of 944 controls, 926 fired during input. Extra predictable-path spikes overtook the previous leader 365 of 376 times. Only seven such spikes occurred in 312 post-input decisions. All seven overtook the leader. These are choices, not task successes. The question is when the model explores and what it learns afterward.

### Proposed policy

For each candidate, use normalized forward support P, historical usefulness V, reachable and local novelty N, and effective activation A. Keep r as the exploration fraction. Start with the existing graph features so the first comparison isolates selection.

```text
exploit  = P × (1 + V) / 2
explore  = sqrt(P) × N
recovery = 1 / (1 + A)
score    = recovery × ((1 - r) × exploit + r × explore)
```

Usefulness measures past discovery. Novelty estimates future opportunity. The usefulness floor lets unproven pathways participate. Recovery halves the weight of a fully active node so repetition remains possible. The square root lets weaker supported paths compete for discovery. A candidate with zero support still needs an exploratory impulse.

For the leading predicted continuation, investigate one bounded control impulse driven by

```text
pressure = 1 - P_leader × N_leader
```

Pressure rises when the prediction is weak or the predicted continuation offers little novelty. It falls when a strong prediction leads toward new information. Pressure is a signal, not a firing probability. Specify the probability cap and amplitude before testing, preserve zero noise at r = 0 and check cold starts. Forward support is not calibrated confidence. Low support or low measured novelty could keep pressure high across most of a stream.

### Comparison plan

1. Compare the current scorer with the smaller deterministic equation under the same exploration mechanism. Then change only the impulse rule. Keep compound formation, timing, decay, structural credit, sleep settings, controls and question handling fixed.
2. Use matched starting graphs, seeds and action budgets. Include multiple seeds and report runtime. Keep question labels and benchmark results outside the fixed policy.
3. Compare next-byte accuracy, compression, unique questions passed, tier wins and progress per action. Separate early submissions, idle misses and deliberate submissions. Report exploration attempts and overtakes per decision during and after input.
4. Inspect whether useful compound paths survive sleep and predict successful controls on unfamiliar prompts. Check distinct content reached alongside accuracy. Keep the simpler rule only if it preserves useful behavior across runs.

No new policy was enabled or benchmarked in this session.

## Session 124 · Output memory and the usefulness of predictions

**31 December 2026 · Graph only · activation_use_v13_unified**

[Scoring equation](README.md#graph-scoring-equation) · [Graph design](docs/GRAPH_DESIGN.md) · [Byte trace at action 2,213](docs/reviews/byte-2213.html) · [Output probe](scripts/graph_output_probe.py)

### What we observed

The earlier trace compared live, deferred and v12 decisions. The v12 learner used structural discovery, delayed observation credit, adaptive timing and strict confirmation. The graph also started testing shared representations during sleep. Adaptive activation tails keep infrequent sources with confirmed use active longer. An alternative compound can activate through either constituent. Its outgoing predictions must earn credit independently. Shared successors, shared predecessors, overlapping tails and random pairs compete for the same space. Sleep can pool closely overlapping variable delays and preserves exact adjacency. The dashboard reports proposals, storage, activations, hits and use separately.

At action 11,768 the v12 run had 265 passes, 96 unique questions passed and one win on tier 8, uppercase. External next-byte accuracy rose from 46.7% across the first 10,000 actions to 53.3% in the next 1,768. Random choices rose from 35.5% to 54.7%. The tier mix changed during that comparison. Shared-successor alternatives accounted for 9,131 path credits. There were no timing merges in 58,759 comparisons. Frequent use alone does not demonstrate transfer.

At action 9,360 the agent submitted a single D. At 12,170 it wrote C, continued processing and submitted a longer string. A recurring unsuccessful sequence was suppressActive → appendRandom → appendConnected → submit. The last transition had 108 confirmations in 130 trials in the saved graph at action 12,232. We investigated how a reliable prediction could support an unsuccessful action.

### Controlled checks on the frozen graph at action 12,571

- Under v12, changing the emitted byte from D to x changed 25 forward values through recall. The tested lag-one rows and observed use histories remained identical.
- In 20 forced repetitions without external bytes, all three control transitions gained predictive strength and realized novelty approached zero. Backward use remained unchanged.
- In the first four bytes after Submit, mean discovery was 0.643 for 40 review prompts and 0.632 for 40 unseen prompts. New text did not show a clear early advantage.

### Changes in v13

1. A writer fires once and emits its literal as ordered internal byte ticks in the same world model. Repetitions and compound spans can form temporal paths. A write never replays the preceding buffer. It does not advance the question cursor, count as external prediction accuracy, or generate discovery credit. The worker checks space before each emitted byte. Long writes can cost more time and trigger more pressure sleeps.
2. Confirmed internal transitions can receive realized discovery from the first continuous external read within 16 graph ticks. The strongest confirmed prediction can carry use back 16 edges. Both previously used four. The 0.8 discount remains. Prospective novelty still looks four hops ahead.
3. Exploitation now multiplies focused support by `0.25 + 0.75 × (Q + (1 − Q) × U)`. Q is timing-weighted uncertainty and U is normalized activation use. The experimental 25% floor preserves a route for mature predictions that have earned little use. The raw forward forecast still measures prediction. The optional MLP remains separate. No question labels enter the scorer.

### Verification and next review

We ran 162 isolated regression tests successfully and checked the dashboard JavaScript syntax. The v13 probe forced the same controls and the same two output bytes for both prompt groups, reset transient state before each trajectory, alternated the order and retained learning within the disposable graph. It sampled prompts from the saved question schedule. The local database and checkpoint are excluded from version control.

| Measurement | 40 reviews | 40 unseen prompts |
|---|---:|---:|
| Discovery over bytes 1–4 | 0.638 | 0.625 |
| Discovery over bytes 5–16 | 0.540 | 0.526 |
| Mean Submit use gained | 0.894 | 0.525 |
| Mean total reverse mass gained | 20.02 | 20.66 |

On one repeated prefix, discovery over bytes 5–16 fell from 0.369 to 0.235 by repetition 16. In a separate internal-only phase, 80 actions produced 40 internal ticks, 41,263 edge confirmations, zero external bytes and zero new reverse mass. The graph still learns its own transitions. The new score reduces the influence of mature paths with low use. The probe forced the actions, so it cannot establish whether the agent will choose better ones.

**Open question.** The longer window did not establish a novelty advantage for unseen prompts. On a fresh dashboard run, check whether the agent preserves a correct single byte through Submit, how often extra writes occur, and whether useful control paths transfer across prompts. Compare action throughput, pressure sleeps, external byte accuracy and random choices at equivalent tiers. The existing worker was left untouched. Resuming retains learned graph evidence and resets incompatible scoring histories.

## Session 123 · From discovery to reusable knowledge

**29 December 2026 · Graph only · activation_use_v11** · [Roadmap](ROADMAP.md) · [Review template](docs/review_template.md) · [Technical details](docs/GRAPH_DESIGN.md#development-during-sleep)

### Decision

The central hypothesis is that actions can acquire information that improves later prediction, which in turn helps the agent acquire more useful information. Repeated byte sequences are one form of learning. The stronger test is reuse of a relationship across symbols, tasks or environments. Every review now covers generalization, useful paths versus frequent loops, abstraction and analogy, learnable novelty, and independent reuse of control sequences. Mark unobserved capabilities explicitly.

### Evidence and limitations

On the earlier 30,000-node graph at 32,711 actions, A–N had reached 6/10 frontier wins, 454 passes and 153 unique IDs. A nearby saved snapshot contained 29,636 compounds, including 15,164 with no recorded activation and 24,319 with no activation-use credit. All 5,328 most recently allocated IDs were still present. Survival alone gives weak evidence of useful compression.

A separate fresh run reached the letter tier with 55 unique passes at 2,881 actions. One single-letter response arrived after only 141 of 283 input bytes. That illustrates the difference between format and timing. This run still used a 2,000-action interval and 1.5% node trim. Neither snapshot establishes a gain from faster sleep or transfer across tasks.

### Implementation and operations

- A missing incoming reference for node 30854 stopped the earlier worker. The saved graph at 31,493 actions had 4,038,843 consistent links. On a stale reference during ranking the worker now reconstructs the destination’s reverse index from forward links and retries once. The origin of the mismatch remains unresolved.
- Sleep now gives young structures a declining bonus of up to 5% of remaining retention headroom, with an 8,000-tick half-life. The defaults are 1,000 actions per cycle, 1% learned-node trim, 0.75% outgoing edge trim, 500 decay ticks and at most 100 promotions. Live scoring stays on v11.
- Continuous training defaults on in the dashboard. Automatic sandbox visits remain gated by completion of the control curriculum, then default to 320 actions every 10,000 eligible training actions. Check the active run settings on review.

### Next observation

Compare the same requested role with new byte identities, different wording and a trailing distractor. Follow a candidate graph path from acquisition to later voluntary reuse and check whether it survives sleep. Region-specific scoring is a future comparison against the global equation. First establish whether the graph represents the relationship. No scoring change or live experiment was made for this planning update.

## Session 122 · Structural novelty and repeated exposure

**29 December 2026 · Graph-only v10 · Action 20,985 · [Experiment and data](docs/reviews/novelty-20985.md)**

### Why test discovery separately?

A successful submission opens a new question. An unsuccessful one can also bring in a long stream of bytes. At action 19,229 the v10 graph scored the first 16 bytes of new and review questions almost identically. A longer credit window alone might just average the same weak signal.

### Frozen comparison

The later stopped graph held 30,000 nodes and 3,586,696 edges. We recovered the original pool indices and repeated the comparison with 17 newly exposed questions replaced. In the refreshed sample of 357 new and 357 review bodies, the chance of ranking a new question above a review was 47.6% for v10, 57.2% for prediction surprise and 57.9% for inverse matched length. An exploratory average of surprise and inverse length reached 59.9%. Their mean scores differed by only 0.0103. The full results include the original groups, matched instructions and bootstrap intervals.

### Repeated exposure

Three shuffled passes through 32 new and 32 review bodies updated a private graph in memory. Link rarity fell on all 64 bodies. The full graph had no free slots and sleep was disabled, so matched lengths could not adapt. Equal weighting of surprise, inverse matched length and adjacent link rarity ranked new bodies higher 58.6% of the time in the refreshed sample and fell on 62 of 64 repeated bodies. These are exploratory familiarity results. The test did not measure control learning or curriculum advancement.

### V11 implementation and next observation run

Use that three-way average for discovery on external bytes. Compare bounded multi-byte feedback with the previous single observation for realized novelty on internal transitions. Keep hit counting, the scoring ratio, utility and the four-hop strongest path rule independent of question outcomes. Evaluate first-byte and whole-stream separation, repeated behavior, forced submissions and retention across ordinary sleep on a fresh checkpoint. Keep evaluation groups out of the policy.

The v11 worker now measures discovery before pair creation and edge reinforcement. Strongest-path use stays per byte. For internal hits the realized novelty update uses the mean of the first contiguous external observations in the next four ticks, discounted once for delay to the first byte. There is no separate success reward. All 141 graph regression tests passed. The v10 checkpoint loaded and accepted an isolated byte feed in memory.

On the refreshed frozen sample, the three-way average ranked new bodies higher 53.3% of the time from one byte, 52.3% from four, 55.4% from sixteen and 58.6% from the entire body. The first four bytes showed no improvement over the first byte. The bounded window is experimental. Evaluate it in a fresh run before attributing any improvement to it.

## Session 121 · Last-byte copying and the value of novelty

**28 December 2026 · Graph-only training · Review of activation_use_v8 · Implemented in activation_use_v9**

### What the agent learned

At action 9,445 the run had passed 107 unique questions and earned 8 of 10 wins on the exact uppercase tier. A separate check of the first 14 instruction formats showed that selecting AppendActive immediately after the last byte, with an empty draft and no interfering controls, produces an acceptable byte in every case. The control reads effective activation. An intervening recall or suppression can change the result.

In a rolling sample of 14 completed streams (seven letter, six uppercase and one containing uppercase), the next action was Submit every time. The agent often drafted earlier in the stream. It also demonstrated a more elaborate solution at action 8,432, extracting D with KeepFirst before submitting. These traces establish capability, not a reliable general procedure.

### What survived in the graph

At saved action 9,405 (graph tick 94,682), the following one-tick edges were present. Hits measure predicted activations, including submissions that fail a question.

| Path | Hits / trials | Backward use | Outgoing retention rank |
|---|---:|---:|---:|
| z → Submit | 194 / 249 | 14.45 | 2 |
| Z → Submit | 21 / 39 | 2.24 | 2 |
| KeepLast → Submit | 9 / 111 | 3.79 | 2 |

The graph had no surviving one-tick link from z or Z to AppendActive, or from AppendActive to Submit. All 896 incoming slots were occupied for both controls. The snapshot cannot tell us whether the absent links were never learned or were displaced. The lowercase z → Submit edge dates to tick 17,792 and survived multiple sleeps.

### Why the short route can dominate

Both a pass and a miss lead to more text. Submitting immediately can predict that transition reliably. Under v8 a confirmed path received (0.5 + 0.5 × novelty) × 0.8^hop. Familiar transitions earned at least half the maximum at the same depth. Each additional hop reduced credit again. Review text can also be novel, so novelty alone cannot guarantee curriculum progress.

### Moderate experiment

Keep forecast hits, trials and connection strength independent of exploration value. The stronger alternatives discussed were pure squared novelty, multiplying novelty by prediction surprise, and moving the recency, unfamiliarity and uncertainty weights from 45/35/20 to 20/45/35. Start between those settings and the baseline.

- Use 32.5% inverse recency, 40% lifetime unfamiliarity and 27.5% outgoing uncertainty. Candidate recovery still handles immediate recency.
- Blend linear and squared novelty equally. Give unexpected observations a small bonus proportional to novelty × (1 − novelty) × (1 − prior byte support), scaled by 0.15. Support is graph evidence, not a calibrated probability.
- Use the resulting bounded value for the existing realized novelty signal in selection. Give confirmed paths a 25% credit floor plus 75% of that value. Keep four hops and the 0.8 discount. Preserve the strongest confirmed path rule.
- Keep the control set, sampling, exploration ratio and sleep rules unchanged. No answer labels, prompt inspection, external rewards or added model tables.

### Implementation and verification

The graph-only worker now applies these settings in training and sandbox. Version v9 resets incompatible score histories and preserves existing graph data and use totals on resume. The local graph regression suite passed 136 tests. The pre-change run reached A–N. Live performance of v9 remains to be evaluated.

### What to observe

Compare a fresh run at similar action counts and graph occupancy. Look for final-byte → AppendActive → Submit, correct single-byte drafts, fewer empty submissions, repeated wins across different terminal bytes, and survival of these paths across sleep. Compare random-choice share, review accuracy and actions per second. Watch for attraction to unpredictable text with little reusable structure. These are evaluation questions, not training inputs.

## Session 120 · Control impulses and working memory

**27 December 2026 · Graph-only training and sandbox · Local implementation `impulse_v2` · Live benchmark pending**

The model can now revisit a prompt, change which sources are active, manipulate individual bytes, store intermediate results and submit a draft using 24 controls. Each control fires a graph node. Its effects change the evidence available for the next decision. The research question is whether these local changes can organize into useful procedures through experience.

### Why Scan dominated the previous run

The model was on the digit tier, reviewing a 144-byte **write** question. The review only required writing something after reading the prompt. At action 701 the worker stopped at step 28 of 30. The buffer was empty. Each Scan had been taking roughly seven seconds.

| Snapshot near action 696 | Observed |
|---|---:|
| Scan forward support | 946.32 |
| BackHalf forward support | 39.60 |
| All eligible support | 988.98 |
| Scan share | 95.7% |
| Scan activation after replay | 0.109 |
| Repetition pressure on consecutive checks | about 0.074 |
| Extra adaptive spikes across the run | 4 |

Scan replayed all 144 bytes. With a 45-tick half-life, its own trace fell to `2^(-144/45) ≈ 0.109` before the next choice. Each replay restored much of the same context while making Scan look rested. At that pressure, Session 119's adaptive probability rose from 0.100% to only 0.105% per competing control. Increasing exploration globally would also disturb decisions where the model was already making progress.

**The change** is to separate the time spent processing bytes from the time since an actuator fired. Scan also advances through the observed text one span at a time. Reading a familiar 144-byte prompt again now requires a series of decisions, each of which gives another control a chance to win.

### What a control can change

| Resource | Role and lifetime |
|---|---|
| Observed prefix | External bytes received so far. Neither Scan nor FocusSpan can look ahead. |
| Graph | Byte, control, state and compound nodes connected by learned directional edges. A recalled literal becomes a source of future predictions. |
| Focus | A temporary preference used by writeText. Recall and suppression also change which sources vote in the graph. |
| Stage | A working sequence of bytes. Staging alone writes nothing to the answer. |
| Tape | A sparse row of byte cells with a movable head. Unwritten cells contain zero. |
| Buffer | The draft that Submit sends to the environment. |

A new question or page clears the stage, focus, tape, scan cursor and draft. The graph retains learned connections. The control traces continue across rounds within a reader and reset when the reader is initialized. Four existing observation nodes report whether the stage and buffer are empty. They cannot win action selection.

### All 24 active controls

Names match the dashboard. The same selector serves training and sandbox. Older inactive control IDs remain readable in saved graphs. Recognizing a compound containing controls can raise their potential, but every action must win its own decision.

#### Broad controls · Change the sources of activation

| Control | Operation | Practical use |
|---|---|---|
| `scan` | From the cursor, stage and recall the longest known span up to eight bytes, falling back to one byte. Advance and wrap at the observed end. | Revisit text in order in one graph tick per span. |
| `spread` | Follow links at lags 1–6 from four strong literal sources. Recall up to eight neighbors ranked by positive potential. | Bring related continuations into the next decision. |
| `gate` | Suppress active literals below their mean activation and focus up to 32 of the remaining literals. | Reduce competition from weaker context. |
| `promoteRandom` | Uniformly sample an active literal, focus it and refresh its activation. | Give a fading source another opportunity to drive a prediction. |

#### Sequence controls · Choose a representation

| Control | Operation | Practical use |
|---|---|---|
| `focusSpan` | Pick a random endpoint in the observed input. Stage and recall the longest known suffix up to eight bytes ending there. | Jump to an earlier region without walking the cursor. |
| `decompose` | Stage a span and reactivate its distinct bytes together. | Make the constituents of a compound available individually. |
| `writeText` | Stage and recall the strongest positively focused literal, falling back to a recent literal. | Inspect or edit a candidate before adding it to the draft. |
| `writeSequence` | Emit the highest-scoring positive literal chunk. Fall back to a predicted byte or recent literal. | Write a learned multi-byte pattern in one action. |
| `writeTop` | Emit the highest-scoring positive byte, falling back to the last byte of a recent literal. | Make a precision prediction even when a longer chunk ranks higher. |

#### Byte controls · Select a symbol

For Decompose, FirstByte, LastByte, Isolate and WriteByte, an empty stage allows a fallback to a recent active association's literal content, then to a recent literal. Association expansion reads at most 32 bytes and never executes embedded controls.

| Control | Operation | Practical use |
|---|---|---|
| `firstByte` | Keep and recall the first byte. | Extract a prefix symbol. |
| `lastByte` | Keep and recall the final byte. | Extract a suffix symbol. |
| `isolate` | Sample a byte position, suppress other constituent values and recall the chosen byte. | Separate a candidate from a competing group. |
| `writeByte` | Copy the first staged byte into the buffer without consuming the stage. With no stage, rank the available constituents. | Reuse a symbol or write it several times. |
| `selectRandom` | Emit a sampled positive-scoring byte from the top quarter of candidates, considering at least eight when available. Fall back to the last observed byte. | Explore an alternative output directly. |

#### Tape controls · Keep intermediate results

Each operation focuses and recalls its resulting byte. A tape read can therefore activate a learned pathway to another control. The head starts at cell 0 and can move in either direction.

| Control | Operation | Practical use |
|---|---|---|
| `moveLeft` | Decrement the head position and read that cell into the stage. | Return to earlier work or open a cell left of zero. |
| `moveRight` | Increment the head position and read that cell into the stage. | Advance or retrieve a saved value. |
| `storeByte` | Store the first staged byte at the head and retain just that byte in the stage. Storing zero releases the cell. | Preserve a value while attention moves elsewhere. |
| `incrementByte` | Add one to the first staged byte modulo 256. The tape changes only on StoreByte. | Transform a symbol or advance a counter. |

#### Buffer controls · Build and deliver a draft

| Control | Operation | Practical use |
|---|---|---|
| `appendText` | Append the whole stage and empty it. | Commit a prepared span to the draft. |
| `backspace` | Remove the last byte and recall the newly exposed one, if present. | Correct a suffix. |
| `frontHalf` | Keep the first half, including an odd middle byte. | Narrow a draft toward its beginning. |
| `backHalf` | Keep the second half, excluding an odd middle byte. | Discard a prefix. Both half edits recall distinct bytes from the last six retained positions. |
| `clear` | Clear the buffer, stage and focus. Preserve tape and scan position. | Restart a draft while retaining intermediate work. |
| `submit` | Send the buffer to the environment. | Attempt a training answer or an exact offered sandbox command. |

### Walkthrough 1 · Extract one digit

Suppose the full prompt has arrived and the graph knows the span `5 6 7`. This is one possible path, with no rule that identifies the correct character for the model.

| Action | Stage | Buffer | Effect on the next decision |
|---|---|---|---|
| focusSpan, landing on the final 7 | `5 6 7` | empty | The span becomes an active source. |
| lastByte | `7` | empty | The byte 7 can drive its outgoing edges. |
| writeByte | `7` | `7` | The graph receives the emitted byte and observes a nonempty draft. |
| submit | — | sends `7` | The digit evaluator accepts one ASCII digit after the complete prompt. |

AppendText could replace WriteByte at step three. Both produce the same draft here. They leave different stage states, so the next control can receive different evidence. A Clear before Submit would still destroy the answer. The controller has to learn that distinction.

### Walkthrough 2 · Retrieve a value after changing focus

Begin with ASCII Z staged. A blank tape cell holds byte 0, which differs from ASCII digit 0 (byte 48).

| Action | Head | Staged byte | Stored cells |
|---|---:|---|---|
| storeByte | 0 | 90 (Z) | cell 0 holds 90 |
| moveLeft | −1 | 0 | cell 0 holds 90 |
| incrementByte | −1 | 1 | cell 0 holds 90 |
| storeByte | −1 | 1 | cells −1 and 0 hold 1 and 90 |
| moveRight | 0 | 90 (Z) | unchanged |
| writeByte | 0 | 90 (Z) | unchanged, draft now contains Z |

In a separate isolated test, two manually supplied edges connected byte 0 to Scan and byte 255 to Submit. With exploration off, reading the two symbols selected the corresponding controls. This establishes a mechanism for conditional action selection. Whether an agent can discover reliable branching procedures unaided remains open. A finite graph, per-round tape reset and 30-action budget also limit the current system. We have no proof of Turing completeness.

### How impulses change the score

The following equations describe the positive half-life streaming configuration. They apply to controls in both environments.

**Two clocks.** Graph time advances with each control and each processed byte. It drives lag matching, edge updates and ordinary activation decay. Impulse time advances once per external byte or control. Internally emitted bytes still update the graph, but cannot age the writer's own impulse. Recalled sources share the action tick.

**Recovery and repeated use.** Let `d` be elapsed impulse ticks since a control fired and `H` the configured activation half-life. A never-used control has zero impulse trace and load. At each firing, decay that control's previous load and add one. Between firings, evaluate the load at the current impulse time.

```text
trace       = 2^(-d/H)
load        = load_at_last_fire × 2^(-d/4)
activation  = max(graph_activation, trace)
inhibition  = temporal_inhibition + max(0, load − 1)
recovery    = 0.10 + 0.90 × (1 − activation)
```

The first use adds no extra inhibition. Four consecutive uses produce loads of approximately 1.00, 1.84, 2.55 and 3.14. The fourth adds about 2.14 to inhibition. The four-impulse half-life is an experimental setting. It permits repeated actions such as writing a doubled letter while reducing the appeal of a sustained loop.

**Deterministic potential.** Support is the summed forward evidence arriving through the graph. Novelty estimates the unfamiliarity reachable along downstream edges over four hops.

```text
evidence  = ln(1 + support) / (1 + ln(1 + inhibition))
P         = evidence × (1 + downstream_novelty) × recovery
score     = P / (1 + P)
threshold = max(2/3, historical_mean + 3 × sample_standard_deviation)
```

Each control tracks its own deterministic score history. The threshold uses prior observations, with a standard deviation of one until there are two samples. Older checkpoints retain learned graph data and restart threshold statistics when migrating to `impulse_v2`.

**Exploration.** Find the leading eligible control before noise. Its share of forward support estimates predictability. If eligible support sums to zero, pressure is zero.

```text
pressure = leader_support_share × leader_activation × (1 − leader_downstream_novelty)
leader_spike_probability = 0.001
alternative_spike_probability = 0.001 + 0.009 × pressure²
```

With exploration enabled, the model can also vary factor exponents and apply jitter of up to ±5% of each threshold. Independent spikes add one to two times the larger of the score scale and that control's threshold. The same explored scores govern qualification and selection. A spike may lose. The deterministic ranking remains available for comparison.

**Eligibility and timing.** Scan and FocusSpan need observed input. Backspace needs a draft, and half edits need two bytes. AppendText, StoreByte and IncrementByte require a stage. A one-byte stage excludes FirstByte, LastByte and Isolate. Clear needs something in the draft, stage or focus. Other operations can still find little useful evidence. No eligibility check reads the expected answer.

If no candidate qualifies while input remains, the model reads another byte. At the end of input it can select among eligible controls even when none clears threshold. Submit remains legal throughout. Early training submissions fail. After full input, introductory control and write tiers can pass on the action itself. Otherwise the round forces submission at 30 controls if still open.

### Where learning occurs

An action changes the active sources, draft or scratch state. These changes alter the next score calculation. As events recur, the graph updates directional edges, forecast statistics and compound patterns. Sleep can remove weak patterns. A successful action may expose new observations, which can change the novelty reachable from earlier nodes.

The scoring coefficients remain hand-set. A recurring sequence can predict itself accurately and still fail the task. The central experiment is whether access to new observations, combined with inhibition and exploration, makes productive paths more persistent than unproductive ones.

### Verification and next benchmark

**103 local tests passed.** The checks covered single-tick Scan on a 144-byte input, internal output preserving actuator recency, falling scores for repeated Scan at fixed support, tape reads and writes, wraparound, reset, conditional selection, controller eligibility, scheduling and checkpoint handling. The tape test also exposed a non-streaming noise offset when exploration was disabled. That path was corrected.

**Next comparison.** Use a fresh 25,000-node checkpoint with the same 45-tick half-life. Compare equal action windows and report elapsed time separately.

1. Track actions per second, external bytes per action, consecutive Scans and rounds reaching the forced-submit limit.
2. Compare digit wins per attempt, voluntary wins, actions between wins and the frequency of Clear followed by Submit.
3. Compare interruption and early-submission rates. A faster loop could still waste the same number of actions.
4. Inspect mean pressure (`pressure_sum / pressure_checks`), adaptive spikes and random choices separately. They measure pressure, additional spike draws and changed winners respectively.
5. Inspect successful sequences for tape reads followed by useful actions. Tape use alone does not demonstrate learning.

**Implementation map.** The local experiment spans `src/environments/graph_controls.py` (operations and eligibility), `src/environments/graph_reading.py` (stream and submission timing), `src/world_model/potential.py` (impulse history and writers), `src/world_model/activation_tail.py` (scoring and exploration) and `scripts/graph_run.py` (checkpoint and status reporting). This session publishes the design and test record. The live performance comparison is pending.

## Session 119 · 27 December 2026 · Adaptive exploration during repeated control sequences

**Baseline.** The 25,000-node bounded-score run reached 3/10 digit wins at action 5,552. Its last digit win came at action 3,208. Eight of nine recent digit attempts ended in Clear → Submit, erasing the buffer. Across the first 251 digit rounds, noise changed 894 of 3,700 decisions. All three wins included a changed choice, but so did 239 of 251 rounds. Two wins came from the 30-action limit. The trace suggests that different paths can converge on the same unsuccessful ending.

**Local experiment prepared for dashboard testing.** Use the deterministic leading eligible control's share of total eligible forward support as a context-dependent predictability estimate. This is a proxy for repetition. A single dominant transition can also raise it. Use the existing exponential activation trace and normalized four-hop downstream novelty.

    pressure = support_share × activation × (1 − downstream_novelty)
    alternative_spike_probability = 0.001 + 0.009 × pressure²

Zero support leaves the baseline intact. The leader retains its 0.1% spike chance. Alternatives independently receive 0.1–1% per streaming check before threshold evaluation. With 20 controls the probability of any spike ranges from 1.98% to 17.47%. Spike amplitude, ±5% jitter, deterministic scoring, waiting and submission rules stay unchanged. No labels, buffer inspection or failure counters enter the calculation. High downstream novelty dampens disruption of potentially productive routines.

**Verification and next comparison.** 98 local tests passed. The benchmark is pending. Start a new graph-only worker with the same 25,000-node settings. Compare digit wins per round, voluntary wins, Clear → Submit frequency, early submissions and actions between wins at comparable action counts. Check pressure_sum / pressure_checks and adaptive_spikes in graph stats. Extra spikes count draws, including those that lose. Watch for increased interruptions while reading. This log records the local experiment ahead of the code release.

## Session 118 · 26 December 2026 · Hierarchical graph recognition and retention

**Research question.** Can recurring patterns of bytes, actions and internal states make productive controls more likely as the graph fills up?

**Finding.** In a saved graph at 5,923 actions, 12,522 of 13,506 associations could never match because the old matcher required a primary byte or control at the endpoint. References from those associations alone protected 2,221 constituents. This made graph growth a poor proxy for usable memory.

**Changes.** Associations now recognize nested patterns and contribute to individual control scores. They cannot execute a sequence. Learned constituents compete independently at sleep. Missing constituents leave dormant associations. Forecast hits and misses now influence selection and retention alongside connection strength, age and use. The ±3 lag tolerance groups similar observations. It does not restrict compounds to three ticks. See the [architecture](docs/ARCHITECTURE_SPEC.md) and [formulas](docs/GRAPH_DESIGN.md).

Graph only opens first. Training and sandbox share control scoring, draft operations and state observations. The curriculum adds A–N and M–Z before exact N. The dashboard separates total passes, distinct questions and frontier wins, shows successful control traces and compares winners before and after noise.

**Baseline before the recognition update.** At 13,236 actions the worker recorded 277 passes in 1,009 submissions (27.5%), 187 raw byte exits and 10,257 changed winners in 13,236 paired decisions (77.5%). The frontier was uppercase while the displayed review was letter. Settings were 20,000 nodes, edge cap 384, half-life 45 ticks, formation threshold 4 and 1.5% trimming every 2,000 actions.

**Verification.** 55 isolated tests passed. A short in-memory check on a saved graph recorded 318 hits in 4,430 association forecasts, including 5 in 199 forecasts to controls. This verifies that the route is active. It cannot establish improvement over the baseline. The running worker needs a stop and save followed by resume to load the changes.

**Next comparison.** Hold settings fixed. Across successive sleep intervals, compare association forecasts to controls with other sources predicting controls. Within the same tier or sandbox page, compare successful rounds, distinct new questions or pages reached per 1,000 actions and the share of winners changed by noise. Check whether dormant associations accumulate. A rising hit rate with flat exploration could indicate a predictable loop.

## Session 117 · 25 December 2026 · Tiered curriculum, scoring fixes, tier advancement

**Scope.** Fix model stuck in endless loops — redesign question flow with tiered curriculum, fix scoring that produced pure noise, fix tier advancement that never progressed.

### Tiered Curriculum System

Replaced flat question pool with 21-tier difficulty progression (`scripts/graph_stages.py`):

```
control → submit → write → nonempty → byte → multibyte → digit → letter →
upper → containsUpper → containsN → N → NE → NEX → NEXT →
copy1 → copy2 → copyAnswer → predict1 → predict2 → answer
```

Each tier has 10 required slots with random feed text from the question bank. The `Factoids` class (`src/environments/graph_reading.py`) manages slots, seen/passed tracking, and tier advancement:

- **Correct on new required slot**: mark passed, increment wins, check tier completion
- **All 10 required passed**: advance to next tier, create 10 new required slots
- **Correct on review slot**: create bonus slot with fresh text (no tier advancement)
- **Wrong answer**: jump to random slot from seen pool
- **Non-control selected**: treated as wrong answer (byte escape), skip question

### Question Flow Redesign

`Reader.step()` rewritten with two paths:

1. **Non-control selected** = wrong answer. Fire the byte, skip to a random seen question. Tracked as `byte_answers`.
2. **Control selected** = program step. Execute the control, continue building answer. 30-step cap (`STEP_CAP`) triggers forced submit. No blocked controls — all always selectable, fail silently if prerequisites unmet.

### Scoring Fix: fire_freq Persistence

**Root cause found**: `ActivationTail._freq_map` (fire frequency persistence across `clear()` calls) was never saved to disk in `graph_run.py`. Every load started with empty `_freq_map` → `fire_freq=0` for all nodes → `inv_freq=1.0` everywhere → base score clamped to 1.0 for everything → pure uniform noise selection.

**Three fixes applied:**

| Fix | File | Effect |
|-----|------|--------|
| Persist `_freq_map`, `_avg_map`, `_avg_incoming_map` | `scripts/graph_run.py` save/load | fire_freq survives restart |
| Bootstrap from use counts on old graphs | `scripts/graph_run.py` load | Immediate values without fresh start |
| Normalize base instead of clamp | `activation_tail.py` candidates() | `base /= max` preserves relative signal |

Before: `np.clip(base, 0, 1)` destroyed differentiation (fwd=1.0 + inv=0.5 → 1.5 → clamped to 1.0, same as fwd=0.5 + inv=0.5 → 1.0). Now: normalization maps to [0,1] preserving proportional differences.

### Tier Advancement Fix

Correct answers always created a new bonus slot and jumped to it, never returning to unpassed required slots. The model endlessly chained bonus slots on easy tiers (control, submit) without completing the 10 required. Fixed: after correct answer, next question is a random unpassed required slot if any remain. Bonus slots only created when all required are passed.

### Reverse Index for Edge Eviction

`_evict_weakest_incoming()` was scanning all 75k rows (O(all_edges)) to find incoming edges for a single node. Added `in_edges[dest] → {(source, lag)}` reverse index for O(incoming) eviction. Maintained in `connect()`, `sleep()`, and `load()`.

### Rename: fanout → edge_cap

Renamed throughout: `potential.py`, `graph_run.py`, `graph_job.py`, `graph_run.js`, `index.html`. Load migration handles old `fanout` key.

### Selection Pool Filtering

`select()` now filters to `i < BASE` — only bytes (0-255) and controls (256-275). Chunks and events (~1500 nodes) contributed to forward potential but were competing in selection, diluting control probability from ~33% to ~1.3%.

### Results

| Metric | Before | After |
|--------|--------|-------|
| Throughput | 0.06 actions/sec | 6.1 actions/sec |
| Control selection % | ~1.3% (noise) | 96% |
| Dead controls | Most monopolized | All 20 active, even distribution |
| Tier advancement | Stuck at tier 1 | Reached tier 5 (`byte`) in 40 min |
| Forced submits | N/A | 5 / 14,655 actions |

**Live run after fixes** (13,930 actions, 40 min):

| KPI | Value |
|-----|-------|
| Stage | `byte` (tier 5/21) |
| Submit accuracy | 11.4% (116/1018) |
| Unique passed | 48 slots |
| Seen pool | 50 |
| Non-empty submits | 50% |
| Byte escapes | 4.2% of actions |

Accuracy declined from 14.1% (10K window) to 5.6% (current partial) as the `byte` tier requires exactly 1 byte — harder than earlier tiers that accept any submit.

### Files Changed

- `src/environments/graph_reading.py` — Factoids tiered curriculum, Reader step rewrite
- `src/environments/graph_controls.py` — blocked() returns empty set
- `src/world_model/activation_tail.py` — normalize instead of clamp, fire_freq fix
- `src/world_model/potential.py` — reverse index, edge_cap rename, selection filtering
- `scripts/graph_stages.py` — 21 tiers, SLOTS_PER_TIER, accepts()
- `scripts/graph_run.py` — save/load memory maps, bootstrap, edge_cap migration
- `scripts/test_graph_curriculum.py` — 12 tests for tiered curriculum
- `dashboard/graph_run.js` — new KPIs, fanout→edge_cap
- `dashboard/graph_job.py` — fanout→edge_cap
- `dashboard/index.html` — fanout→edge_cap label

**Next session:** Monitor `byte` tier learning. Trace successful vs failed 1-byte submissions to see if productive control sequences emerge. Check whether cs_incoming on controls grows over time (indicates learned contextual patterns).

---

## Session 116 · 23 December 2026 · Rich edge activation, control scoring and organic selection

**Scope.** Port edge-level activation mechanics from the prior token-graph world model into the graph-only PotentialGraph learner. Diagnose and fix the near-zero organic control selection rate that kept unique question passes stuck at 56-58.

### Architecture: Rich Edge Format

Edges in `PotentialGraph.rows` changed from bare integer counts to four-field lists:

```
[weight, recency, connection_strength, edge_activation]
 _EW=0   _ER=1   _EC=2               _EA=3
```

- **weight** (`_EW`): Accumulated co-occurrence count. Incremented by 1.0 each time source and destination co-occur within the lag window.
- **recency** (`_ER`): 0-1 value, decays at 0.99 per step during `decay_edges()`. Reset to 1.0 on co-occurrence.
- **connection_strength** (`_EC`): Count of times this edge successfully propagated activation (fired). Self-reinforcing — edges that fire become stronger candidates for future firing.
- **edge_activation** (`_EA`): Current firing level. Set to 1.0 on co-occurrence, decays at the node activation decay rate (tied to half-life). Edges fire when `ea > adaptive_threshold`.

New edges are created as `[1.0, 1.0, 0.0, 1.0]` — born with full recency and activation, zero connection strength. The `ew()` helper extracts weight from either format for backward compatibility with saved checkpoints.

### Edge Firing and Spreading Activation

`ActivationTail.step()` implements edge-driven signal propagation with three phases:

1. **Direct activation**: Current-tick nodes get activation += 1.0.
2. **Edge-driven propagation**: For each lagged source, edges whose `ea > fire_threshold` contribute boosted signal. The boost is `ea * cs_factor` where `cs_factor = min(1.0, 0.5 + cs * 0.1)` — new edges start at 0.5x, ramping to 1.0x at cs=5+. Fired edges increment their `_EC` and the destination's `cs_incoming` accumulator. Edges below threshold still contribute base signal without boost.
3. **Hop-2 spreading**: Top-8 activated destinations spread through their lag-1 edges at 0.5 decay, extending the graph's reach beyond direct neighbors.

**Adaptive firing threshold**: `fire_threshold = 0.01 + 0.09 * pressure` where pressure ramps from 0 at 80% edge capacity to 1 at 100%. This solved the original bootstrapping barrier — at 1.9% fire rate before the fix, 86.9% after.

**IDF normalization**: Each edge signal is weighted by `log(1+w) / sqrt(freq_src * freq_dst)`, dampening high-frequency node pairs and amplifying rare associations.

### Multi-Factor Sleep Trimming

`PotentialGraph.sleep()` trims edges only when ALL four conditions hold:

```python
stale = (w < threshold and edge[_ER] < threshold
         and edge[_EC] < 3 and edge[_EA] < threshold)
```

Where `threshold = 0.08 + 0.12 * pressure`. This protects edges that have proven useful (high cs) or are recently active (high ea/recency), even if their raw weight is low. Node removal uses the existing 0.5% lowest-use policy with referential integrity.

### Target Selection: Four-Factor Scoring

`ActivationTail.candidates()` scores each node with four additive terms:

1. **Potential**: Signal above running EMA average (contextual relevance).
2. **Inverse recency**: `1 - exp((last_use - clock) / 128)` — unused nodes score higher.
3. **Path score**: For nodes with positive signal, sum edge-weighted activation from lag-1 neighbors. Boosts nodes on the path between context and target.
4. **Control cs boost** (new): Control nodes receive `log(1 + cs_incoming) * 0.3` where `cs_incoming` is a decaying accumulator of edge firings into that node. Decays at the same rate as signal (half-life driven), stabilizing at a steady state proportional to recent firing frequency.

The control cs boost addresses the structural scoring gap: controls had ~2K incoming edges (w_total ~3K) while common bytes had 3-10K edges (w_total 40-214K). Even with IDF normalization, byte signal volume overwhelmed controls. The cs boost gives controls credit for their high connection strength without inflating byte scores.

### Control Selection Mechanism

18 active controls in 4 groups (Broad, Sequence, Byte, Buffer). Selection uses a spike mechanism: with probability `spontaneous` (15%), all active controls receive a random boost of `2 * peak * age * random()`. Controls selected via spike are "assisted"; those winning without a spike are "organic". The organic rate is the primary metric for whether the graph's learned associations can drive control selection independently.

### Diagnostic State at 125K Actions / 58 Passes

| Metric | Value |
|--------|------:|
| Nodes | 19,217 / 46,000 |
| Edges | 1,200,000 / 1,200,000 (at capacity) |
| Clock | 455,304 |
| Fire rate | 78.9% |
| cs_nonzero | 947,379 |
| cs_max | 50,973 |
| ea_live (>0.01) | 18,549 |
| ctrl_edges | 75,058 |
| ctrl_cs_total | 2,770,493 |
| Organic rate | 4.6% (903 / 19,774) |
| Unique passes | 58 |

| Control | Total | Assisted | Organic |
|---------|------:|---------:|--------:|
| writeSequence | 1,426 | 982 | 444 |
| writeByte | 1,230 | 1,052 | 178 |
| appendText | 973 | 935 | 38 |
| decompose | 1,107 | 1,078 | 29 |
| isolate | 1,145 | 1,116 | 29 |
| focusSpan | 1,136 | 1,109 | 27 |
| writeTop | 1,142 | 1,117 | 25 |
| lastByte | 1,126 | 1,103 | 23 |
| frontHalf | 794 | 772 | 22 |
| backHalf | 830 | 816 | 14 |
| scan | 1,321 | 1,308 | 13 |
| submit | 1,349 | 1,338 | 11 |
| writeText | 1,142 | 1,133 | 9 |
| clear | 900 | 891 | 9 |
| backspace | 846 | 836 | 10 |
| spread | 1,105 | 1,097 | 8 |
| gate | 1,079 | 1,071 | 8 |
| firstByte | 1,123 | 1,117 | 6 |

**Interpretation.** writeSequence and writeByte have the highest organic counts, consistent with their higher edge weights (13.6K and 9.8K respectively). The remaining controls have negligible organic selection. The cs boost mechanism targets this gap — projected steady-state boost of +1.0 to +1.6 for active controls should close the ~1-point gap vs byte scores (2.4-2.9).

### Dashboard Additions

- Organic control counts per control in the control table
- Edge health KPI cards: fire rate, cs_nonzero, cs_max, ea_live, ctrl_edges, ctrl_cs_total
- Organic summary line with total organic/assisted counts and percentage

### Files Changed

- `src/world_model/potential.py` — Rich edge format, `connect()`, `decay_edges()`, `sleep()` multi-factor trimming, `ew()` helper, `_pressure_fn()` re-export
- `src/world_model/activation_tail.py` — IDF normalization, edge firing with adaptive threshold, 2-hop spreading, `cs_incoming` decaying accumulator, control cs boost in `candidates()`
- `src/environments/graph_controls.py` — Updated `fanout()`, `route()`, `query()` for `ew()` edge weight extraction
- `scripts/graph_run.py` — Backward-compatible edge loading, `edge_health()` diagnostics, organic tracking
- `scripts/test_graph_controls.py` — Updated sleep trim test for rich edges, added stale-edge trimming verification
- `dashboard/graph_run.js` — Edge health KPIs, organic columns, control table updates
- `dashboard/index.html` — Graph tab with controls form, KPI cards, activity windows, control table
- `dashboard/serve.py` — `/graph-run` GET/POST routes

### Key Decisions

1. **ea=1.0 on co-occurrence** — Edge activation is set to maximum on every co-occurrence, not incrementally built. This solved the bootstrapping barrier where new edges could never reach the firing threshold.
2. **Adaptive threshold** — Firing threshold scales with edge pressure (0.01 sparse to 0.10 at capacity). Sparse graphs let edges fire freely to build cs; crowded graphs require stronger evidence.
3. **cs_incoming decays with signal** — Prevents unbounded accumulation. Steady state is proportional to recent firing frequency, giving controls a contextually appropriate boost.
4. **Control boost is log-scaled** — `log(1 + cs_incoming) * 0.3` prevents runaway scores while providing enough lift (+1.0 to +1.6) to compete with byte signal volume.

**Next session.** Check organic rate and unique passes after the cs boost has ramped up (~5K+ actions). If organic rate reaches 10-15%, the mechanism is working. If passes increase, consider reducing spike rate. If not, investigate whether the boost coefficient (0.3) needs tuning or whether edge splitting (context-aware parallel edges) is needed.

## Session 115 · 21 December 2026 · Encoded context, sparse rewards and dashboard priorities

- The shared encoder reads all active nodes and directed links, including splits, then compresses through 2,048, 512 and 128 units. Both fresh checkpoint paths use it. The answer scorer retains its own encoder. Earlier checkpoints keep their original reader.
- Sampled observations use TextProd controls and exact submission. A literal space can start a draft. The [byte readout audit](docs/reviews/2026-12-20-byte-readout.md) and [sparse reward diagnostic](scripts/audit_sparse_reward.py) cover separate stages of this work.
- On a disposable E820 copy, 15 of 1,200 sampled predictions succeeded. Only five successful sequences received positive summed forecast-based credit. Of 234 space targets, none succeeded. The bounded rule got the reinforcement direction right on five held-out hits. That checks credit assignment only. Long-term improvement remains unproven.
- Fresh checkpoints use [confirmed payouts and relative value](docs/ARCHITECTURE_SPEC.md#self-tests-on-new-encoded-runs). A hit earns 3.5 to 5.25 points and a miss earns zero. Bounded value feedback and separate small updates protect the direction of credit. The prior run through E764 averaged 12.11% TextProd accuracy over its final 100 epochs and 23/953 self-test hits overall.
- The [starting library](docs/experience-pretraining.md) prioritizes recent compatible examples within 6,000 prompts and 2 GiB of tensor payload. Dashboard checkpoint creation now polls a background job.
- Overview and Training prioritize next-byte accuracy and avg composite score. At E70 the new sparse run recorded 2/85 hits (2.35%), a 6.670 composite score, seven earned points and zero novelty bonuses. The two completed sandbox panels each retained 6/100 exact hits before and after. This is an early reference for the new run.
- Verification included 257 Python tests, an isolated two-epoch checkpoint reload, JavaScript syntax checks and dashboard metric checks. Checkpoints, databases, library tensors and live logs stay local.

## Session 114 · 20 December 2026 · Persistent next-byte self-tests and lifetime accuracy

**Scope.** Publish the accumulated local source, dashboard, tests and project notes through the persistent reader update. Training and evaluation remain separate. The [sandbox-only milestone](docs/SANDBOX_ONLY.md) is still planned.

- Added gated sandbox file creation and restricted Python execution with shared cooldowns, per-session limits and bounded storage. See [file controls](docs/SANDBOX_ONLY.md#does-the-agent-need-a-file-control).
- The earlier confidence head forecast familiarity changes. In a diagnostic copy at E640 its correlation with its own target was +0.618, compared with +0.047 for submission correctness. A drop in reward alignment followed the E625 sandbox session. Causation was not established.
- Retargeted confidence and reward to sampled prediction success, novelty to relative familiarity and value to a single cumulative hit fraction. Ordinary question rewards continue to train the policy. Sandbox action credit incorporates expected and observed accuracy changes and a small discovery bonus.
- Replaced isolated 32-byte graph reconstruction with [persistent prefix reads](docs/ARCHITECTURE_SPEC.md#sparse-next-byte-self-tests) on training, replenishment and automatic sandbox exposures. The reader uses the existing graph and the already revealed prefix. It leaves no speculative graph writes. Lifetime hit counts carry forward. The dashboard separates calibration series by reader.
- Validation passed all 245 Python tests and the inline dashboard JavaScript syntax check. Tests covered prompt and media ordering, suffix independence, context beyond 32 bytes, learned edges, live activation, both graph encoders and graph isolation. A disposable copy of the new E20 checkpoint completed E21, with 19 prior tests and one new miss. This verifies operation only. Compare calibration and actual hit rate after more samples before claiming a performance gain.

## Session 113 · 20 December 2026 · Sandbox-only learning is the next major milestone

**Decision.** Test whether sandbox experience alone improves unseen-task accuracy after initialization, and whether learned skills survive consolidation and restart. [Experiment and decision criteria](docs/SANDBOX_ONLY.md) · [Current local specification](docs/ARCHITECTURE_SPEC.md) · [Roadmap](ROADMAP.md)

### Changes since Session 112

- Restored uniform random sampling with replacement across valid active TextProd questions. Tiers remain balanced for review. Uniform selection began at E141 of the preceding run and was active from the start of the run below.
- Replaced the World Model reset shortcut with an additive feed. Fresh checkpoints automatically use saved sources before optional library fitting. Graph exposure and example fitting remain separate operations. The earlier E2270 run started with zero graph nodes. Its later corpus replenishment was a separate process.
- Introduced [sparse next-byte feedback](docs/ARCHITECTURE_SPEC.md#sparse-next-byte-self-tests) in ordinary collection, corpus replenishment and automatic sandbox reading. The shared network predicts before reveal and gets a bounded update from the revealed byte. The dashboard tracks hit rate, calibration and paired head correlations.
- Verified the local implementation with 227 passing tests, including isolated evaluation, restart continuity and sandbox commit versus timeout. This Git update publishes documentation only. Some desktop implementation files remain ahead of the remote code.

### Mixed training baseline · E1–550

The following is a fixed review window from the direct checkpoint initialized with 880 library prompts. The trainer continued beyond the cutoff. It combined ordinary labeled practice with sandbox learning. No sandbox-only result is claimed.

| Measurement | Result |
|---|---:|
| Saved starting sources | 9, including 500 local corpus sequences |
| Initial graph | 9,095 nodes and 212,655 edges |
| Library initialization | 880 prompts, 3,728 steps, 1 ranked example, 6 passes |
| Training | 8,710 exact / 88,000 attempts (9.90%) |
| First 100 → last 100 epochs | 835 → 1,912 exact / 16,000 each (5.22% → 11.95%) |
| First solves / forced submissions / empty submissions | 1,946 / 77,784 / 13,543 |
| E550 epoch graph before paired session | 28,186 / 33,000 nodes and 1,200,000 / 1,200,000 edges |
| Applied automatic sandbox sessions | 22 / 22, 7,040 actions, 110 regular updates, 0 timeouts |
| Dashboard target hits, E550 | 16 → 14 / 100 (−2.00 pp) |
| Dashboard target hits, last five sessions of this run | 70 → 68 / 500 (−0.40 pp) |
| Dashboard target hits, all 22 | 247 → 205 / 2,200 (−1.91 pp), 16 gained, 58 lost |
| Exact answers, same 22 paired panels | 247 → 183 / 2,200 (11.23% → 8.32%, −2.91 pp) |
| Sparse tests through the completed E550 session | 11 / 679 correct (1.62%) over 5,771,237 eligible bytes |
| Test sources | 520 ordinary, 143 corpus, 16 sandbox |
| Adjusted expected hit rate / raw confidence | 6.01% / 9.16% |
| Adjusted / raw Brier score | 0.02428 / 0.03380 |

The epoch history precedes that epoch's sandbox. Self-test totals above use the E550 **post-session** record. The active DB had 40,640 prior attempts at launch. The dashboard transfer metric accepts target hits, while exact matching requires the complete answer. Gains and losses in the table refer to target hits only. Paired panels are sampled per session and can overlap.

| Mean of per-epoch Pearson correlations, E451–550 | r |
|---|---:|
| Novelty and predicted value | +0.1001 |
| Transition confidence and predicted value | +0.0206 |
| Transition confidence and predicted reward | −0.1073 |
| Transition confidence and observed reward | −0.0196 |

### Control usage and environment interaction

| Scope | Observed behavior |
|---|---|
| 1,004,874 training actions | recallSuffix 134,237 · gate 118,220 · writeTop 99,204 · isolate 42,108 · converge 33,197 |
| 7,040 sandbox actions | focus 488 · runPython 486 · writeTop 465 · submit 343 · rephrase 250 |
| Absorption | 96 saved and 168 empty attempts. Passive byte learning is separate. |
| Search | Three result lists, two misses and one opened result |
| Writing | Five saves, five empty submissions, 30 limit events and no observed edit reopening |

**Interpretation.** The mixed run improved during regular practice while immediate paired exact results fell. Neither pattern isolates self-test effects. Most tests came from outside sandbox, and the reward correction still overpredicted the hit rate. The earlier [E2270 baseline](docs/reviews/2026-12-20-E2270-baseline.json) also differs in seeding, pre-training, sampling, capacity and DB history.

**Next session.** Build the isolated action-count runner and verify frozen evaluation. Branch a single initialized checkpoint, compare matched budgets with and without byte feedback, then test retention. Keep the existing control list stable. Review [note retrieval and proposed file limits](docs/SANDBOX_ONLY.md#does-the-agent-need-a-file-control) before introducing any new storage action.

## Session 112 · 20 December 2026 · E2270 comparison baseline

[Full KPI and configuration snapshot](docs/reviews/2026-12-20-E2270-baseline.json) · [Question rotation](docs/ARCHITECTURE_SPEC.md#textprod-question-rotation)

The model, history and TextProd database were captured at E2270 before the local changes below. This is a comparison point during training. The new checkpoint and its node budget remain operator decisions. The snapshot includes source and artifact hashes, optimizer settings, tensor shapes, control inventory and usage, question types, epoch windows, behavior, head diagnostics, graph packing, library and sandbox totals. No weights or individual questions are included.

### Starting conditions and results

Fresh direct_v1 with no library initialization, exact-only TextProd, 10 epochs per process, 8 episodes of 20 rounds per epoch and up to 12 actions per round. The action transformer uses width 96, two layers and four attention heads. The control inventory has 71 entries and 59 enabled before environment gating, including suffix recall, context suppression and formatting edits. Sleepstate is enabled without library replay. The shared DB already had 719,200 attempts at launch.

| Epochs | Exact / attempts | Accuracy | First solves | Epochs ending at node limit |
|---|---:|---:|---:|---:|
| 1–380 · tier 1 | 2,151 / 60,800 | 3.538% | 231 | 33 |
| 381–2270 · tier 2 | 4,485 / 302,400 | 1.483% | 429 | 1,354 |
| 1671–1970 | 846 / 48,000 | 1.763% | 37 | 230 |
| 1971–2270 | 784 / 48,000 | 1.633% | 14 | 232 |
| 2171–2270 | 236 / 16,000 | 1.475% | 5 | 77 |
| Entire run | 6,636 / 363,200 | 1.827% | 660 | 1,387 |

Windows overlap. Dashboard composite was 1.830 and first peaked at 3.540 at E380. Curriculum tier 2 began at E381 while the dashboard domain stayed D1. The active pool had 14,043 questions, including 1,193 solved at least once (8.50%). All solved items fit in tier 1. Tier 2 had zero lifetime hits at capture because a first success can move an item into tier 1 on reranking. This makes fixed question IDs important for comparisons.

- The DB held 26,329 questions with 1,082,400 attempts. Of 12,286 retired, 9,490 were never solved, 2,796 were curated and zero were retired for mastery. Two active questions cleared the revised threshold. Mean active lifetime accuracy was 1.932%, recent ten 2.494%, gain +0.562 percentage points. The separate difficulty-weighted pool had 15,751 questions and gains of +0.517 and +0.176 points over ten and 100 attempts.
- The graph first ended an epoch at capacity at E61. E2270 had 15,000 of 15,000 nodes and 1,073,602 of 1,200,000 edges including 49,250 parallel links. Packing recorded 266,782 blocked node attempts across training. The byte shutter processed 29,170,915 bytes across 5,655 chunks.
- There were 1,709,194 transitions, 11,745 empty submissions and 28,508 forced submissions. Suffix recall appeared 131,108 times and context suppression 22,794 times. The library held 687 direct examples, including 532 using suffix recall, writeTop and submit. The run recorded 851 saves including replacements. Final 300 mean value MAE was 0.04341 against baseline 0.03126.
- Across 90 sandbox sessions and 9,000 paired probes, exact hits went from 232 to 204. The separate target-hit measure gained 52 and lost 79. There were 28,800 actions, 450 updates, zero timeouts and zero time extensions. The budget stayed at 320 actions with a one-hour timeout.

### Local fixes and next comparison

Previously, tied accuracies kept database order. The new ranker balances all active items at load, maintenance and epoch boundaries by descending lifetime accuracy, then fewer attempts, then ID. Fresh questions enter at zero accuracy. The frozen DB test gave 1,404–1,405 items per tier. Mastery previously required ten attempts and a maintenance draw capped at 10% with one retirement per rotation. Each eligible new result now gets an independent draw as documented in the specification. The isolated suite passed all 219 tests. This commit records the local implementation and measurements.

For the higher-limit run, record starting DB counts and library initialization. Compare at E100, E380 and E2270 and at equal attempts since promotion. Track first solves, exact accuracy, blocked growth, time per epoch and retention. To test generalization, freeze a panel of distinct related questions before mastery, track how many improve after the source retires and compare with matched questions lacking a retired example. Exclude the retired prompt and duplicates. No such transfer result is established here. The ranking and retirement changes also affect sampling, so a clean node-limit test would repeat 15,000 nodes under the same new rules and starting DB.

## Session 111 · Exact answers, question rotation and earned sandbox time

19 December 2026 · [Project review through E4265](docs/reviews/2026-12-19-project-status.md) · [Priority order](ROADMAP.md)

The active direct checkpoint trains on exact answers at tier 1. Across the latest 48,000 attempts, 1,990 were exact and 19 were first successes. The composite reached 2.980. Recent accuracy was 4.15%, versus 4.20% in the previous window. Continue observing before adjusting training.

- **Experience.** The [continual baseline](docs/reviews/2026-12-18-continual-flow.md) and [recipe audit](docs/reviews/2026-12-18-policy-routes.md) led to a trial of [internal observations and reflection](docs/reviews/2026-12-19-internal-replay.md). Reflection was subsequently disconnected from automatic and manual Sleepstate. The [starting library](docs/experience-pretraining.md) records voluntary exact routes with absent targets for new checkpoints. It holds 75 direct prompts and 171 steps.
- **Questions.** Manual curation and conflict retirement remain separate from normal rotation. Added slow retirement of never-solved and highly accurate questions, infrequent retries, random source replenishment, rolling histories and a 50,000-row admission ceiling. TextProd is the default Questions view.
- **Sandbox.** The last twelve pre-tripwire sessions gained one answer and lost five. Added a voluntary exact time request, diminishing extensions, a one-hour automated timeout, checkpoint persistence and dashboard counters. The simulated final-step test extended the session to 324 actions and six updates. At E4275 the first live session with the tripwire completed and saved 320 actions, five updates and zero hits. The matched benchmark was 0/100 both before and after.
- **Release scope.** The local test suite passed 202 tests. This commit publishes documentation only. The local code, experiment artifacts and live checkpoint are outside this documentation release. Session 110 describes the previous reflection design.

## Session 110 · Local migration, offline experience and live training through E1700

18 December 2026 · The active checkout is now at `~/Projects/continual-learner`, with data, checkpoints, history and logs together outside Desktop sync. The current history has its own epoch sequence. The latest session starts at E1421. Earlier E4660 and E5115 experiments belong to the previous history.

### Changes since Session 109

- **Storage and graph capacity.** After disk-full retries and evidence of retained sync copies, moved training locally. Dashboard checkpoint links can reference archived models by relative path. The [capacity review](docs/reviews/2026-12-17-capacity-review.md) records the storage investigation. On the [E4660 fixed panel](experiments/capacity-e4660/README.md), full sleep at 15,000 nodes and 1.2 million directed links preserved 21/100 target hits. A 600,000-link ceiling yielded 18. All three runs had zero exact answers. The live run uses the larger link budget with ranked trimming.
- **Offline Action Network experiments.** Commit e86b51a added experience collection, replay, auditing, fitting, evaluation and dashboard job tracking. The dashboard separates session counters from lifetime history. Excess characters now cost 0.01 each. The [E5115 pilot](docs/reviews/2026-12-18-experience-pilot.md) verified 500 retrieval demonstrations. A fresh policy solved 199/200 new retrieval prompts. Fine-tuning the source policy reached 196/200 but only 2/99 exact on separate text questions. All 28 exact historical replays copied answers from prompts. On selected ranking questions the fresh scorer improved from 56 to 131 correct out of 231. Keep experimental weights separate.
- **Local training changes pending commit.** TextProd samples 10% fresh, 20% by source, 50% from the active tier and 20% across the pool. Retired questions can return for retry while curated exclusions stay retired. Exact answers earn 3.5 before costs. Partial credit falls as extra output grows, with the precision exponent rising from 0.5 to 2 over 48,000 answers. Advancement requires 20% voluntary exact answers in two consecutive ten-epoch windows with at least 100 eligible attempts each. Media and prompt copies are excluded. The dashboard now separates target hits and exact answers and shows tier, precision and reflection results.
- **Reflection.** Every 50 training epochs, sleep reconstructs examples on a temporary graph copy from up to 32 safe policy routes and 64 ranking examples. Each network keeps an update only if held-out loss falls without losing top-choice hits. The local change includes regression tests. An isolated E5125 copy accepted a ranking update with 40 usable prompts and no qualifying policy routes.

### Live evidence

Each window contains 16,000 training answers. Target hits include partial answers.

| Epochs | Exact | Partial | Misses | Target hit rate | Exact rate |
|---|---:|---:|---:|---:|---:|
| 1501–1600 | 204 | 4,750 | 11,046 | 30.96% | 1.28% |
| 1601–1700 | 189 | 4,498 | 11,313 | 29.29% | 1.18% |

At E1700 the curriculum remained at tier 1 with exponent 2. Ranking updates passed at E1600, E1650 and E1700. The last used 44 prompts and reduced held-out loss from 10.0037 to 9.9993. None had a usable policy route. Sleep trimmed 15,000 nodes to 14,255 and 863,309 edges to 837,540. Training continued past E1700.

Across ten paired sandbox evaluations from E1475 through E1700, target hits fell from 70 to 58 per 1,000 and exact answers from four to two. One panel improved on target hits, four tied and five declined. At E1700 the agent took 320 actions and made five updates. Target hits held at 8/100 while exact answers fell from one to zero. Panels change between sessions, so these results measure immediate transfer only.

**Next test.** Trace why exact training answers yield no eligible policy routes. Count prompt copies, forced submissions and route exclusions separately. Compare reflection on and off from the same checkpoint with equal training budgets and frozen unseen prompts by source. Include a no-sandbox control and retest after 25 epochs before further sandbox updates.

## Session 109 · Sandbox value change

14 December 2026 · Installed `reward_rate_delta_v1` during the E3546–3555 cycle. Added the next decision’s change in predicted reward rate to sandbox PPO credit, with unit weight. The new trainer carries credit across batch boundaries. Value targets, reward calibration and TextProd remain unchanged. The first running process began before installation.

After testing was authorized, all 153 isolated tests passed. Two new regression checks cover rising, falling and flat predictions, final actions and all four internal update boundaries. A copied E3545 model completed 320 actions, five updates and 65 mature targets with finite parameters. At seed 109, clearText occurred 222 times versus 219 with the delta disabled. The live E3525 session had already reached 86 uses. Check repetition before interpreting improved scores.

E3550 confirmed `reward_rate_delta_v1` in the live summary, with five applied updates and a matched gain from 20 to 22 of 100. The older outer loop still flushed each batch immediately, so the four transitions across batches lacked successor credit. The next scheduled session under the new outer loop is E3575. At E3550 clearText accounted for 173 of 320 actions. A single gain cannot establish an effect from the change.

## Session 108 · Sandbox transfer through E3450

14 December 2026 · Labyrinth now leads both Overview and Sandbox with the mean matched TextProd accuracy change over the latest five complete applied sessions. The selected snapshot and adjustable chart remain diagnostic. Trials and incomplete sessions do not enter the headline.

E3350–3450 averaged **+0.6 percentage points**, following −0.4 in E3225–3325. Matched correct counts moved from 110 to 113 across 500 attempts. Six answers improved and three regressed. Session changes were 0, 0, 0, +1 and +2 points. The mean over all 12 applied sessions remained −0.5 points. The recent sample is too small to establish sustained learning.

Across 1,600 actions, the agent made 19 voluntary submits, 68 forced submits and seven skips. No skip named a destination. Both local lookups returned choices, with no selected page, online request or qualifying recall check. All ten game choices were forced. Two scored correctly. Eight Python calls produced five errors and three empty inputs. Three saved notes contained 121 words and no revisions. Drafts repeated prompt fragments. There were ten image and five sound renders. Counts alone cannot establish quality.

Next inspect the transition from receiving result titles to selecting a passage. Compare independent attempts with a scripted replay on the same page. Leave the live reward function and training settings unchanged.

## Session 107 · From basic examples to independent study

14 December 2026 · [Read the full training process explainer, changes, trial results and verification](docs/reviews/S107-training-pipeline.md).

The standard progression in each domain is foundational examples, access to references and independent sandbox activity. Added 24 small runnable Python examples, a searchable field guide, local Wikipedia lookup, bounded public search, a Gallery, linked note revisions, continuing game boards and conversation context. The dashboard separates voluntary actions from forced outcomes. The evaluator checks qualifying passage recall immediately and at the next sandbox boundary.

A copied E3290 model began at 21/100. Reset value history finished at 17, continuous history at 12 and mixed practice at 8. All three lost ground in this single-seed comparison. Keep the live 25-epoch interval, 320 actions, current reward formula and value history unchanged. The final isolated suite passed 151 tests. Provider responses were simulated because live DNS was unavailable. No live run controls were used.

## Session 106 · From guided practice to independent learning

14 December 2026 · Added a [training-to-sandbox research plan](docs/SANDBOX_LEARNING.md) and [first applied baseline](docs/reviews/E3275-autonomy.md). Across E3175–3275 the matched panels recorded nine gains and fifteen losses. Forced submissions accounted for both correct game outcomes. Each sandbox produced 65 mature value targets from 320 actions. The effect of that coverage remains untested.

Next, reconcile a read-only autonomy report with archived traces. Then test Python execution and recovery before expanding the curriculum. No changes to live training, reward, persistence or the database.

## Session 105 · Media recognition and generation

14 December 2026 · Confirmed 332 new active TextProd exercises in the E3266–3275 block. Added 96 image and 108 sound recognition examples plus 64 generation tasks per modality. The [scorer](docs/ARCHITECTURE_SPEC.md#media-curriculum) checks the current round’s rendered output on regular, forced and benchmark submissions. The dashboard distinguishes generation targets from input media.

All 137 isolated tests passed. Scripted drafts produced every target. Recognition frames had no exact overlap with the original training or held-out pilots. These checks verify the tasks and scoring. Learned performance requires separate observation.

## Session 104 · Persistent sandbox learning

14 December 2026 · Automatic sessions now apply the completed sandbox graph and action network after a matched retest. The next checkpoint save includes those changes. Benchmark labels and changes in score do not select updates. Manual observations stay isolated. The [architecture specification](docs/ARCHITECTURE_SPEC.md#sandbox-transfer) describes persistence and dashboard indicators.

Absorption now counts successful writes per visit. Added voluntary exits and named routes, randomized source positions, forward and backward reading windows and activation feedback for game outcomes, writing and absorption. The dashboard shows outcomes for live and saved visits.

An isolated E3145 replay used 100 matched questions, 320 actions and five updates. Local conversation was simulated offline. Ten writes succeeded, one attempt was empty and two were capped. The model skipped three times and reached ten forced submissions. Accuracy changed from 14/100 to 10/100. Reload matched the updated graph and network. This verifies persistence without demonstrating an accuracy improvement. All 134 tests passed on an isolated copy. No live trainer controls were used.

## Session 103 · Sandbox exploration and chart windows

14 December 2026 · [Sandbox review through E3125](docs/reviews/E3125-sandbox.md). The main constraints were a shared absorb budget, forced exits, repeated content and weak reward calibration. The live trainer confirmed the new inactivity sweep. No training or sandbox behavior changed. All 39 focused tests passed. Chart window logic was exercised with saved data and simulated browser controls.

## Session 102 · Uncapped graph growth

14 December 2026 · The dashboard ceiling was off. Automatic and manual sleepstate still raised forgetting pressure against targets of 20,000 nodes and 100,000 edges. Removed both targets and the accuracy adjustment. The [inactivity sweep](docs/ARCHITECTURE_SPEC.md#sleepstate-and-capacity) now has fixed criteria. The explicit ceiling remains opt-in.

On an isolated E3105 copy with 22,714 live nodes and 199,738 edges, the old pass dropped 80,451 edges and 43 nodes. The revised pass dropped 12 edges and 757 inactive orphans. All recently observed or repeatedly observed nodes survived. Consolidation and promotion brought the result to 22,038 nodes and 200,726 edges. The same seed was used for both trials.

Compaction reclaimed 179,499 empty slots inherited from earlier passes. The trial checkpoint shrank from 201,898,827 to 124,010,961 bytes. Reload verified graph links, parallel links, sequence indexes and byte mappings. All 23 focused tests passed. This replay does not predict long-term growth. Monitor edge accumulation and throughput. No trainer controls were used.

## Session 101 · Source inventory and run history

14 December 2026 · The dashboard requested a stop after E2975. The project owner controls training through the dashboard. Closing the server or requesting a manual sandbox no longer issues a training stop.

Converted the overlapping corpus windows and full book library to a [source inventory](docs/ARCHITECTURE_SPEC.md#source-inventory). Retired redundant source caches, raw math exports and unused bAbI variants. The four live question databases matched their SHA-256 hashes before and after cleanup. The feed test observed 200 sequences using a mock graph. All 26 focused tests passed.

Removed 164 unreferenced sandbox traces and 75 history and log files from 25 runs whose model archives had already been removed. Verified all 118 indexed snapshots still exist. The active history, restore-linked records, comparison logs, database checkpoints and model files were preserved. The cleanup removed about 420 MB by file length. Many files were cloud-only.

## Session 100 · Training under disk pressure

14 December 2026 · The reserve introduced in Session 99 stopped training at 3.48 and 3.45 GiB free. Changed it to a [training warning](docs/ARCHITECTURE_SPEC.md#checkpoint-space) and added retries for full-disk model and history writes. Resumed TextProd from E2955. The prior unsaved E2956 history row was replaced on replay.

In separate Python processes, loaded E2955 on CPU, restored the graph and constructed two successive state dictionaries. Releasing the serialized input graph and each completed snapshot reduced peak resident memory from 1,636 to 1,384 MiB in this test. Both restored graphs reported 155,186 edges. This measures transient allocation. Long-term growth still needs observation across comparable training blocks.

The project measured about 2.82 GB by file length and 523 MiB allocated locally during inspection. The active checkpoint grew from 182.8 MB at E2690 to 188.9 MB at E2955. Full history rewrites, atomic saves, persistent milestone archives, sandbox traces and cloud downloads can all contribute to storage activity. Replacing a file does not imply its entire size accumulates each time. The cause of the larger volume-wide free space change remains unresolved.

All 18 focused tests passed, including simulated disk exhaustion, successful retry, unrelated error propagation, and dashboard control after reopening.

## Session 99 · Checkpoint storage and recovery

13 December 2026 · Cycle 74 stopped when the final save ran out of disk space. The completed E2690 autosave passed archive integrity and CPU loading checks and agreed with training history. Training remained stopped.

Verified the three newest timestamped backups by checking archive integrity and loading the bundled model states at E948, E1405 and E2224. Removed 25 older cloud-only model bundles and their dashboard links, totaling 1,152,386,387 logical bytes. Their histories, logs, database files and sandbox records remain. This was a one-time cleanup. Independent experiments and database checkpoints are unchanged.

Added [disk space checks](docs/ARCHITECTURE_SPEC.md#checkpoint-space) before training, saving and restoring. All 17 focused storage and run integrity tests passed.

## Session 98 · Reward and activation audit

13 December 2026 · [Measurements and decisions](docs/reviews/E2265-optimization.md)

Raised the excess character cost to 0.005 at E2281. Corrected multiword suppression and forced action attribution. Added sandbox precision diagnostics and a novelty prediction comparison. Optimized combination sampling and rolling value targets. All 119 tests passed on an isolated copy. Training continued on the current checkpoint. The next review covers five newly instrumented sandbox sessions.

## Session 97 · Archived articles and local conversation

13 December 2026

- Prepared eight archived article excerpts from Wikipedia, wikiHow, The Seattle Times, CNN Money, Mozilla and GitLab. Each is a 4096-byte HTML slice starting inside the article. The [source table](docs/ARCHITECTURE_SPEC.md#webpage-source-bytes) links to the archived files. The local manifest records original URLs, source blob IDs, offsets, lengths and excerpt hashes.
- The dashboard offers the archive as an alternative to the three local examples. The current selection and checkpoint seed setting were left unchanged. Page Visits reports the page title and URL separately from the bytes supplied to the model.
- Replaced canned Converse responses with local Ollama chat. Explicit submissions use the committed draft, and successful replies activate the world model. No substitutes are returned on service failure.
- All 111 tests passed in isolation. The archive test read all eight pages and verified 32,768 seed bytes. Simulated Ollama responses exercised two turns, timeouts and forced exits. The local model manifest was present, but the development workspace could not connect to the loopback port. Live replies remain unverified.

## Session 96 · Sandbox pages and saved writing

13 December 2026

The E1950 Writing trace showed an explainer followed by five fallback words. The option scorer selected “the” even though the agent had a longer draft. This made the selection a poor record of what the agent wrote.

- Preserved the descriptions for all nine pages. Only Game supplies choices, directly through the shared slots. The agent can still store its own candidates on other pages.
- Writing now starts blank. Explicit submit appends the committed draft to the local textpad. Empty drafts and forced exits create no notes. Page Visits distinguishes saved text, slot copies and unsaved exits. Rewind history clears on page changes.
- Corrected visit counts and duplicate choices in scramble and odd-one-out. Removed duplicate column padding. Snake and pet care accept equal best choices. The four-in-a-row game now presents X to move on unfinished boards and scores immediate wins, blocks or central columns in that order. This is a heuristic.
- A 320-step snapshot on an isolated E1965 copy visited all nine pages. Only Game preloaded slots. Writing saved “text your text” at step 94 and discarded an unfinished draft at the step limit at 194. The words also occur in the explainer. The observation verifies the save path, without establishing independent composition.
- All 108 tests passed, including 900 generated game examples checked for distinct choices, capacity and inclusion of accepted answers. The dashboard rendered both Writing outcomes from the snapshot. Training continued independently.

## Session 95 · Media inputs and sandbox visits

13 December 2026

- Image and audio questions accept one exact label through submit. Existing image counters remain available. The separate label counters start with the new scoring rule.
- TextProd gained 55 synthetic clips across 11 labels covering pitch, direction, rhythm and note order. Another 55 remain outside training. The copied E1925 model scored 0/55 on sound and 0/140 on images with correct, swapped and blank inputs. These results establish a baseline. They provide no evidence of recognition yet.
- The sandbox can present audio and saved HTML. Three local source examples are available. Webpage initialization stays off by default and applies to fresh checkpoints only.
- In Sandbox → Page Visits, choose a page and visit to inspect the input, options, draft changes, selected answer, tool exchanges and step rewards. The recorder now associates submit with the page that received it. Earlier logs retain their original attribution.
- All 102 tests passed. A copy of E1935 advanced to E1936 in isolation. A 75-step snapshot on that copy completed six rounds and recorded five selections. The writing page showed draft changes before submit. Three Python submissions recorded requests and responses within a single visit.

## Session 94 · Training reliability and storage

13 December 2026 · The trainer stopped at 05:22 CST after a filesystem timeout while reading the 149 MB text corpus for an inactive domain. E1895 weights and history agreed. The desktop trainer now reads the article split only when TextFidelity is active, retries timed-out reads and tolerates an unavailable optional feed. The user resumed TextProd at E1896. E1900 saved and its paired sandbox panel went from 5/100 to 7/100 with 320 actions and five updates.

The storage pass replaced a byte-identical E1405 dashboard copy with a relative link and verified both the dashboard listing and the loaded epoch. The other 26 matching archive pairs were cloud-only and were left alone. The active checkpoint and database backups were untouched. New archives apply the same local duplicate check. See the [architecture spec](docs/ARCHITECTURE_SPEC.md) for export instructions.

The verified ZIP at `checkpoints/maintenance/20261213-test-workspaces.zip` contains 1,568 files from five disposable development workspaces, including copied E50 and E650 replay inputs and a SHA-256 manifest. Generated test weights and interpreter caches were discarded. The workspace cleanup reduced allocated storage by 500,387,840 bytes and E1405 deduplication by 140,922,880 bytes. These are filesystem allocation estimates. The full suite passed 93 tests after the timeout fixes. Two storage tests and the database round-trip test then passed.

## Session 93 · Exact image responses

12 December 2026 · The old containment rule allowed a pixel row with value 0x38 to activate the character 8. A fresh graph could read activation and earn credit for an unrelated string containing that character. A frozen E630 replay on the 140 exposure images counted 31 hits with real images and five with blank images. Neither produced an exact answer.

The new [image scoring rule](docs/ARCHITECTURE_SPEC.md#image-classification-pilot) requires the entire response to match `this is an image <label>`. A prompt cue supplies the format and keeps the answer private. The E645 frozen baseline scored 0/140 on both the original held-out images and the same panel with images swapped across labels. Shared byte identities still permit coincidental character activation. Keep the swapped comparison when reviewing learning.

At E650 the live process had loaded the previous environment before an edit to its lazy sandbox import. The scheduled evaluation failed before sampling its panel. A separate run from the saved E650 checkpoint completed the paired test using the new grading rule. Panel 5730fb8281 included one image. The dashboard recorded 7/100 before and after, zero gains or losses, 320 actions and five updates.

At the E655 block boundary, the independent TextProd snapshot `20261212_210304_256963_before_image_prefix_105120.json` preserved 237 prior image attempts and 22 containment hits. The migration reset only the 140 pilot records' attempt, correct and last-used counters, subtracted those attempts from the database total and recorded the grading version. The full database matched the expected changes. Historical training logs retain their original scores. All 88 tests passed.

## Session 92 · Image classification pilot

12 December 2026 · A separate TextProd database snapshot was verified before the pilot. The new exposure pool and held-out panel each have 140 images. Each task uses one constant prompt, with a private one-token answer. Each label has five examples on either side. The standard grader accepts a complete answer token within a longer output, so use exact matches as the primary classification measure.

| Level | Prompt | Labels | Per split | E585 contains | E585 swapped contains |
|---|---|---|---:|---:|---:|
| 1 | Line orientation = | horizontal, vertical | 10 | 0 | 0 |
| 2 | Shape = | square, diamond, plus, triangle | 20 | 5 | 2 |
| 3 | Arrow direction = | up, down, left, right | 20 | 0 | 0 |
| 4 | Capital letter = | A, E, H, K, L, T, U, X | 40 | 4 | 3 |
| 5 | Handwritten digit = | 0 through 9 | 50 | 14 | 15 |

Levels 1–4 test generalization to unseen positions of the same glyphs. Level 5 uses the local [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) archives with training and test origins kept separate. Crop the ink bounding box, fit to eight pixels preserving aspect ratio, threshold at 110 and reject disconnected or extreme ink coverage. The resulting filtered subset is a pilot, unsuitable for claiming a standard MNIST score. All 280 bitmaps are distinct after conversion.

**Frozen E585 baseline.** The expected token appeared in 23/140 outputs versus 20/140 when images were swapped between labels within the same task. Both runs had zero exact answers. This result does not establish visual recognition. Recheck after measuring exposure to each class. The file paths and replay commands are in the [architecture spec](docs/ARCHITECTURE_SPEC.md#image-classification-pilot). The desktop gallery is `data/previews/image_v1.html`.

Potential follow-ups include [UCI optical digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) for a separate 8 × 8 source, and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) for clothing silhouettes once the model can distinguish simpler patterns. Neither source was imported. Image editing remains a recurring roadmap item.

## Session 91 · Directional queries and still image controls

12 December 2026 · The [control registry](docs/CONTROL_TOKENS.md#sequence-navigation-and-still-images--session-91) covers the five added actions. The [image protocol](docs/ARCHITECTURE_SPEC.md#still-image-protocol) gives a complete eight-byte example. Desktop implementation files include `src/tools/image_gen.py`, `src/environments/control_env.py`, `src/world_model/shutter.py` and `src/world_model/token_graph_world_model.py`.

Both directions of a co-occurrence edge can carry the same weight. The directional queries use observed positions to distinguish the immediately preceding and following nodes. On an indexed three-token sequence, the existing sequence query activated both neighbors of the middle token. The two new queries each activated only the requested side.

Input and output use the same monochrome raster. The reader automatically activates a supplied still. The model can revisit the full frame or walk the rows. The renderer gives deterministic feedback for a byte sequence, without an external service, additional worker or new training target.

Verification included all 256 byte values round-tripping through PNG, row order, forced submission, private answer handling, a training episode with an injected image and an automatic sandbox run with a temporary home-page PNG. All 82 tests passed. A copied E455 checkpoint trained and saved E456 with 84 forward queries, 71 backward queries and 32 renders. The live trainer picked up the new controls at E461 with 78 forward queries, 76 backward queries and 28 renders. The latest training file decoded as an 8 × 8 one-bit PNG.

These are integration results. Visual learning and policy gains remain unmeasured. No image corpus or special rewards were added to the live run. Next compare held-out byte patterns with reversed and repeated rows, then test directional retrieval against ordinary sequence queries at equal action budgets.

## Session 90 · How direct packing works

12 December 2026 · Architecture walkthrough · Verified against the desktop implementation and saved E415 checkpoint (`direct_v1`).

**The graph is the memory. Direct packing is a temporary view of it for one decision.** The byte shutter determines which chunks the graph can learn and activate. The reader starts with that graph, including its control nodes. It has no trainable parameters, writes no new associations and discards no graph records. The networks learn how to interpret the view.

```text
World model · current activation map + graph relationships
    │
    ├── shared context                       472 floats
    └── N candidate neighborhoods       N × 474 floats
             │
             ├── learned projections → N + 1 tokens of width 96
             │                         → transformer → action scores
             ├── raw context + candidate effects → confidence and novelty
             └── raw evidence + learned outputs → preliminary rewards
                                                  → state value → final rewards
```

### 1. Take a snapshot before the action

At each decision, the environment supplies the available choices. The graph reader uses the current activation map as its definition of active nodes. The older band reader grouped nodes by ID and simulated a change for each choice. Direct packing instead records selected nodes and relationships as they currently stand. A candidate row describes its neighborhood. Predicting what the action will change is a learned task.

### 2. Build one shared context

All indices below start at zero. Empty record positions are zero-filled. For nonnegative quantities with a wide range, the reader uses `S(x) = ln(1 + max(0, x)) / 10`.

| Positions | Width | Contents in order |
|---|---:|---|
| 0–7 | 8 | Scaled active node, directed link and parallel link counts, occupied node fraction, occupied link fraction, parallel records divided by 32, node count above 48, link count above 32 |
| 8–247 | 48 × 5 | Node ID encoded as `(ID + 1) / 65536`, activation, scaled frequency, recency, stability |
| 248–471 | 32 × 7 | Source slot, destination slot, scaled weight, scaled average distance, scaled connection strength, threshold, edge activation |

**Nodes.** Sort by decreasing activation, breaking ties by smaller graph ID. Keep up to 48. Their temporary addresses are 1/48 through 48/48. A node carries its graph ID even when its slot changes on the next decision.

**Links.** Count primary and parallel directed links between all active nodes. Only links with both endpoints in the selected 48 can enter the context. Rank each eligible branch independently by

```text
activation(source) × activation(destination)
    × (1 + S(weight)) × (1 + edge activation)
```

Reserve up to eight places for the strongest eligible parallel branches. Fill the remaining places from all remaining links by score, then sort the combined selection by score. More than eight parallel links can qualify. Equal scores favor smaller source ID, destination ID and branch index in that order. A negative source address marks a parallel branch. The threshold is carried as data and does not enter the ranking formula. Older short edge records use count when connection strength is missing and zero for absent threshold or activation.

**Example.** Suppose A, B and C have activations 0.9, 0.7 and 0.4. They occupy slots 1, 2 and 3. If the graph contains the following three links and all fit, the first two columns of each record are

| Graph relationship | Source | Destination |
|---|---:|---:|
| A → B | 1/48 | 2/48 |
| B → A | 2/48 | 1/48 |
| A → B with a second threshold | −1/48 | 2/48 |

The remaining five values describe each link independently. If B becomes the most active node, the next pack swaps the addresses of A and B and rewrites the corresponding endpoints. The transformer must learn to relate these numeric addresses to the node records. There is no explicit graph traversal inside attention.

### 3. Build a separate row for each candidate

| Positions | Width | Contents in order |
|---|---:|---|
| 0–7 | 8 | Candidate's five node fields, context slot or zero, scaled neighbor count, selected neighbor count divided by 29 |
| 8–471 | 29 × 16 | Neighbor's five node fields and context slot, then five primary edge fields going out and five coming back |
| 472–473 | 2 | Registered control identity or zero, relative activation rank |

Neighbors are ordered first by activation, then by the larger primary edge weight in either direction, then by smaller ID. Inactive neighbors and nodes outside the 48 shared slots can appear here. A missing direction supplies five zeros. Parallel branches appear individually only in the shared context. Candidate rows can therefore expose information omitted from the shared view, but cannot recover every omitted path.

The reader takes the first token of each nonempty choice. An unknown token receives 472 zeros before the final channels. Rank falls from 1 to 0 in descending activation order. A single choice gets 1. Ties receive distinct positions from the tensor sort. For multiword content scoring, the environment first packs individual words together, then averages their complete rows with weights 1, 2, … in phrase order. Later words carry more weight.

### 4. Turn rows into decisions

The policy scores controls. A separate content network scores candidate content when requested. They have independent weights and share the input format. Both saved projection matrices at E415 were 96 × 472 and 96 × 474.

Each network projects the entire shared row to **one** 96-value token and each candidate row to one more. With 36 choices the transformer sees 37 tokens. It receives type embeddings for context and choices, plus sinusoidal positions for choices. Two transformer layers with four attention heads let those tokens interact. Each transformed candidate gets its original projected vector added back before a linear scoring path produces its logit. Training samples an action from the softmax of these logits.

This is a second limit on detail after record selection. The 48 nodes and 32 links share one token. Attention operates across choices and context, with no separate attention token for each graph element.

### 5. Follow the forecasts through a training step

1. **Confidence and novelty** read all 472 raw context values for their base predictions. Each candidate adds a learned correction to both logits before the sigmoid. At E415 the correction matrix was 525 × 2, combining 52 control identity indicators with 473 tanh-transformed signals from the candidate record and rank. Confidence targets the direction of familiarity change. Novelty targets the magnitude of change in a separate eight-value activation summary. These targets come from observations before and after the action.
2. **Immediate reward** first combines the 96 transformed context values, 96 candidate values and two candidate forecasts. A learned linear term also reads the raw context, raw candidate row and policy logit. This gives a preliminary reward per candidate.
3. **Value** reads 102 values comprising the transformed context, two context-only forecasts, mean, maximum and standard deviation of preliminary rewards, and one reserved zero. It predicts future net reward per action. A learned coefficient times this state value completes every candidate's reward forecast. The same offset applies to all choices, so it cannot change their reward ordering within this decision.
4. **Action and feedback.** The policy samples from its own logits. The learner keeps the selected forecasts, executes the action, measures the resulting transition and records actual reward for training. The forecast inputs passed between these heads are detached to keep their training signals separate. The next decision gets a fresh pack.

### 6. Interpret coverage and speed

At E121–130 the shared context retained 89.9% of active node occurrences, 7.0% of directed link occurrences and 19.0% of parallel link occurrences. These are sums across training decisions. Parallel links are included in the directed total. Candidate neighborhoods are excluded. A link can be omitted because an endpoint missed the node cutoff even if the link count flag is zero.

The fixed widths bound network input per row. Reader cost still depends on active adjacency, candidate degree and the number of choices. Session 89 measured preparation time on a copied graph. That experiment does not establish how much predictive information survives packing. A useful next test is to hold the selected nodes constant and change one decisive link, then check whether the packed rows and action scores distinguish the two states.

**Implementation references on the desktop** · `src/world_model/direct_pack.py` (selection and layout), `src/world_model/token_graph_world_model.py` (mode and graph state), `src/environments/control_env.py` (phrase scoring), `src/neural_net/transformer_action_network.py` (projections and heads), `scripts/train_focused.py` (action and targets). All three direct packing tests passed. This review changed documentation only.

## Session 89 · Direct packing

12 December 2026. The desktop implementation adds an opt-in graph reader. Stop training, restart the dashboard server, refresh the page, select **New Direct Checkpoint** once and then start training. The equivalent creation command from the project root is `python3 scripts/new_checkpoint.py --direct-pack`. This archives the current model and run history, starts at zero with byte shutter enabled and leaves question databases and their counters alone. Existing checkpoints default to bands. Direct mode persists across restarts.

A copied E50 band policy chose the actions on 32 TextProd questions. Both readers encoded identical states and options within the replay. Across 355 decisions, median preparation took 56.08 ms for bands and 1.95 ms for direct packing. The 95th percentiles were 229.12 and 3.72 ms. These timings cover input preparation only. The policy and content networks still receive 472 context and 474 candidate values. Identity and rank matched on every decision.

The context retained 10,858 of 12,337 active node occurrences (88.0%), 10,499 of 206,781 directed links (5.1%) and 2,348 of 18,506 parallel links (12.7%). Parallel links are included in the directed count. Node overflow occurred on 71 decisions and link overflow on 325. Candidate neighborhoods are counted separately from this context budget and excluded from these ratios. Thresholds survive on selected links. Dense paths can disappear. Direct mode remains experimental.

All 75 tests passed. Isolated byte-enabled models with each reader completed two reduced TextProd epochs in separate processes with a save and resume between them. Direct mode recorded 226 and 208 decisions. This confirms training continuity. Learning quality, memory use and transfer still need measurement. No live checkpoint was created.

## Session 88 · Restart-safe reporting and E50 transfer

The TextProd review and dashboard now reconcile cumulative control counts with each epoch’s transitions. The trainer restarted from E35, resetting counters at E36 and again at E46. Verified the E40 and E50 reviews. The E1–50 total of 85,992 actions matched the latest log entry for every epoch. Dashboard checks also covered clearing totals mid-block. No training data or weights were changed by this repair.

At E50 the sandbox ran 320 actions with five updates and zero absorptions. It retained both initial successes and gained none (2/100 before and after). Training containment rose from 61/1,600 at E31–40 to 88/1,600 at E41–50 with zero exact matches in both periods.

Next compare the band representation with a minimal fixed-width adapter. See the [development sequence](ROADMAP.md#critical-queue). The live model still uses bands.

## Session 88 · Arithmetic precedence correction · 12 December 2026

Corrected the source generator and the advanced arithmetic environment. The local migration repaired 258 three-operation rows in each database, regenerated distractors and recorded previous identifiers. It reset 325 attempts and four matches on the affected text rows, leaving lifetime counters and unrelated records unchanged. Both databases passed independent checks of 1,771 expressions each. A repeat preview found no changes. The [evaluation report](docs/reviews/byte-model-evaluation.md#arithmetic-label-audit) retains the original audit.

Verified backups under `checkpoints/databases/` are `math/20261212_154955_882099_before_precedence_0.json` and `textprod/20261212_154955_931420_before_precedence_30640.json`. The trainer was idle, with weights at E35 and recorded history through E37. The repair did not change the checkpoint or rescore historical trials.

## Session 88 · Byte experiment at E25 · 12 December 2026

The E25 checkpoint recorded 202,124 input bytes, 137,135 selected symbols, 2,775 cumulative promotions and 2,773 live compound labels. The first consolidation before E11 had promoted 807. The saved graph segmented `the cat sat on the mat` into seven symbols. This demonstrates recursive reuse. The graph still stores literal tokens, chunk labels and relationships. The [architecture specification](docs/ARCHITECTURE_SPEC.md) describes what the measurement covers.

The first automatic comparison in this lineage used panel `27fd66be7483`, 320 sandbox actions, five updates and one absorption. Accuracy changed from 5/100 to 2/100 (−3 percentage points). Two initial successes were retained (40%), three were lost and none were gained. The working copy remained separate from live training. Review the next matched comparison at E50 alongside graph growth and throughput.

## Session 88 follow-up — Byte shutter enabled for a fresh run · 2026-12-12

The active desktop checkpoint is prepared at epoch zero with the experimental byte shutter enabled. Use **Start Train**. The standard New Checkpoint button creates the legacy token configuration. To intentionally repeat the byte reset, stop training and use `python3 scripts/new_checkpoint.py --byte-shutter`. This archives the active run first.

- Previous weights were saved at E150. History continued through E153. Both are preserved in `checkpoints/archives/20261212_143532_379783`. Restore lists `saved_ep150_20261212_143532_379783.pt`. Verified all four database files unchanged by SHA-256.
- Node ceiling Off. Regular sleepstate and decay remain enabled. TextGen starts untrained with automatic retraining off. The first training process initializes the byte alphabet and controls. Control teaching and token registration count toward gross graph growth.
- Training prompts, corpus replenishment and automatic sandbox pages use a UTF-8 stream formed by joining environment tokens with spaces. The shortest exact cover is selected per 512-byte frame. The graph retains literal token nodes for text readback. The eight most recent chunks contribute directly to activation alongside the original token context. This measures a hybrid representation.
- Directed pair counts and last byte exposure live on graph edges. Byte-specific composition replaces ordinary text splitting and recomposition in this mode. At sleepstate a candidate needs four observations and recency-weighted support exceeding its length, with a one-million-byte half-life and 32-byte maximum width. Standard graph decay and weak-edge forgetting still apply. The benchmark runs on an isolated copy.
- Overview displays bytes per selected symbol, chunk count, new and removed nodes. History includes new nodes per million input bytes. Compare full blocks because promotion happens at sleepstate. Track throughput, edges, saved size and matched transfer as well.
- All 63 tests passed. A reduced two-process trial on copies of TextProd and FactsQA promoted 182 chunks on restart. The second epoch used 1,028 symbols for 1,811 bytes. This verifies reuse only. No live accuracy or compression claim yet.

## Session 88 follow-up — Sleepstate limit and byte-stream pilot · 2026-12-12

**Dashboard.** Open Run controls and set Node ceiling beside Corpus Feed. Off preserves regular forgetting. The slider supports 1,000–500,000 in steps of 1,000. Automatic sleepstate reads the selection at the next training block. Manual sleepstate reads it when invoked with training stopped. Reload the dashboard server for updated manual handling. Training and corpus feed can grow the graph between passes.

When live nodes reach or exceed the limit after consolidation, ranked trimming replaces random forgetting for that pass. It targets 95% of the chosen limit. Incident edges count toward a minimum 5% reduction in directed links. The ranking uses frequency, recency, stability and strongest adjacent edge support as proxies for usefulness. Controls are protected. Opposite directions and parallel links are considered together for edge removal. Surviving IDs are compacted and sequence indices and neighbor sums rebuilt. Node count alone does not bound memory or processing time.

**Verification.** An in-memory E150 copy went from 21,293 live nodes to 20,228 with its initial count as the test limit. After reload, 61,857 surviving original directed links retained their thresholds. The live checkpoint and setting were left untouched. Sixty tests passed. Browser logic and configuration handling were exercised separately because local HTTP binding was unavailable.

**Byte experiment.** Run `python3 -m scripts.byte_growth --passes 20` on the local coding pilot JSON. This isolated graph starts with 256 bytes and chooses a shortest exact cover per 512-byte frame. Repeated directed adjacencies can form larger chunks up to 32 bytes. A recency-weighted count must justify the chunk label length. The graph retains full byte labels and skips per-exposure position postings. The live trainer still uses its existing tokenization and bands.

| Pass | New nodes | Live nodes | Directed edges | Bytes per selected symbol | Serialized bytes |
|---|---:|---:|---:|---:|---:|
| 1 | 448 | 704 | 1,952 | 1.000 | 497,407 |
| 5 | 74 | 1,986 | 43,885 | 7.492 | 4,569,941 |
| 10 | 13 | 2,134 | 50,082 | 8.913 | 5,154,049 |
| 20 | 0 | 2,168 | 50,656 | 9.001 | 5,218,399 |

No node ceiling or per-pass creation quota was used for this run. Repeating the same 67,293 bytes including JSON formatting favored reuse. Growth slowed, briefly resumed on pass 18 and stopped again for two passes. The serialized graph grew substantially. Test fresh streams, predictive accuracy, rare-path retention and total memory before considering live integration.

## Session 88 design discussion — A fixed-capacity adaptive world model · 2026-12-12

**For review.** No architecture change was approved or implemented. The open question is whether one graph can keep learning within fixed memory and compute limits while preserving the distinctions that make the current model useful.

### What we want to preserve

The strongest behavior observed so far comes from activation thresholds on nodes and multiple connections between nodes, with activation able to travel in both directions. This supports sequence and subsequence learning, comparisons, completion and recognition of higher-level patterns. A compression experiment should measure which paths still activate in context, including in reverse.

All persistent learned detail should reside in the world model’s own structure. There is no separate store of past examples to consult when the graph loses a distinction. The current bands compress an unbounded graph into a usable input. Whether a bounded graph still needs them is an open question.

### A concrete test of the idea

Suppose the model learns both `A → B → C → D` and `X → B → C → Y`. It could reuse the structure for `B → C` if activation arriving from `A` leaves a different state at `C` than activation arriving from `X`. That difference could let the appropriate outgoing connection cross its threshold. If both histories produce the same state at `C`, the model has lost the information needed to choose the ending.

Test both completions, then cue the endings and test reverse recall. Also present `B → C` alone. Without the distinguishing prefix, both endings may be plausible. Repeat after substantial unrelated learning to see whether the less frequent path survives.

### Candidate architecture

- **Representation.** Give the graph a fixed population of nodes. Explore representing each token through a sparse pattern across several nodes. Overlapping patterns could share features while activation strength, timing and threshold crossings distinguish individual inputs. Exact reconstruction of rare symbols, order and repeated tokens is a key risk.
- **Connectivity.** Budget the total number of links, including parallel links. Preserve independently adjustable thresholds in each direction. Bound the active nodes, links inspected and propagation rounds per action. Count structural updates against the compute budget too.
- **Learning at capacity.** Consolidate paths that behave equivalently across contexts. When prediction errors repeatedly separate two contexts, let a shared path specialize by reallocating existing links. Track what gets forgotten when capacity moves. Low usage alone is weak evidence that a connection is expendable.
- **Inputs and readout.** Explore text, audio and visual encoders that produce patterns in the same graph. Leave token granularity open. Compare the current bands with a direct readout of active nodes and links shared by the action network and all four heads. Include the cost of selecting and reading that state.
- **Intrinsic feedback.** A later experiment could test whether novelty and confidence prediction errors help identify where distinctions are missing, and whether short-term reward and long-term value help assess the benefit of a structural change. The heads would continue to receive shared world-model state and one another’s signals.

### Proposed evaluation after review

1. Record a baseline on the current graph using matched input and action traces. Measure forward and reverse recall, overlapping sequences, comparisons, novel combinations and rare-pattern retention.
2. On an isolated copy, first bound the graph while retaining the current token mapping and bands. Then vary distributed representations and the readout separately. This makes it easier to identify which change helped or lost information.
3. Sweep memory and compute budgets. Include vocabulary mappings, connections, temporary state and maintenance work. Record peak memory, work per action, median and p95 latency, and changes in threshold crossings on matched paths.
4. Preserve the primary transfer KPI every 25 epochs. Draw 100 random active TextProd questions before the sandbox session and retest the identical panel afterward. Track gains, losses and retention across repeated sessions alongside the targeted graph tests.

**Decision deferred.** Review the representation, resource limits and acceptable retention tradeoffs before building a prototype. The next design question is how to preserve enough context through a shared path to recover the correct continuation in either direction.

## Session 88 follow-up — Activation-only tools and graph design

Added a local Python pilot and a restricted editor. TextProd and sandbox use activation-only tool results. Verified 55 tests and loaded the epoch 120 action network with the added control. The running process was left alone. Confirm uptake after reload. The roadmap records the single-graph constraint and the need to preserve multi-directional threshold behavior.

## Session 88 follow-up — TextProd cleanup and coding plan

- After E120, retired 2,702 duplicate prompt/answer rows across GenTrain and WikiComp, 78 repeated sequence fragments and 18 reference-dependent prompts. The active pool changed from 24,866 to 22,068. All 19,200 attempts and all question rows were retained. The independent TextProd backup is `20261212_131912_719250_before_curation_19200.json`. The local sampler excludes curated retirements from random reactivation.
- Treat E121 onward as a changed sampling pool. Compare sandbox gains within matched panels. The E105 pilot drew from the older mix.
- Reviewed [coding sources](docs/textprod_coding_sources.md). Verified 20 original output-prediction examples in the local preview `data/previews/python_expressions_v1.json`. They remain outside training.
- Added the [editor design](docs/python_editor.md) as a future follow-up after corpus validation. Only generated code runs in a temporary local process. All decisions stay with the model. Execution remains disabled.

## Session 88 follow-up — Online sandbox evaluation

- Replaced the proposed frozen panel and separate cost comparisons with one [before and after test](docs/reviews/E105-sandbox.md). Sample 100 distinct active TextProd items per session. Only the sandbox can update the working model.
- On an isolated E105 checkpoint, the reward head drove policy and value learning during 320 actions. The model recorded one absorption and five updates. Accuracy moved from 5% to 3%, with no gained answers and two losses. No experimental weights were applied to the live trainer.
- Promoted matched sandbox accuracy change to a primary KPI across all runs. Each 25-epoch milestone produces a single learning session, dashboard snapshot and history entry. Next check at E125. Compare the generated reward against independently measured feedback, inspect retention and repeat with a fresh random panel. The active training and sandbox implementations remain local.

## Session 88 — 2026-12-12 | Transition forecasts, E100 review and roadmap reset

[Next decision](ROADMAP.md) · [Full E81–100 review](docs/reviews/E100-S88.md) · [Previous backlog](docs/archive/ROADMAP_S81-S87.md)

- Reviewed two complete TextProd blocks with the immediate action reward and forward 64/256-action value targets. The latest 14,150 actions yielded −0.13844 net per action. Value beat the trailing baseline in seven epochs by a narrow margin overall. Confidence reached 61.76% against 58.16% majority. Novelty and all-action reward MAE rose. Nonterminal reward error increased from 0.08610 to 0.12346.
- Estimated growth contributed 0.02841 of 0.02984 intrinsic reward per action. Keep blend at zero. The next test compares direction reward across growth regimes in E101–120. No low-growth epoch appeared in E91–100.
- Both E100 sandbox arms retained 2/32 successes with no additional wins. Use an independent panel with measurable exposure opportunities before claiming transfer.
- The local implementation includes action-conditioned predictions, separate checkpoint controls, the dashboard overview and board, and seven shared option slots. TextProd control history first records optionState in E61. Usage alone does not identify the exact implementation loaded in each process. Record code revisions in future blocks.
- Updated the roadmap, milestones, session guidance and review rubric. The archived roadmap preserves prior goals. Added a read-only report and regression checks. Next full coverage review is S93 or a major change. This documentation handoff does not publish the separate local training or dashboard edits.

---

## Session 87 — 2026-12-07 | Priority: Head retargeting, control token design philosophy, graph algorithm controls

**Tasks accomplished:**

- **Predictive head retargeting** — Confidence and novelty heads were broken (zero separation, derived targets). Redesigned both as self-supervised predictive heads:
  - **Confidence head**: Now predicts direction of familiarity change. Target = `sigmoid(fam_delta * 10.0)`. >0.5 = "action moves to more familiar state". Trains on prediction vs. actual WM familiarity transition — no teacher labels.
  - **Novelty head**: Now predicts magnitude of activation landscape change. Target = `sigmoid(L1(fingerprint_before, fingerprint_after) / 8 * 8.0 - 2.0)`. Completely independent from confidence (magnitude vs. direction). Uses 8-dim activation summary fingerprint.
  - Added `compute_activation_fingerprint()` to WM — public wrapper for `_compute_activation_summary()`.
  - Confidence verification now uses binary direction match (pred > 0.5 vs target > 0.5) instead of within-0.15 threshold.
  - Value head expected to improve as conf/novelty inputs carry real signal.
  - Previous broken targets: confidence trained on static edge connectivity metric (same for correct/wrong), novelty was `0.8*(1-conf) + 0.2*growth` (zero independence).

- **Control token design philosophy** — Established two-purpose framework:
  1. **Functional tokens**: Ensure the model has action ability to interact with environments (submit, generate, absorb, buffer I/O)
  2. **Algorithmic tokens**: Classical data analysis algorithms adapted to WM activation graph, providing composable transforms

- **Full control token audit** — Mapped all 31 active controls against classical graph algorithm families. Identified 4 algorithmic gaps: community detection, shortest path, RANSAC consensus, histogram equalization, connectivity sorting.

- **5 new graph algorithm controls implemented**:
  - **bridge** (Enrichment) — BFS shortest path between two distant activated peaks. Activates intermediate nodes, writes path to buffer. Use case: analogies, multi-step reasoning.
  - **cluster** (Re-weighting) — Local clustering coefficient per activated node. Boost nodes in tight triangles (0.3-1.7x scale). Use case: separating mixed concept clusters.
  - **sortByEdge** (Re-weighting) — Rewrite activations proportional to rank by active-edge-count. Most-connected → highest activation. Use case: connectivity-based ranking.
  - **consensus** (Removal) — RANSAC-style: sample random triads, keep nodes frequently in triangles (inliers), deactivate outliers. Use case: noise filtering via graph structure.
  - **histogram** (Re-weighting) — Histogram equalization on activations by mean edge weight to active set. Removes magnitude bias. Use case: normalize before scoring.

- All 5 controls enabled in ENABLED_CONTROLS (train_incremental.py). Total active controls: 36.

- **Dashboard update** — Control token usage display now groups by Functional vs Algorithmic with separate totals and collapsible sections.

- **TextProdDB** (from earlier this session):
  - Added probabilistic retirement (`retire_hopeless()`) and unretirement (`unretire_sample()`)
  - Added 5 new question importers from existing environments (wikicomp, facts, analogies, sequences, word_relations)
  - Fixed dashboard retired count display

**Head status before retargeting:**

| Head | Status | Root Cause |
|------|--------|------------|
| Reward | Working (corr 0.43) | Trains on actual env reward |
| Confidence | Broken (no separation) | Target was edge connectivity — same for correct/wrong |
| Novelty | Broken (no discrimination) | Target = 0.8*(1-conf) + 0.2*growth — just inverted confidence |
| Value | Broken (MAE 4.7) | Broken conf/novelty as inputs + noisy GAE returns |
| Scoring | Working (CE on correctness) | Trains on ground truth |

**TextProd progress review (epoch 1692):**

| Metric | Value | Trend |
|--------|-------|-------|
| Running avg | 1.93% | Slight ↑ |
| Reward corr | 0.43 | ↑ improving |
| Conf verification | 68% | ↑ toward 70% |
| Steps/round | 1.76 | Stable |
| Buffer hit rate | 93.1% | Stable |
| WM nodes | 71,697 | Growing |
| TextProdDB active | 12,334 | After retirement |
| TextProdDB retired | 1,383 | Probabilistic |

**Per-qtype accuracy (last 100 epochs, top performers):**

| Type | Attempts | Correct | Accuracy |
|------|----------|---------|----------|
| logic_set | 8 | 7 | 87.5% |
| logic_syllogism | 15 | 13 | 86.7% |
| percentage | 27 | 5 | 18.5% |
| fraction | 40 | 6 | 15.0% |
| basic | 115 | 13 | 11.3% |
| math_statement | 1,473 | 129 | 8.8% |

**Control token audit — algorithm coverage:**

| Algorithm Family | WM Adaptation | Controls |
|-----------------|---------------|----------|
| BFS/Traversal | 1-hop, 2-hop expansion | probe, decompose, bridge (NEW) |
| PageRank/Centrality | Degree-based boosting | converge, writePivot |
| Community Detection | Clustering coefficient | cluster (NEW) |
| Shortest Path | BFS between clusters | bridge (NEW) |
| RANSAC/Consensus | Triad sampling, outlier removal | consensus (NEW) |
| Graph Diffusion | Propagation with decay | spread |
| Sorting/Ranking | Rank by connectivity | sortByEdge (NEW) |
| Histogram Eq. | Equalize by edge weight bins | histogram (NEW) |
| Differential Analysis | Compare option sets | contrast |
| Filtering/Selection | Threshold, peak extraction | suppress, gate, isolate, dampen |
| Set Intersection | Shared neighbors | query_compare |
| Sequence Matching | Positional co-occurrence | query_sequence |

**Next session:** Monitor head retargeting results — expect conf separation to appear, nov discrimination to emerge, value MAE to decrease. Confirm new graph algorithm controls get usage. Run sandbox after heads stabilize.

## Session 86 — 2026-12-06 (inferred) | Control comparison

**Reconstructed.** The [testing notes](docs/control_token_testing.md) identify the comparison as S86. The date comes from the [implementation commit](https://github.com/qcruz/Labyrinth/commit/847b6812ac12b475659f047d31d30e31af2ad160).

The experiment replaced `absorbSelective` and `sampleBuffer` (each at 0.2% usage) with `equilibrate` and `spread`. The stated criterion was for either replacement to exceed 1% of all-time usage after 200 epochs.

**Outcome unverified.** The setup documents a usage threshold. It does not establish whether the threshold was reached or whether accuracy improved.

## Session 85 — 2026-12-05 (inferred) | Growth and intrinsic reward measurements

**Reconstructed.** The [architecture update](https://github.com/qcruz/Labyrinth/commit/787fcff0fe63ed41f95c7bec18a918c434e0a93f) identifies this design as S85. The date comes from the associated commits.

The [initial implementation](https://github.com/qcruz/Labyrinth/commit/500485fccc698a7ef8e8b62fb8ccd3a8b2ad0be7) tracked World Model growth over time and supplied it to the value head. It computed an intrinsic reward from confidence verification and exploration. The blend was set to zero, so the new reward was measured without influencing the training reward.

A [logging correction](https://github.com/qcruz/Labyrinth/commit/97de789a988267f7a080ae259e8f1626b3c0ea21) preserved value error, confidence verification, growth, intrinsic reward and the blend setting when combining results across domains. Missing fields in earlier history should be treated as unavailable measurements.

## Session 84 — 2026-12-03 | Priority: Value head, control token evaluation, TextProd rewrite, spoke signal

**Tasks accomplished:**
- Enriched value head input: 9 stats (mean/max/std for confidence, novelty, reward heads) instead of 3 means. Separate GAE on original (non-redistributed) rewards for value head training.
- Per-option confidence BCE training on submit samples (replaces mean-pooled).
- Per-option confidence calibration error metric (replaces old perplexity).
- Full control token performance evaluation across 5 recent training blocks.
- Shelved 5 low-usage controls: skip, focus, sharpen, normalize, scatter.
- Added 5 combination controls: amplify (gate+boost), contrast (isolate+dampen), sweep (retrieve+suppress), refine (prune+gate), probe (query_direct+boost).
- Fixed tuple edge mutation bug in `activate_context` and `_try_split_edge` (edges from checkpoints are tuples, not lists).
- Rewrote TextProd as pure next-token prediction (no MC/optionState). Agent produces answer via text buffer controls. Exact match scoring (+3.0/-1.0).
- WM activation threading in TextProd: buffer state + control token activated in WM before/after each dispatch.
- TextProdDB unified format: merged MathDB (1,307 questions) + GenTrain cloze (5,512 questions) = 6,819 total. Same tier/rerank/sampling as MathDB.
- Added spoke signal exploration concept to P4 roadmap.
- Spoke signal analysis: detailed breakout of existing channels vs. the missing convergent completion signal.

**Control Token Evaluation (ep 641-690, TokenMath D9):**

| Control | Avg/ep | % non-submit | Status |
|---------|--------|--------------|--------|
| optionState | 107 | 23.6% | Core — keep |
| submit | 160 | (forced) | Core — keep |
| isolate | 63 | 13.9% | High usage — keep |
| generate | 23 | 5.1% | Unique function — keep |
| dampen | 16 | 3.5% | Stable — keep |
| prune | 19 | 4.2% | Stable — keep |
| writeText | 21 | 4.6% | Stable — keep |
| suppress | 22 | 4.9% | Variable — keep |
| query_compare | 18 | 4.0% | Stable — keep |
| decompose | 11 | 2.4% | Stable — keep |
| rephrase | 15 | 3.3% | Stable — keep |
| clearText | 15 | 3.3% | Stable — keep |
| boost | 10 | 2.2% | Stable — keep |
| appendText | 11 | 2.4% | Stable — keep |
| query_sequence | 12 | 2.6% | Stable — keep |
| query_direct | 10 | 2.2% | Stable — keep |
| gate | 8 | 1.8% | Low but distinct — keep |
| **sharpen** | 8 | 1.8% | Shelved — overlaps gate |
| **normalize** | 1-27 | variable | Shelved — unstable, no convergent role |
| **focus** | 11 | 2.4% | Shelved — overlaps suppress+isolate |
| **skip** | 7 | 1.5% | Shelved — step cost already penalizes inaction |
| **scatter** | 0-12 | variable | Shelved — random noise injection not helping |

Replacement combination controls (26 total, same count as before):

| New Control | Combines | Function |
|-------------|----------|----------|
| amplify | gate + boost | Threshold at mean, spread survivors 1 hop (15 nodes) |
| contrast | isolate + dampen | Keep local maxima, decay non-peaks by 0.5 |
| sweep | retrieve + suppress | Spread activation then remove option tokens |
| refine | prune + gate | Decay weak edges on top-15 nodes then zero weak activations |
| probe | query_direct + boost | 2-hop neighbor exploration from string_buffer addresses |

**TextProd Rewrite:**
- Pure next-token prediction — no MC, no optionState
- Agent uses text buffer controls (writeText, readActivation, generate, etc.) to produce answer
- Submit checks string_buffer non-control tokens against expected answer (exact match, case-insensitive)
- Also accepts if expected token appears anywhere in output tokens
- +3.0 correct, -1.0 wrong (matches TokenMath)
- WM activation threading: `_activate_buffer_state(control_token)` called before and after every control dispatch — buffer tokens get +0.3 activation (capped at 1.0), control token gets 1.0 activation
- DB sources: 1,307 math (stripped trailing "?" from MathDB context_tokens), 5,512 cloze (first masked token from GenTrain), 6,819 total

**Spoke Signal Analysis — Existing Channels vs. Missing Signal:**

The spoke concept: a token that completes multiple WM sequences from the current context is a strong "wheel" with many confirming "spokes." This gives instant internal verification — multiple independent lines of WM evidence converge on the same answer.

Existing channels that partially capture this:

| Channel | Signal | What it measures | Spoke coverage |
|---------|--------|-----------------|----------------|
| ch5 | neighbor_overlap | Fraction of option neighbors also in context neighborhoods | Structural spoke overlap, but no quality or count |
| ch8 | pivot_affinity | Multi-hop reachability through intermediate pivots | 2-hop convergence paths, closest but limited to discovered pivots |
| ch9 | opt_coverage | Fraction of WM sequences containing option token | Raw spoke count (total sequences), but not filtered to current context |
| ch12 | seq_cooccurrence | Sequences containing BOTH context AND option tokens | Direct sequence convergence — joint context+option count |
| ch13/14 | sliding_window | Forward/backward chain continuity in WM sequences | Positional spoke — extends a known chain? |
| ch16 | edge_count | Number of context→option edges | Raw edge spoke count, not weighted by quality |
| ch24 | neighbor_count_ratio | Option neighbor count / max (hub vs leaf) | Pure structural degree, context-independent |

What's MISSING — the core spoke signal:

None of these measure: **"How many distinct WM sequences does this token complete when inserted into the current context?"**

Key gaps:
- `seq_cooccurrence` (ch12) counts sequences with both context+option but doesn't check if option **completes** the sequence (fills a gap at the end)
- `sliding_window` (ch13/14) checks chain extension but only consecutive positions, one direction
- `neighbor_overlap` (ch5) is structural, doesn't track sequence completion
- `pivot_affinity` (ch8) finds convergence through pivots, not direct completion

The missing spoke signal would be a **convergent completion count**:
1. For each option token, look at all activated context tokens
2. For each (context_token, option_token) pair, check how many WM sequences contain both in adjacent or near-adjacent positions where the option is the terminal/completing token
3. Count distinct such sequences = spoke count
4. Weight by edge strength / connection_strength = spoke quality
5. Token completing the most sequences with highest quality = strongest wheel

This is fundamentally different from existing signals because it specifically measures **completion** (the option fills the final slot in known sequences) rather than mere co-occurrence or adjacency. A correct math answer like "10" for "3+7=" would have spokes from the "3+7=10" sequence, the "7+3=10" commutative sequence, potentially "2+8=10" or "5+5=10" if the WM has those — multiple independent confirmations converging on the same answer.

**Next session:** Prototype `compute_spoke_convergence()` — count distinct WM sequences where option token is the terminal completion of a context-anchored chain. Test discrimination power on correct-vs-wrong options across TokenMath and other domains. If signal is strong, add as new WM channel.

## Session 83 — 2026-12-02 | Priority: TokenMath training review, reward tuning, dashboard fixes

**Tasks accomplished:**
- Fixed dashboard AN tab control token counts — were resetting between training blocks because `_aggregateControls` naively summed cumulative-within-block entries. Now detects block boundaries and sums block-end totals for stable lifetime counts.
- Added Refresh button on AN tab control token chart
- Increased TokenMath correct answer reward from +1.0 to +3.0 to strengthen signal through per-round reward redistribution (wrong stays -1.0)
- Increased MIN_EPISODES_TO_ESCALATE from 3 to 10 (prior session, confirmed working)
- Created `docs/review_template.md` — standardized review template covering PI, control tokens, head alignment, question types, WM state, period comparison, and review checklist
- Full training progress review and analysis

**Training Results (TokenMath only, epoch 1-235):**

| Metric | Value |
|--------|-------|
| PI | 100.0 (stable since epoch 51) |
| Current Level | D10 |
| Running Average | 30.4% (at escalation threshold) |
| Epochs to D10 | 181 |
| WM | 13,693 nodes / 108K edges |

**Escalation Timeline:**

| Transition | Epoch | Avg Before | Episodes |
|------------|-------|-----------|----------|
| D1 -> D2 | 31 | 72.0% | 30 |
| D2 -> D3 | 41 | 46.0% | 10 |
| D3 -> D4 | 51 | 47.7% | 10 |
| D4 -> D5 | 61 | 40.1% | 10 |
| D5 -> D6 | 76 | 34.9% | 15 |
| D6 -> D7 | 86 | 35.7% | 10 |
| D7 -> D8 | 96 | 32.8% | 10 |
| D8 -> D9 | 146 | 34.7% | 50 |
| D9 -> D10 | 181 | 33.2% | 35 |

**D10 Period Comparison (early vs recent):**

| Metric | Early D10 (ep 181-190) | Recent D10 (ep 226-235) | Direction |
|--------|----------------------|------------------------|-----------|
| Epoch accuracy | 16.9% | 29.4% | Improving |
| Running avg | 12.8% | 27.4% | Improving |
| Reward MAE | 0.2965 | 0.3808 | Worse (harder questions) |
| Reward Corr | 0.3946 | 0.3614 | Slightly worse |
| Conf correct | 0.2466 | 0.2678 | Slight improvement |
| Conf wrong | 0.2422 | 0.2658 | Tracking correct (no gap) |
| Value EV | 0.0 | 0.0 | Stuck |

**Control Token Usage (epoch 234, 5,519 total):**

| Control | Count | % |
|---------|-------|---|
| submit | 1,440 | 26.1% |
| optionState | 1,375 | 24.9% |
| evaluate | 232 | 4.2% |
| dampen | 218 | 3.9% |
| query_edge | 211 | 3.8% |
| (19 others) | 2,043 | 37.0% |

optionState/submit ratio: 0.96 (healthy). All 24 controls active.

**Question Type Performance (last 20 epochs, 3,200 attempts):**

| Category | Attempts | Accuracy | vs Random |
|----------|----------|----------|-----------|
| single_step | 992 | 22.5% | +2.5pp |
| two_step | 497 | 28.2% | +8.2pp |
| nl_arithmetic | 439 | 26.4% | +6.4pp |
| word_problem | 247 | 25.1% | +5.1pp |
| three_step | 246 | 25.6% | +5.6pp |
| logic_chain | 7 | 57.1% | +37.1pp |
| physics_ohm | 21 | 47.6% | +27.6pp |
| physics_work | 9 | 0.0% | -20.0pp |
| physics_density | 11 | 9.1% | -10.9pp |

**Head Alignment Analysis:**
- Confidence head: No discrimination (0.305 correct vs 0.304 wrong) — biggest gap identified
- Novelty head: Weak signal (0.85 correct vs 0.82 wrong)
- Reward prediction: Directionally correct (+0.07 vs -0.02) but weak magnitude
- Value explained variance: 0.0 — value head not useful
- **All heads are underperforming. Next priority: investigate head training.**

**Ideas & concepts tested:**
- Per-round reward redistribution confirmed working correctly
- Escalation logic confirmed correct — thresholds are `random + 10pp`, properly gated by min 10 episodes
- `_OPTION_RANDOM` dict keyed by difficulty level (not option count) — means D1-D3 thresholds are higher than necessary for 5-option envs, but this made early escalation harder, not easier
- +3.0 correct reward showed brief accuracy spike (35% at ep 206-207) before model adapted. Effect unclear — need more epochs.

**Next session:** Investigate head alignment failure. All four heads (confidence, novelty, reward, value) showing minimal useful signal. Need to trace head training targets and loss computation.

## Session 82 — 2026-11-28 | Priority: Edge metadata signals, _token_sequences migration

**Tasks accomplished:**
- Expanded band stats K=51→59: 8 new edge metadata signals (connection_strength, threshold, edge_activation aggregates per band)
- Replaced stat 45 (seq_chain_match) with edge_cooc_depth — uses connection_strength instead of _token_sequences set intersection
- Rewrote `_do_query_sequence` to use edge metadata (connection_strength × edge_activation) instead of _token_sequences
- New `«query_edge»` control token: activates neighbors with high connection_strength + recent edge_activation, operates directly on WM activation state
- Fixed -inf sentinel bug in new edge metadata max stats (bands with no 7-field edges produced -inf → NaN in AN)
- Fixed AN dimension migration: fresh AN created when projection layers change size (old transformer weights incompatible with new input dimensions)
- Added `query_edge` to ENABLED_CONTROLS in train_incremental.py

**Architecture changes:**

| Change | Details |
|--------|---------|
| K=51→59 | 8 new stats: edge_cs_{mean,max,sum}, edge_th_{mean,max}, edge_ea_{mean,max,sum} |
| Tensor sizes | Context: 408→472, Options: 410→474. Requires fresh AN checkpoint. |
| Stat 45 | seq_chain_match → edge_cooc_depth (connection_strength of edges between option and activated band nodes) |
| query_sequence | Rewritten: scores neighbors by connection_strength × (0.5 + 0.5 × edge_activation) instead of sequence ID overlap |
| query_edge | New control: seeds from top-10 activated nodes, filters by edge_activation ≥ 0.3, scores by cs × ea × seed_act, activates top-8 |
| Dim migration | When proj layers change size, entire AN starts fresh (no partial load of incompatible weights) |

**Training results (1 epoch, fresh AN post-dimension change):**

| Domain | Level | Accuracy | Random | pp |
|--------|-------|----------|--------|-----|
| Equiv | D1 | 6% | 50% | -44 |
| GapDetect | D1 | 22% | 50% | -28 |
| Kinship | D1 | 21% | 50% | -29 |
| Memory | D1 | 11% | 50% | -39 |

PI: 0.0 — expected for fresh AN. No NaN/crashes after fixes.

**Control token usage (1 epoch, 24 controls active):**
query_edge: 81 uses (3.3% — immediately active despite being new)

**_token_sequences migration status:**
- **Replaced:** query_sequence (control_env), stat 45 seq_chain_match (band stats)
- **Still using _token_sequences:** Stats 20-22 (seq_count per node in band loop)
- **Planned replacement for stats 20-22:** Precomputed `_node_edge_cs_sum` per-node array — sum of connection_strength across all edges. Incrementally maintained in `observe_sequence` when `edge[_E_CS] += 1.0`. O(1) lookup in band loop, same pattern as `_node_frequency`. Secondary option: `len(_neighbors[nid])` as free neighbor count signal.
- Other `_token_sequences` consumers (find_pivot_candidates, compute_sequence_cooccurrence, state_dict) remain — full removal deferred until stats 20-22 migrated and tested.

**Next session:** Continue priority cycle. Stats 20-22 migration available as future work item.

## Session 81 — 2026-11-28 | Priority: Buffer separation, rich edge metadata, edge splitting

**Tasks accomplished:**
- Buffer separation: environment input activates WM only, string_buffer starts empty each round
- New `readActivation` control token: builds string_buffer from WM activation state (nodes >= 0.65 cutoff)
- Rich edge metadata: edges expanded from 4 to 7 fields (+connection_strength, threshold, edge_activation)
- Edge splitting: parallel edges for distinct co-occurrence contexts, strict policy to prevent ballooning
- Dashboard: total control token % display added to AN tab
- Training loop updates: all scripts use `get_initial_context()` for WM activation
- Fixed `sleepstate_forget` edge unpacking crash (4-field unpack on 7-field edges)
- Committed and pushed: `eee2629` (pure-activation refactor), `4da73a3` (buffer separation + edge metadata)

**Architecture changes:**

| Change | Details |
|--------|---------|
| Buffer separation | `_on_reset()` fills `string_buffer` -> captured to `_initial_context` -> buffer cleared. Only control tokens can fill buffer. |
| `readActivation` | Reads `_ctx_activation`, collects nodes >= 0.65, sorts descending, writes token text to string_buffer |
| Edge format | `[weight, distance, count, recency]` -> `[weight, distance, count, recency, connection_strength, threshold, edge_activation]` |
| Edge activation | Refreshes to 1.0 when both endpoints co-activated. Decays at node recency rate (long-tail exponential). |
| Edge splitting | count>=50, act_diff > 3x threshold AND > 0.3 absolute, max 2 splits per pair. Stored in `_split_edges` dict. |
| Backward compat | Old 4-field edges auto-migrate to 7-field on load. Old checkpoints load with 0 split edges. |

**Training results (epoch 139, post-architecture change):**

| Domain | Level | RunAvg | Random | pp |
|--------|-------|--------|--------|-----|
| TokenMath | D19 | 27.2% | 50% | -22.8 |
| GenTrain | D17 | 23.8% | 50% | -26.2 |
| TextProd | D6 | 24.6% | 50% | -25.4 |

All below random — expected after buffer separation broke learned workflows. Recovery pattern visible (crash to ~10% then rebuild over 5-6 epochs).

**Control token usage (epoch 139, 19,769 total actions):**

| Control | Count | % |
|---------|-------|---|
| optionState | 5,527 | 28.0% |
| submit | 4,320 | 21.9% |
| generate | 1,601 | 8.1% |
| retrieve | 1,257 | 6.4% |
| query_sequence | 1,151 | 5.8% |
| suppress | 709 | 3.6% |
| skip | 674 | 3.4% |
| writeText | 642 | 3.2% |
| evaluate | 611 | 3.1% |
| query_compare | 586 | 3.0% |
| readActivation | 382 | 1.9% |
| (12 others) | 2,309 | 11.7% |

All 23 control tokens active. `readActivation` already getting 1.9% usage despite being new.

**Edge splitting brainstorm (future project notes):**
- Rich edge fields (`connection_strength`, `threshold`, `edge_activation`) now tracked and decaying
- Split edges will accumulate during training as activation contexts diverge on well-established edges
- Future: new control tokens and WM channels using edge metadata (e.g., query by edge_activation, signal from connection_strength)
- Future: threshold-based multi-edge could replace `_token_sequences` index entirely

**Next session:** Monitor split edge counts after checkpoint rebuild. Add WM diagnostics (split_edges, split_pairs) to training output. Expand to more domains once accuracy recovers.

## Session 80 — 2026-11-27 | Priority: Control token & signal analysis, architecture review

**Tasks accomplished:**
- Full control token usage breakout across 35 training cycles (new architecture post-S79)
- Signal discrimination analysis (TokenMath D1, K=51 x 8 bands, 50 questions)
- Cross-domain signal audit review
- Brainstormed new control tokens: `eliminate` and `recall` as top candidates
- Dashboard tracking proposal for control token and signal monitoring
- Training recommendations: retire 4 activation micro-tokens, add `eliminate`/`recall`, signal rotation

**Control token usage (35 cycles, new architecture):**

| Control | Total | % Share | Trend |
|---------|-------|---------|-------|
| optionState | 19,071 | 31.5% | DOWN (603→392/ep) |
| submit | 16,600 | 27.4% | FLAT |
| generate | 8,913 | 14.7% | UP (188→322/ep) |
| decompose | 2,285 | 3.8% | DOWN |
| absorb | 2,178 | 3.6% | DOWN |
| retrieve | 2,153 | 3.6% | DOWN (153→12/ep) |
| evaluate | 2,062 | 3.4% | DOWN |
| review | 1,845 | 3.1% | DOWN (89→11/ep) |
| suppress | 1,644 | 2.7% | DOWN |
| dampen | 1,447 | 2.4% | FLAT |
| scatter | 727 | 1.2% | DOWN |
| prune | 633 | 1.0% | DOWN |
| focus | 511 | 0.8% | DOWN |
| boost | 411 | 0.7% | DOWN |

Key observations:
- 3 tokens dominate (73.6%): optionState, submit, generate
- generate trending UP is healthy — AN learning to use TextGen more
- 6 activation tokens (suppress/dampen/scatter/prune/focus/boost) collectively 8.8%, all DOWN — AN not finding value in fine-grained activation control
- retrieve and review trending toward zero — concerning for retrieve, expected for review
- 5 tokens inactive (skip, rephrase, query_direct, query_compare, query_sequence)

**Signal discrimination (TokenMath D1, K=51 x 8 bands, 50 questions):**

| Signal (ch) | Delta correct-wrong | Rank1 | Assessment |
|-------------|-------------------|-------|------------|
| seq_chain (45) | +0.412 | 21/50 | TOP — sequence co-occurrence depth |
| triang_dens (49) | +0.314 | 19/50 | Strong — triangulation density |
| fam_min (18) | +0.223 | 28/50 | Strong — minimum familiarity |
| diff_awe (39) | +0.219 | 25/50 | Strong — differential AWE |
| ew_max (25) | +0.202 | 30/50 | Strong — max edge weight |
| gap_bridge (48) | +0.189 | 34/50 | BEST rank1 — context gap bridging |
| ew_sum (26) | +0.178 | 30/50 | Good |
| ew_mean (23) | +0.165 | 30/50 | Good |
| inv_freq_awe (50) | +0.142 | 22/50 | Good — inverse frequency AWE |
| rec_max (12) | +0.131 | 31/50 | Moderate |
| stab_max (16) | +0.118 | 30/50 | Moderate |
| opt_nb_act (44) | +0.098 | 18/50 | Moderate |
| harmonic_ovlp (46) | +0.087 | 17/50 | Moderate |
| ctx_awe (38) | +0.003 | 3/50 | DEAD — candidate for rotation |
| rec_sum (13) | +0.008 | 5/50 | DEAD — dominated by rec_max |
| act_sum (5) | +0.011 | 6/50 | DEAD — dominated by act_mean |
| max_chain (32) | +0.014 | 7/50 | DEAD — chains rarely discriminate |
| ew_min (24) | +0.009 | 4/50 | DEAD — floor always ~0 |
| act_exclusion (47) | +0.021 | 9/50 | WEAK — underperforming vs expectations |

**New control token candidates (brainstormed):**

| Token | Purpose | Priority |
|-------|---------|----------|
| eliminate | Mark one option as wrong, narrow action space for submit | HIGH — process of elimination, clear reward |
| recall | Targeted retrieval: AN specifies context token, WM returns top-K neighbors | HIGH — replaces dying retrieve |
| compare | Present two options' WM signals side-by-side | MEDIUM |
| verify | Check generated text against WM before submit | MEDIUM |
| combine | Merge activations from two context tokens for multi-hop | LOW |
| backtrack | Undo last activation change | LOW |
| hypothesize | Temporarily assume option correct, check coherence | LOW |

**Training recommendations (ranked):**
1. Retire 4 activation micro-tokens (scatter, prune, focus, boost) — keep suppress + dampen. Simplify 14→10 active controls.
2. Add `eliminate` as first new control token — binary reward, directly improves submit accuracy.
3. Add `recall` as second new control token — targeted retrieval to replace declining retrieve.
4. Signal rotation: replace ctx_awe, rec_sum, ew_min with neighbor_coherence, path_diversity, activation_gradient.
5. Extend training duration — architecture reset needs 100+ cycles to converge, only 35 done.

**Dashboard tracking proposal:**
- Control token % distribution per epoch in training output
- Signal discrimination snapshot every 10-20 epochs on 1 domain (mini-audit)
- Both append to existing per-epoch output format

**Next session:** Implement approved changes from recommendations. Priority: activation token retirement + eliminate/recall implementation, then signal rotation.

## Session 79 — 2026-11-26 | Priority: Signal expansion, model sizing, DB expansion

**Tasks accomplished:**
- Added 7 new discriminative band stats to WM fingerprint encoding (K=44→51, total channels 354→410)
- Bumped AN model: d_model 64→96, scoring head 128→192 first layer (~430K params total)
- Ran DB expansion: GenTrain +2,991, TextProd +2,282, Math +1,076 new questions
- Full signal audit before and after changes

**New band stats (S79):**

| Stat | Name | Description |
|------|------|-------------|
| 44 | opt_nb_act | Option token's direct WM neighbors activated in band |
| 45 | seq_chain | Activated band nodes sharing training sequences with option |
| 46 | harmonic_ovlp | Harmonic mean of Jaccard neighbor overlap (option vs activated nodes) |
| 47 | act_exclusion | Fraction of option's activated nbs unique to option simulation |
| 48 | gap_bridge | Does option create edges bridging both sides of context gap (0/0.5/1.0) |
| 49 | triang_density | Mean shared-neighbor count between option and activated nodes |
| 50 | inv_freq_awe | AWE weighted by inverse frequency (rare connections = stronger evidence) |

**Signal audit results (post-change, 18 domains x 20 questions):**

| Channel | Top1 | Top3 | Assessment |
|---------|------|------|------------|
| seq_chain (NEW) | 10 | 14 | DOMINANT — best single signal |
| gap_bridge (NEW) | 3 | 4 | Strong |
| diff_awe (existing) | 2 | 7 | Strong |
| act_exclusion (NEW) | 1 | 3 | Good |
| triang_density (NEW) | 0 | 6 | Very consistent |
| opt_nb_act (NEW) | 0 | 5 | Good support |
| harmonic_ovlp (NEW) | — | — | Contributes to mix |
| inv_freq_awe (NEW) | — | — | Contributes to mix |

Previous best single signal was `seq_cooc` at 4 Top1. `seq_chain` at 10 Top1 is a 2.5x improvement in discriminative power.

**Model sizing:**
- AN: d_model=96, 2 layers, 4 heads. option_proj: Linear(410→96), context_proj: Linear(408→96). Total ~431K params.
- Scoring head: Linear(409→192)→ReLU→Linear(192→96)→ReLU→Linear(96→32)→ReLU→Linear(32→1). ~100K params.
- Computation time: ~46ms per get_compact_state_activated call (5 options, 45K-node WM). No meaningful overhead from new signals.

**DB expansion results:**

| Database | Before | After | Added |
|----------|--------|-------|-------|
| GenTrain | 1,664 active | 4,655 active | +2,991 |
| TextProd | 421 active | 2,703 active | +2,282 |
| Math | 1,397 active | 2,473 active | +1,076 |
| WikiComp | 2,937 active | 2,937 active | (source) |

**Design principle alignment:**
- All 7 signals are domain-general (no domain-specific encoding)
- All leverage existing WM structure (no benchmark-specific data)
- Additive only — no existing signals removed, new signals complement existing
- Model sizing follows minimum necessary complexity principle

**Files changed:**
- `src/world_model/token_graph_world_model.py` — K=44→51, 7 new band stats, opt_id threading through fingerprint chain
- `src/neural_net/transformer_action_network.py` — scoring head 128→192 first layer
- `scripts/train_focused.py` — hidden_size 64→96
- `scripts/diag_all_signals.py` — updated CH_NAMES to match K=51 band stats

**Next session:** Fresh checkpoint training with new signals + model size. Run signal audit periodically to confirm discrimination holds during training.

## Session 78 — 2026-11-26 | Priority: DB expansion, retirement tuning, data pipeline

**Tasks accomplished:**
- Lowered retirement threshold from 2000 to 1000 active questions across all 4 DBs (GenTrain, TextProd, Math, WikiComp)
- Added forced 0% retirement: questions with 0% accuracy and >10 attempts always retire regardless of pool size
- Added `[BLANK]` → `?` placeholder migration to GenTrain and TextProd DBs (auto-runs on load)
- Added placeholder standardization to ROADMAP.md
- Attempted TextProd uniform scoring — broke D1 (fresh AN can't produce correct answers). Fully reverted `text_production.py` to pre-change state (commit c6ce1c1)
- Created `scripts/backfill_textprod_db.py` — generates 119 factual cloze questions (capitals, categories, elements, days, months). Run successfully: TextProd 129 → 248 active questions
- Created `scripts/expand_all_dbs.py` — comprehensive DB expansion script:
  - Step 1: Merge WikiComp questions into GenTrain + TextProd (format conversion)
  - Step 2: MathDB backfill (new questions at all difficulty levels)
  - Step 3: Fetch Wikipedia passages (random + topic-targeted)
  - Step 4: Fetch Simple English Wikipedia passages
- Stashed unretire mechanism for all 4 DBs (5 broken questions unretired per rerank cycle with cleared stats)

**Key lesson:** Don't change env scoring logic. The DB and its natural percentile tier sorting handle difficulty progression. TextProd's tiered D1-D6+ scoring works as designed — add questions to the DB instead.

**Current DB sizes:**

| Database | Active | Total | Retired | Attempts |
|----------|--------|-------|---------|----------|
| GenTrain | 1,664 | 5,400 | 3,736 | 284,588 |
| TextProd | 421 | 1,778 | 1,357 | 55,878 |
| Math | 1,397 | 2,322 | 925 | 135,991 |
| WikiComp | 2,937 | 5,000 | 2,063 | 3,264 |

**Current architecture snapshot:**
- **WM**: Token co-occurrence graph, 70-channel activated state (32 data + 20 percentile diff + 16 activation summary + ctrl_id + activation_rank). Leading WM: 45,808 nodes, 2.8M edges.
- **AN**: Dual transformer — policy AN (PPO, lr=5e-4) for control tokens, scoring AN (CE, lr=3e-4) for content selection. 14 active controls.
- **TextGen**: 2L/4h/128d transformer, PPL 13. Corpus: 1.68M tokens (43K seqs).
- **Training**: 3 DB-backed domains (TokenMath D18, GenTrain D16, TextProd D8) + 17 standard domains. PI 55.8.
- **DB system**: Percentile-based 10-tier ranking. Rising floor difficulty (`floor = max(1, difficulty - 9)`). Retirement at pool ≥1000 (mastered/broken). Forced 0% retirement at >10 attempts.

**Files changed:**
- `src/data_generators/gentrain_db.py` — retirement threshold 1000, forced 0% retirement, `[BLANK]` → `?` migration
- `src/data_generators/textprod_db.py` — same retirement/migration changes
- `src/data_generators/math_db.py` — retirement threshold 1000, forced 0% retirement
- `src/data_generators/wikicomp_db.py` — same retirement changes
- `src/environments/general_train.py` — `[BLANK]` → `?` fallback
- `src/environments/text_production.py` — reverted to c6ce1c1 (no changes from pre-session)
- `scripts/backfill_textprod_db.py` — NEW, factual question generator
- `scripts/expand_all_dbs.py` — NEW, comprehensive DB expansion
- `ROADMAP.md` — added standardization items

**Training checkpoint metrics (epoch 410, v43, 3 DB-backed domains):**

| Domain | Level | RunAvg | Random | pp>R | Episodes | Status |
|--------|-------|--------|--------|------|----------|--------|
| TokenMath | D18 | 20.7% | 20% | +0.7 | 105 | At random |
| GenTrain | D16 | 12.7% | 20% | -7.3 | 105 | Below random |
| TextProd | D8 | 8.5% | gen | — | 220 | Generate mode |

PI: 100.0 | WM: 27,042 nodes, 43,086 edges | Perplexity: 0.23

**Control token usage (last 10 epochs, 3 domains):**

| Control | Total | % Share | Role |
|---------|-------|---------|------|
| optionState | 33,132 | 37.1% | Core workflow |
| submit | 22,560 | 25.3% | Core workflow |
| generate | 8,332 | 9.3% | Core workflow |
| prune | 4,667 | 5.2% | Noise — no accuracy benefit |
| review | 4,663 | 5.2% | Core workflow |
| absorb | 4,365 | 4.9% | Core workflow |
| suppress | 3,272 | 3.7% | Noise |
| dampen | 3,164 | 3.5% | Noise |
| scatter | 1,298 | 1.5% | Noise |
| boost | 1,210 | 1.4% | Noise |
| retrieve | 1,038 | 1.2% | Core — underused |
| focus | 640 | 0.7% | Noise |
| evaluate | 511 | 0.6% | Noise |
| decompose | 369 | 0.4% | Noise |

Noise controls (boost/dampen/prune/scatter/focus/suppress/evaluate/decompose) = 14-19% of steps per domain.

**Signal audit (26 data channels, 18 domains × 20 questions, leading WM 45K nodes):**

| Channel | Ch# | Top1 | Top3 | Assessment |
|---------|-----|------|------|------------|
| seq_cooc | 12 | 4 | 6 | STRONG |
| act_count | — | 4 | 6 | STRONG (not standalone) |
| seq_chain_match | — | 3 | 6 | STRONG (not standalone) |
| opt_coverage | 9 | 2 | 6 | STRONG |
| pivot_aff | 8 | 0 | 8 | STRONG (consistent #2-3) |
| harmonic_ovlp | — | 1 | 4 | Good (not standalone) |
| pairwise_cooc | 3 | 1 | 3 | Good |
| act_exclusion | — | 1 | 2 | Good (not standalone) |
| familiarity | 11 | 1 | 2 | Moderate |
| blended | 0 | 0 | 0 | WEAK |
| outside | 1 | 0 | 0 | WEAK |
| match_ct | 2 | 0 | 0 | WEAK |
| unpos | 4 | 0 | 0 | WEAK |
| nb_overlap | 5 | 0 | 0 | WEAK |
| edge_rec | 6 | 0 | 0 | WEAK |
| multihop_rec | 7 | 0 | 0 | WEAK |
| abs_aff | 10 | 0 | 0 | WEAK |
| candidate | 25 | 0 | 0 | Unused |

**DB expansion results (expand_all_dbs.py):**

| Database | Before | After | Added |
|----------|--------|-------|-------|
| GenTrain | 1,664 active | 4,655 active | +2,991 |
| TextProd | 421 active | 2,703 active | +2,282 |
| Math | 1,397 active | 2,473 active | +1,076 |
| WikiComp | 2,937 active | 2,937 active | (source) |

**Next session:** Run `expand_all_dbs.py` to merge WikiComp + expand Math + fetch Wikipedia corpus. Pop stash for unretire mechanism. Feed WM with new data. Continue training.

## Session 77 — 2026-11-22 | Priority: 310-epoch review, dashboard, doc sync, D1 simplification

**Tasks accomplished:**
- Reviewed 310-epoch training run results — identified 6 key issues (WM bloat, control token bloat, dead domains, escalation problems, sparse training, TextGen underuse)
- Simplified D1 difficulty levels for Sequence (single next token A→B), Equiv (identity match 5=?→5), Category (echo-match apple fruit ?→apple)
- Fixed running average persistence — EMA from old checkpoint was contaminating new runs. `new_checkpoint.py` now resets running_avgs, episode_counts, domain_levels, epoch to fresh state
- Fixed dashboard data clearing on new checkpoint — training_history.json deleted on rebuild
- Added WM nodes/edges overlay on epoch time chart in dashboard
- Added baseline fingerprint caching (~12% speedup on WM signal computation)
- Fixed top tokens frequency calculation — was using wrong index mapping
- Added category taxonomy reinforcement to `build_wm_enriched()` — 5x taxonomy reps + 5x direct category→member pairs
- Added "Category Taxonomy" toggle to dashboard WM feed sources
- Fixed Memory MAX_DIFFICULTY: 3 → 10 (full 10 difficulty tiers)
- **Full doc sync**: Updated README.md, ROADMAP.md, ARCHITECTURE_SPEC.md, ENVIRONMENTS.md, TRAINING_ROADMAP.md — all were stale (referencing S56-S60)

**Key findings — 310-epoch run analysis:**

| Issue | Detail |
|-------|--------|
| WM balloon | Corpus replenishment adds ~40K edges every 15 epochs, sleepstate removes ~8K. Net +32K/cycle. WM grew from 8K to 25K nodes. |
| Control token bloat | 14 active controls. boost/dampen/prune/scatter consume steps with no measurable accuracy benefit. |
| Dead domains | ConfCal D9, ReadComp D9, Fidelity D3 all at 0%. Escalated too fast, can't recover. |
| Auto-escalation | Threshold too permissive (3 eps at random+10pp). Domains escalate then fail. No de-escalation mechanism. |
| Sparse rotation | 20 domains / 3 per epoch = each domain trains once per ~7 epochs. 315 epochs → only 40-47 eps per domain. |
| TextGen underuse | generate called ~10-130/epoch but no domain successfully operates at D9 (generate-required). |

**Training Results (Epoch 315, v43):**

| Domain | Level | RunAvg | Rand | pp>R | Status |
|--------|-------|--------|------|------|--------|
| WikiComp | D1 | 54% | 50% | +4 | OK |
| AdvMath | D1 | 50% | 50% | +0 | At random |
| TokenMath | D2 | 37% | 33% | +4 | OK |
| SignalRec | D2 | 35% | 33% | +2 | OK |
| Analogy | D2 | 29% | 33% | -4 | Below random |
| Comedy | D3 | 27% | 25% | +2 | OK |
| Equiv | D3 | 26% | 25% | +1 | Marginal |
| Memory | D3 | 25% | 25% | +0 | Stalled |
| Fidelity | D3 | 0% | 25% | -25 | Dead |
| Category | D4 | 22% | 20% | +2 | Marginal |
| EpiRecall | D4 | 28% | 20% | +8 | OK |
| FactsQA | D5 | 24% | 20% | +4 | Marginal |
| Sequence | D5 | 26% | 20% | +6 | OK |
| Logic | D5 | 22% | 20% | +2 | Marginal |
| WordRel | D5 | 23% | 20% | +3 | Marginal |
| GenTrain | D5 | 21% | 20% | +1 | Marginal |
| Kinship | D8 | 23% | 20% | +3 | Just escalated |
| GapDetect | D8 | 24% | 20% | +4 | Marginal |
| ConfCal | D9 | 0% | 20% | -20 | Dead |
| ReadComp | D9 | 0% | 20% | -20 | Dead |

PI: 55.8 | 11 at D4+ | 16/20 above random

**Files changed:**
- `README.md` — full rewrite (architecture, performance, environments, scripts)
- `ROADMAP.md` — full rewrite (current scores, issues, priorities)
- `docs/ARCHITECTURE_SPEC.md` — full rewrite (band fingerprint, 14 controls, split scoring AN)
- `docs/ENVIRONMENTS.md` — full rewrite (20 active domains, current levels)
- `docs/TRAINING_ROADMAP.md` — full rewrite (current state, escalation issues)
- `src/environments/sequence_completion.py` — simplified D1 (single next token)
- `src/environments/equivalence_proof.py` — simplified D1 (identity match)
- `src/environments/category_membership.py` — simplified D1 (echo-match), fixed _valid_answers bug
- `scripts/new_checkpoint.py` — reset running_avgs/episode_counts/domain_levels/epoch on rebuild, clear training_history.json
- `scripts/train_incremental.py` — Memory MAX_DIFFICULTY 3→10, taxonomy reinforcement with dashboard config toggle, WM nodes/edges in history, category taxonomy data feed
- `src/world_model/token_graph_world_model.py` — baseline fingerprint caching, activation threshold 0.15
- `dashboard/index.html` — epoch time WM overlay, taxonomy feed toggle
- `dashboard/serve.py` — fixed top tokens frequency calculation
- `dashboard/config.json` — added taxonomy feed source

**Next session:** Fix WM bloat (disable or reduce corpus replenishment), prune control tokens (14→~8), add de-escalation mechanism, de-escalate dead domains (ConfCal/ReadComp/Fidelity to D1). Consider adding TextGen training domain. Brainstorm new environments for capability expansion.

## Session 76 — 2026-11-21 | Priority: Scoring AN interference, dashboard, training fixes

**Tasks accomplished:**
- Analyzed 296-epoch training run — identified escalation cap bug (ConfCal/ReadComp capped at D8 default) and scoring AN cross-interference
- Fixed escalation caps: all 20 domains now have explicit MAX_DIFFICULTY entries (most at 10, Comedy/Memory/SelfTrain at 3, etc.)
- Fixed max-epoch stop bug: `train_incremental.py` now exits with code 2 when limit reached; `auto_train.py` detects and stops cleanly instead of looping
- Built desktop app via PyWebView (`labyrinth.py` + `~/Desktop/Labyrinth.command`)
- Added tabbed dashboard UI: Training tab (existing), Action Network tab (policy + scoring head params, weight stats, control token charts), World Model tab (placeholder)
- Dashboard now has domain picker with All/None/Stuck presets, max epoch input, and `/an-state` + `/an-config` endpoints in `serve.py`

**Scoring AN catastrophic interference — diagnosis and fix:**
- Identified root cause: when Sequence escalated to D2 at epoch 31, the new signal distribution disrupted Category's learned scoring weights (Category dropped 78%→40%)
- The scoring AN's CE training on mixed-domain batches causes domains to overwrite each other's learned patterns — classic continual learning problem in our own training pipeline
- Evaluated 6 approaches: EWC, Progressive Nets, **Replay Buffer** (selected), Multi-Head, Hypernetworks, Gradient Projection
- **Replay buffer** chosen as most aligned with project principles (additive, no domain-specific engineering, no extra parameters)
- Implementation: module-level `_scoring_replay_buffer` (max 2000 samples) in `train_focused.py`. Each CE update trains on current epoch samples + random sample from buffer. Prevents any single domain's distribution shift from erasing other domains' patterns.
- Lowered scoring AN learning rate from 1e-3 to 3e-4 for more stable updates

**Ideas & concepts tested:**
- 5-option format for all levels tested briefly, then reverted back to per-level option counts (D1=2, D2=3, D3=4, D4+=5) — variable difficulty baselines are more informative for tracking progress
- Replay buffer is itself a continual learning solution applied to our training pipeline — the same problem we're solving at the agent level

**Training / Testing Results:**

296-epoch run analysis (pre-fixes):

| Domain | Level | Avg | Status |
|--------|-------|-----|--------|
| TokenMath | D3 | 42% | Escalating normally |
| FactsQA | D4 | 48% | Escalating normally |
| Category | D1 | 40% | Stuck (was 78%, regressed at ep31) |
| Sequence | D2 | 33% | Stuck after escalation |
| Equiv | D1 | 52% | Stuck (~random) |
| ConfCal | D8 | — | Capped (should be 10) |
| ReadComp | D8 | — | Capped (should be 10) |

**Next session:** Run training with replay buffer + lowered scoring lr. Monitor Category/Sequence/Equiv for recovery. Continue WM tab implementation when ready.

## Session 75 — 2026-11-20 | Priority: Stuck domain signal fixes + env review

**Tasks accomplished:**
- Added 275 sequential teaching sequences to `build_wm_enriched()` and `build_leading_wm.py`: counting 1-25, evens, odds, alphabet a-z, days of week, months (all as sliding windows of length 3-6)
- Changed context activation decay from 0.99999 to 0.9 — gives real recency gradient `[0.729, 0.81, 0.9, 1.0]` over 4-token context
- Added 2 structural channels to band fingerprint (K=40 to 42, total signals 322 to 338):
  - S1 (stat 40): Triangle closure — `sum(min(ew_OA, ew_OB, ew_AB) * act_A * act_B)` for all activated neighbor pairs sharing an edge. Captures math equation and category triangles.
  - S2 (stat 41): Recency gradient alignment — Pearson correlation between edge weights to activated neighbors and their activation values. Positive = strongest edges to most recent tokens.
- Full code review of all 42 training environments against ControlEnv interface

**Key findings — decay and sequential data:**

| Test | Decay=0.99999 | Decay=0.9 | Decay=0.8 | Decay=0.5 |
|------|--------------|-----------|-----------|-----------|
| Step-1 counting [1,2,3,4]->5 (ctx_only AWE) | 80% | **100%** | **100%** | 93% |

Sequential teaching data confirmed working — alphabet (`a->b` 3x stronger than `a->c`), days (`Mon->Tue` 3.4x stronger than `Mon->Wed`). Numbers still dominated by math co-occurrence edges but ctx_only_awe + recency weighting gives clear discrimination.

Decay 0.9 is mathematically certain to discriminate step-1 sequences with the new teaching data. For complex sequences (evens, multi-step hops), the scoring AN needs to learn multi-hop patterns from the structural channels.

**AWE variant testing (from diag_seq_variants.py, enriched WM):**

| Domain | V0:Current | V2:CtxOnly | VA:RecWt | VB:MaxEdge | VD:HiActNb | VU:Rec-Inact |
|--------|-----------|------------|----------|------------|------------|--------------|
| Sequence | 7% | 3% | 3% | 10% | 10% | 3% |
| Category | 70% | **83%** | **83%** | 13% | 10% | 63% |
| Equiv | 33% | 37% | 37% | 33% | 33% | 37% |
| AdvMath | 13% | 20% | 20% | 23% | 13% | 20% |
| WikiComp | 33% | 37% | 37% | 37% | 33% | **47%** |
| **Total** | 31% | **36%** | **36%** | 23% | 20% | 34% |

Note: Sequence raw signal still low because env generates arbitrary arithmetic progressions (step=3, step=5), not just counting. The scoring AN must learn these patterns.

**Environment consistency review (42 training envs):**

| Issue | Count | Details |
|-------|-------|---------|
| Correct ControlEnv base | 40/41 | math_gen.py still on legacy Environment |
| Standard constructor (difficulty, max_rounds) | 28/41 | 6 game envs + 6 custom use non-standard params |
| Standard MC pattern (_get_content_options) | 27/41 | 6 use generation pattern, 1 custom |
| Parameter naming (`rounds` vs `max_rounds`) | 3 envs | cooperative_acquisition, source_evaluation, kinship_reasoning |

**Needed environment fixes (logged to roadmap):**
1. **CRITICAL:** Migrate `math_gen.py` from Environment to ControlEnv
2. Standardize `rounds` -> `max_rounds` in 3 envs
3. Add `difficulty` param to 6 game envs (map internally)
4. Add `max_rounds` to exploration.py and llama_conversation.py
5. Update docs/ENVIRONMENTS.md (stale counts, missing new envs)

**Files changed:**
- `src/world_model/token_graph_world_model.py` — decay 0.99999->0.9, K=40->42 (triangle closure + recency gradient alignment)
- `scripts/train_incremental.py` — 275 sequential teaching sequences in build_wm_enriched()
- `scripts/build_leading_wm.py` — same sequential sequences for leading WM build
- `scripts/diag_stuck_domains.py` — updated K=42, added stat names
- `scripts/diag_seq_variants.py` — new diagnostic (sliding window variant testing)
- `scripts/diag_decay_sweep.py` — new diagnostic (decay value sweep)

**Next session:** Train AN on basic sequences (D1) to verify it learns recency-weighted signal. Then escalate to D2+ with multi-step patterns. Design closed-loop activation area channels for math/equivalence triangulation. Fix math_gen.py ControlEnv migration.

## Session 74 — 2026-11-20 | Priority: Stuck domain signal investigation

**Tasks accomplished:**
- Major codebase cleanup: removed ~4000 lines of dead code, archived legacy modules, unified on activation-based band fingerprint (306ch) as only code path
- Fixed critical `_get_scoring_state` bug: `control_env` was falling through to dead `get_compact_state_structured` path causing `query_with_pivot` AttributeError
- Removed all version toggles: `USE_ACTIVATED`, `pct_diff_only_mode`, old 70-channel path
- Added context_proj migration in checkpoint loading for dimension changes
- Archived 6 legacy modules to `archive/` subdirs, 8 obsolete scripts to `scripts/archive/`
- Created 4 new diagnostic scripts for stuck domain analysis
- Investigated 5 stuck domains: Category, Sequence, Equiv, AdvMath, WikiComp

**Diagnostic: Context Identity Test (`diag_context_identity.py`):**
Context activations DO identify domains clearly — all 5 show GOOD separation.

| Domain | Within-sim | Avg Between-sim | Gap | Verdict |
|--------|-----------|----------------|-----|---------|
| Category | 0.986 | 0.753 | +0.233 | GOOD |
| Sequence | 0.991 | 0.629 | +0.362 | GOOD |
| Equiv | 0.999 | 0.855 | +0.144 | GOOD |
| AdvMath | 0.999 | 0.853 | +0.146 | GOOD |
| WikiComp | 0.837 | 0.714 | +0.123 | GOOD |

Band activation density (contiguous partitioning): Sequence fires ONLY Band 0 (38/304 channels). Equiv/AdvMath fire bands 0,1,4 (111/304). WikiComp fires all bands (151/304).

**Diagnostic: Hash-based Band Partitioning Test:**
Tested `hash(node_id) % P` band assignment to spread tokens across all bands.

| Metric | Contiguous | Hash-based |
|--------|-----------|------------|
| Channels active (Sequence) | 38/304 | 210/304 |
| Channels active (Equiv) | 111/304 | 254/304 |
| Timing per call | 6.1ms | 8.5ms (1.39x) |
| Overhead per 50 epochs | baseline | +22s |

Signal spread improved but option discrimination did NOT improve — raw rank-1 rates stayed at/near random. Hash-based approach reverted.

**Diagnostic: AWE Detail Analysis (`diag_awe_detail.py`) — KEY FINDING:**
Traced raw activation-weighted edge values per option to find the core signal issue.

Category domain — AWE works correctly:
- `banana→fruit` ew=0.606, `banana→includes` ew=0.657 → strong context match
- Wrong answers connect through wrong categories → lower AWE
- Δ(correct-wrong) positive in ~7/10 questions

Sequence/Math domains — AWE is **anti-correlated**:
- Correct `14` has `=` ew=243.8, `+` ew=194.0 → raw_awe=167
- Wrong `12` has `=` ew=**333.2**, `+` ew=**210.6** → raw_awe=**232**
- More frequent numbers have stronger edges to operators regardless of correctness
- Δ values: -64.7, -14.7, -84.1, -81.1, -493.3, -478.3 (massively inverted)

Root cause: AWE measures "how common is this token in math expressions" not "is this the correct answer." Numbers that appear more frequently in training corpus have higher edge weights to `=`, `+`, `*` — these operators dominate AWE via spread activation (act=0.30). The correct answer to `5,8,11,next:` is 14, but 12 and 20 have been in far more sequences overall.

**Stuck Domain Signal Summary:**

| Domain | Raw Rank-1 | Scorer | Random | AWE Signal |
|--------|-----------|--------|--------|-----------|
| Category | 33% | 23% | 20% | Correct direction |
| Sequence | 17% | 20% | 20% | Anti-correlated |
| Equiv | 23% | 20% | 20% | Anti-correlated |
| AdvMath | 13% | 20% | 20% | Anti-correlated |
| WikiComp | 37% | 63% | 50% | Mixed |

**Next session:** Brainstorm and test AWE variations that give correct signal for number/math domains — need to measure context-specific edge relevance rather than global edge strength.

## Session 73 — 2026-11-17 | Priority: Performance, dashboard, cleanup

**Reconstructed from commits.** The original heading gives November 17. Both commits below are dated November 20. The exact work date remains uncertain.

- The [commit labeled S73](https://github.com/qcruz/Labyrinth/commit/c27848088f4a0eb14d29d148ffc11b4365248c74) restored unreachable neighbor processing in `_compute_band_stats`. Several edge statistics had been zero. Limiting one-hop simulation to the 50 strongest neighbors reduced the reported time per call from 24.6 ms to 6.4 ms on a 9,000-node graph. The dashboard also corrected epoch timing and added per-domain history.
- The [cleanup commit cited by the original log](https://github.com/qcruz/Labyrinth/commit/d974e7cc2b89a1ca20cc3d4d595570b9b99a6f47) moved evaluation and scoring onto activation-based fingerprints and archived older paths. Session 74 also discusses the scoring fix. Count it once.

## Session 72 — 2026-11-17 | Priority: WikiComp investigation, WM signal expansion

**Tasks accomplished:**
- Diagnosed WikiComp D1 stuck at random: root cause was WM had no corpus data, so both correct and distractor tokens got near-zero signals
- Fixed unknown-token summary zeroing bug: tokens not in WM vocab got all-zero vectors including context-level summary channels (ch32-47), making activation landscape inconsistent across options
- Added corpus seed to `build_wm_enriched()`: 500 random corpus sequences fed at WM init
- Added adaptive sleepstate pressure: lighter trim when accuracy improving (0.3), standard when flat (0.7), heavier when declining (1.2)
- WikiComp escalated to D2 after fixes — confirmed working
- Ran cross-domain signal audit identifying 5 dead channels (ch0, ch2, ch13, ch22, ch48)
- Replaced 4 dead channels + added 1 new (49 to 50 total):
  - ch0: activation_surprise — act_count vs frequency-based expected (6 domains)
  - ch2: freq_recency_ratio — recency/frequency ratio (needs tuning, currently dead)
  - ch13: context_concentration — fraction of total context activations (1 domain)
  - ch22: nb_activation_std — std of neighbor activation values (3 domains)
  - ch49: activation_rank — rank-normalized activation among options (11 domains, best new signal)

**Training Results (v41 checkpoint, 7 cycles / 75 epochs):**

| Domain | Level | RA | Status |
|--------|-------|------|--------|
| FactsQA | D5 | 0.000 | Just escalated |
| Category | D5 | 0.000 | Just escalated |
| SignalRec | D1 | 0.549 | Near threshold |
| AdvMath | D1 | 0.512 | Climbing |
| Equiv | D2 | 0.397 | Solid |
| ConfCal | D4 | 0.377 | Solid |
| GapDetect | D4 | 0.351 | Solid |
| WikiComp | D2 | 0.126 | Fixed and escalated |
| Fidelity | D3 | 0.000 | Stuck |

PI: 46.15

**Signal Audit Results (50-channel layout):**

| Channel | Name | Domains | Avg Delta |
|---------|------|---------|-----------|
| ch18 | seq_chain_match | 12 | +0.221 |
| ch29 | rank_pair_converge | 12 | +0.149 |
| ch49 | activation_rank (NEW) | 11 | +0.076 |
| ch5 | seq_cooc | 10 | +0.233 |
| ch7 | max_nb_activation | 10 | +0.200 |
| ch0 | activation_surprise (NEW) | 6 | +0.079 |
| ch22 | nb_activation_std (NEW) | 3 | +0.136 |
| ch2 | freq_recency_ratio (NEW) | 0 | dead |

Dead channels (18): ch2, ch32-47 (summaries), ch48 (ctrl_id)

**Next session:** Train on v42 50-channel checkpoint. Consider how to make all signals derivable from full WM context channels only. Tune ch2 (freq_recency_ratio). Investigate whether summary channels (ch32-47) serve the policy AN even if they don't help the scorer.

---

## Session 71 — 2026-11-16 to 2026-11-17 | Grading integrity and generation difficulty

**Reconstructed from four S71 commits.**

- [Signal changes](https://github.com/qcruz/Labyrinth/commit/7fe4cde5719ac0cf6abc1d632e2638bd26b89f28) expanded the input to 49 channels, added a second activation summary from a subset of nodes and revised Advanced Math distractors.
- [Grading correction](https://github.com/qcruz/Labyrinth/commit/4797920b9edc29d851b62beecab40bcf20e9e1fb) fixed a second indexing problem. Calling `optionState` twice could remap an already trimmed answer index. Trimmed indices now stayed local to the pending answers, and 31 environments used the submission result when available. Earlier scores from affected rounds may include grading errors.
- [Generation progression](https://github.com/qcruz/Labyrinth/commit/3c3a53b18372e1006af69fc7c2f865f9e95d7410) introduced assistance at D6–D7, unseeded generation at D8, removal of multiple-choice options at D9 and exact matching at D10. WikiComp also began scaling passage length and option count with difficulty.
- [World Model corrections](https://github.com/qcruz/Labyrinth/commit/2fe9acd6a4128f780db5086e5644997c3fe71915) preserved context summaries for unknown options, adjusted memory trimming to accuracy trends and seeded new models with 500 corpus sequences.

## Session 70 — 2026-11-16 | Stale Activation Fix, Chain Match Fix, TextFidelity Rewrite, Signal Architecture Research

**PI: 0.0** (v37 fresh start, training in progress)

**Tasks accomplished:**

- **Fixed `info["new_question"]` never emitted** — `control_env.py` never set `info["new_question"] = True` after round advances. ALL domains had stale WM activation across rounds — scoring AN trained on accumulated activation from previous questions rather than fresh context. Fixed by emitting the flag after both normal submit and bare submit round resets.

- **Fixed `seq_chain_match` broken by placeholder tokens at scale** — On large WMs (38K+ nodes), `?` tokens enter vocab from corpus data. Chain walk broke on first non-matching context token (like `?` which doesn't appear in teaching sequences like `[4, +, 8, =, 12]`). Fix: skip non-matching context tokens instead of breaking — walk continues to next context token at the same sequence position. TokenMath D2 rank1: 3/30 → 25/30 on large WM.

- **Fixed bidirectional edge lookup in auto-spread** — `activate_context` auto-spread only checked forward edge `(nid, nb_id)`. Now checks both directions: `self._edges.get((nid, nb_id)) or self._edges.get((nb_id, nid))`.

- **Fixed first-step decay after re-activation** — `step_decay_activation()` was called before first state retrieval after fresh activation, reducing signal before it was ever read. Added `skip_decay` flag in `train_focused.py:collect_episodes` — first step after activation/re-activation skips decay.

- **Replaced LlamaConversation with TextFidelity** — LlamaConvo had degenerate behavior: custom `_do_submit` bypassed base class (no submit_data, no new_question), AN learned to spam empty submits for 0.1 reward. Full rewrite of `text_fidelity.py` with 5 difficulty levels:
  - D1: Any non-empty textgen submit = success (teaches generate→submit workflow)
  - D2: Text continuation — predict next tokens, scored by exact + content + overlap match
  - D3: Same as D2 but must retrieve first (retrieve→generate→submit)
  - D4: Llama comparison — same prompt to model and Llama, reward = word overlap
  - D5+: Stricter Llama match — 3+ word overlap required, longer responses

- **Wired up TextFidelity corpus loading** in `train_incremental.py` — loads `data/text_corpus/corpus.json`, filters sequences ≥25 tokens, splits 60/40 known/unknown. Passed to TextFidelityEnv at construction and escalation.

- **Removed dead LlamaConversationEnv reference** — leftover `isinstance` check in `train_incremental.py` caused NameError.

- **Created `docs/SIGNAL_AUDIT.md`** — formal protocol for regular review of WM channel signal discrimination. Documents: when to run audits, per-domain channel discrimination analysis (delta, rank1 rate), scale invariance testing (fresh vs large WM), scoring AN learning verification, activation freshness checks. Includes 29-channel reference table and known issues found.

- **Signal architecture brainstorm** — Explored learned activation embedding as alternative to hand-crafted channels. Analyzed three approaches: (A) raw interaction matrix — K activated nodes × F features per option, (B) learned activation embedding — small encoder module on activated subgraph, (C) WM state delta — option's impact on activation pattern as representation. Also explored "activation probes" — learned vectors that query graph structure. **Decision: continue with hand-crafted channels.** The manual design gives interpretable, auditable signals and the ability to reason about why specific domains succeed or fail. Future work: generalize channel signals to cover more WM data forms rather than learn them.

**Signal architecture analysis — channel taxonomy:**

| Category | Count | Channels | Notes |
|----------|-------|----------|-------|
| Proximity | 8 | act_edge_sum, act_overlap, act_edge_rec, max_nb_act, act_count, act_edge_cnt, edge_distance, act_exclusion | Heavy redundancy — all "how close to activated?" |
| Co-occurrence | 2 | pairwise_cooc, seq_cooc | Unordered sequence sharing |
| Directional | 5 | seq_cooc_fwd, seq_cooc_bwd, peak_fwd, peak_bwd, signed_dir | One-step position checks |
| Structural | 5 | seq_chain_match, harmonic_ovlp, pivot_aff, wt_per_ct, pair_converge | Deepest patterns — chain match strongest |
| Property | 8 | emb_cosine, node_freq, node_rec, node_stab, familiarity, opt_coverage, nb_ratio, ctx_member | Option intrinsics |
| Summary | 8 | activation_summary[0-7] | Shared WM state |

Key insight: **structural channels are underrepresented (5/29) but contain the strongest single discriminator (chain match)**. Proximity is overrepresented (8/29). Future channel design should prioritize structural patterns — multi-hop chains, convergence patterns, sequence position distributions.

**Ideas for future channel generalization:**
- Multi-step chain match (not just consecutive — allow gaps with penalty)
- Sequence position distribution (where does option appear across all shared sequences?)
- Activation cluster coherence (do activated nodes form a tight cluster or diffuse scatter relative to option?)
- Cross-sequence convergence (do multiple different sequences independently predict the same option?)
- Temporal pattern (does the option's relationship to activated nodes follow the temporal order of activation?)

**Files changed:**
- `src/environments/control_env.py` — `info["new_question"] = True` after round reset
- `src/world_model/token_graph_world_model.py` — chain match skip fix, bidirectional edge fix
- `scripts/train_focused.py` — skip-decay flag after activation/re-activation
- `src/environments/text_fidelity.py` — full rewrite with 5 difficulty levels
- `scripts/train_incremental.py` — TextFidelity article loading, LlamaConvo removal
- `docs/SIGNAL_AUDIT.md` — new signal audit protocol document

**Next session:** Investigate TextFidelity runtime issue. Monitor v37 training with fixes applied. Run signal audit on Sequence domain to verify new_question fix improved scoring. Consider adding structural channels from the brainstorm list (multi-step chain, sequence position distribution).

---

## Session 69 — 2026-11-16 | Signal Channel Overhaul — 5 New Channels, Activation Fixes, Architecture Audit

**PI: 0.0** (v37 fresh start, training not yet run)

**Tasks accomplished:**

- **Diagnosed TokenMath D2 stagnation** — Created `scripts/diag_tokenmath_signals.py` to dump per-option WM channel values across 50 questions. Found: 11/29 channels FLAT (saturated at 1.0 for all options at 30K WM), top discriminating channels ANTI-correlated. Scoring AN was at 13% (below 20% random) because input signal was anti-correlated or flat.

- **Implemented `seq_chain_match` (ch18)** — Consecutive positional chain match. For each option, walks backward through context tokens in reverse order, finding the longest chain where context tokens appear at consecutive positions in WM sequences with the option following. First version had bugs: (1) included `?` placeholder breaking chains, (2) matched ANY activated node instead of ordered context. Final version correctly enforces context order. Replaces `seq_cooc_count` (always 1.0).

- **Implemented `pairwise_cooc` (ch3)** — Fraction of directly-activated context nodes that share at least one WM sequence with the option. Recovers lost "match confidence" and "unpositioned relevance" signals from old structured system. Replaces `activated_multihop` (always ~0.001).

- **Implemented `harmonic_overlap` (ch19)** — For each option, gets its top-8 strongest WM neighbors and checks what fraction are in the activated set. Tests whether the option's core associations "resonate" with the current activation pattern — effectively an equivalence check. Replaces `seq_cooc_max`.

- **Implemented `pair_convergence` (ch23)** — Triangulation: counts how many distinct pairs of activated context nodes both independently co-occur with the option. Multiple independent paths converging = geometric signal. Uses combinatorial formula on pairwise_cooc_ct. Replaces `rec_affinity` (always ~0.0004).

- **Implemented `activation_exclusion` (ch24)** — Fraction of the activated node set that this option is directly connected to (neighbors ∩ activated / |activated|). Immediately became **#5 strongest signal** at +0.066 delta. Replaces `dist_affinity` (always ~0.0003).

- **Auto-spread on `activate_context`** — Top-3 strongest content neighbors per directly-activated node at 0.3 weight. Enriches context embedding from 2→7+ nodes without explicit retrieve calls. Filters control tokens (`«...»`) and structural tokens.

- **Sqrt compression on context embeddings** — `sign(x) * sqrt(|x|)` maps ±0.01→±0.10. Context differentiation improved 7x (mean 0.01→0.10).

- **Per-step activation decay** — `step_decay_activation(0.995)` replaces per-step `activate_context` call which was causing activation bloat (7→250 nodes over an episode). Activation now set once per question, decays naturally each step.

- **New control tokens: `«prune»` and `«scatter»`** — Prune: decays weak edges around activated nodes by 0.5x (stackable). Scatter: adds 10 random nodes at 0.1 weight. Both registered with unique control token IDs.

- **Chart duplicate bug fix** — `append_history` deduplicates: if last entry has same epoch, replaces instead of appending.

- **Full architecture audit** — Compared old structured (27ch) vs new activated (38ch) system. Found 4 high-value signals lost in the transition: outside-only relevance, match confidence, unpositioned relevance, and sliding window chain matching. Three of these recovered by new channels.

- **Signal design brainstorm** — Developed geometric/musical metaphor for activation signals: activations as a "constellation" or "chord", options as candidate completions. Channels test different aspects of pattern fit: chain completion (seq_chain_match), resonance (harmonic_overlap), triangulation (pair_convergence), connectedness (activation_exclusion).

**Diagnostic results (TokenMath D2, 50 questions, v35 WM):**

| Channel | Delta | Dir | Notes |
|---------|-------|-----|-------|
| ctx_member | +0.130 | PRO | Option in context (only works when answer is literal) |
| opt_activation | +0.115 | PRO | Option itself is activated |
| act_edge_rec | +0.071 | PRO | Edge recency to activated nodes |
| act_edge_cnt | +0.069 | PRO | Count of activated neighbors |
| **act_exclusion** | **+0.066** | **PRO** | **NEW — #5 strongest signal** |
| node_freq | +0.064 | PRO | Node frequency |
| familiarity | +0.056 | PRO | Overall connectivity |
| pair_converge | -0.053 | ANTI | Triangulation (inverted for math — learnable) |
| nb_ratio | +0.051 | PRO | Neighbor count ratio |
| **harmonic_ovlp** | **+0.038** | **PRO** | **NEW — equivalence resonance** |
| max_nb_act | +0.036 | PRO | Max neighbor activation |
| peak_bwd | +0.033 | PRO | Backward from top-3 |
| seq_cooc_bwd | +0.031 | PRO | Backward directional |
| pairwise_cooc | -0.026 | ANTI | Co-occurrence count (inverted for math — learnable) |
| **seq_chain_match** | **+0.022** | **PRO** | **NEW — consecutive chain match** |

24/29 channels PRO. Scoring AN at 24% (above 20% random) on untrained checkpoint.

**Old vs new channel comparison:**

| Lost Signal (Old) | New Recovery | Quality |
|-------------------|-------------|---------|
| Ch 2: Match confidence (#4 MLP weight) | ch3: pairwise_cooc | Direction inverted but discriminating |
| Ch 4: Unpositioned relevance (#3 MLP weight) | ch3: pairwise_cooc | Partial recovery |
| Ch 13-14: Sliding window fwd/bwd (#1 MLP weight) | ch18: seq_chain_match | Strong ordered chain match |
| Ch 1: Outside-only relevance | ch24: activation_exclusion | Strong new signal |

**Activation lifecycle (per episode):**

| Phase | Activated Nodes | Source |
|-------|----------------|--------|
| Round start: `activate_context` | 5 direct (1.0) + ~8 spread (0.3) = ~13 | One-time per question |
| Per step: `step_decay_activation(0.995)` | 13→12.9→12.8... | Natural decay |
| Control: `retrieve` | +5 multi-hop at 0.2 | AN-directed |
| Control: `focus` | Remove bottom 50% | AN-directed |
| Control: `scatter` | +10 random at 0.1 | AN-directed |
| New question: clear + re-activate | Reset to ~13 | Per round |

**Files changed:**
- `src/world_model/token_graph_world_model.py` — 5 new channels, auto-spread, sqrt compression, step_decay, prune/scatter ctrl IDs (+232 lines)
- `src/environments/control_env.py` — prune and scatter control tokens, stackable limiters (+350 lines)
- `scripts/train_incremental.py` — v37 checkpoint, prune/scatter enabled, chart dedup
- `scripts/train_focused.py` — per-step decay replaces per-step activate_context
- `scripts/auto_train.py` — reverted to all domains
- `scripts/diag_tokenmath_signals.py` — new diagnostic script
- `dashboard/index.html`, `dashboard/serve.py` — minor fixes

**Next session:** Monitor v37 training results. Compare PI progression vs v35/v36. If TokenMath breaks past D2, the new signals are working. Continue architecture audit — check if any remaining weak channels can be improved.

---

## Session 68 — 2026-11-15 | Control signals and training visibility

**Reconstructed from the [S68 commit](https://github.com/qcruz/Labyrinth/commit/14081d9a5c78222ac77fdc63854a79a81ed7d956).**

Control tokens began receiving context signals that had previously been zeroed. Delimiters gave each control a distinct identity in the World Model graph. The scoring network gained a residual connection intended to preserve input signals.

Training began saving JSON history every five epochs at autosave. The browser dashboard displayed the Progress Index, domain averages, difficulty and accuracy against random baselines. It also provided training controls and live logs.

## Session 67 — 2026-11-14 | Answer indexing and difficulty baselines

**Reconstructed from the [S67 commit](https://github.com/qcruz/Labyrinth/commit/647c12ce0356d8a3dcab2532b6b9290c1774aafd).**

Trimming the answer list changed option positions without updating the indices used for grading. The first fix mapped original positions to the trimmed list. Session 71 later addressed repeated trimming within a round.

- Restored two options at difficulty 1 (D1) for Sequence and corrected the binary random baseline from 33% to 50%.
- Required at least three episodes and a ten-percentage-point margin above random for difficulty escalation. Reduced the World Model signal count from 43 to 38.
- LlamaConvo D1 counted any submission as correct to teach the workflow. Its D1 accuracy therefore measured submission behavior, not answer quality.

## Session 66 — 2026-11-13 | Control Token Activation Transforms + Escalation Fix

**Tasks accomplished:**
- **Implemented activation transforms for all 5 control tokens** — controls now directly modify `_ctx_activation`, not just text buffers:
  - `retrieve`: Spreads activation 1-hop from all activated nodes (edge_weight × 0.5 attenuation)
  - `decompose`: Activates pivot-found nodes in `_ctx_activation` (score × 0.7)
  - `review`: Suppresses bottom 10% of weakly activated nodes (deletes from activation dict)
  - `evaluate`: Suppresses activation of removed answer token(s)
  - `absorb`: Passes context through `activate_context()` + strengthens edges between activated nodes weighted by confidence
- **Fixed difficulty level regression bug** — `--only` flag was rebuilding `domain_levels` from filtered `ALL_DOMAINS`, wiping all other domains' saved levels. Now merges into existing saved levels.
- **Changed escalation thresholds** — from flat 40% to progressive `20% + 10% × current_difficulty` (D1→D2 at 30%, D2→D3 at 40%, etc.)
- **New PI formula** — `avg(runAvg% + 100 × (level-1))` rewards both accuracy and difficulty escalation
- **Scaled scoring MLP** — `Linear(13→42,64)→ReLU→Linear(64,32)→ReLU→Linear(32,1)` (4,865 params)
- **v24 split-scoring architecture** — separate policy AN (PPO, lr=5e-4) and scoring AN (CE, lr=1e-3), both TransformerActionNetwork 2L/4h/64d
- **Added 5 inverted channels** (inv_overlap, inv_node_freq, inv_familiarity, inv_nb_ratio, inv_wt_per_ct) — channels 29-33

**Training results (Sequence focused, ep391-400):**

| Domain | Lvl | Avg | Rand | pp>R | RunAvg | Eps |
|--------|-----|-----|------|------|--------|-----|
| Sequence | D1 | 26% | 20% | +6 | 27% | 103 |

- Sequence was previously stuck at random (18-20%). Now hitting 27% running avg with 34% peaks.
- Activation transforms confirmed providing discriminating signal to scoring MLP.

**Control usage (Sequence, 10 epochs):**

| Control | Count |
|---------|-------|
| optionState | 1918 |
| submit | 1545 |
| absorb | 457 |
| review | 453 |
| decompose | 446 |
| generate | 437 |
| evaluate | 363 |
| retrieve | 334 |

**Top workflows:** `optionState→optionState→optionState→submit` (90), `optionState→submit` (64)

**Files changed:**
- `src/environments/control_env.py` — activation transforms for retrieve, decompose, review, evaluate, absorb
- `scripts/train_incremental.py` — domain_levels merge fix, progressive escalation thresholds, PI formula update
- `src/neural_net/transformer_action_network.py` — scaled scoring MLP (42→64→32→1)
- `src/world_model/token_graph_world_model.py` — inverted channels, activation summary fixes
- `CLAUDE.md` — updated PI section, v24 notes

**Next session:** Code cleanup pass to remove unused functions slowing down training. Then full-domain training block.

---

## Session 65 — 2026-11-11 | Activation Summary + D1 Diagnosis + LlamaConvo Fix

**Tasks accomplished:**
- **Diagnosed D1 domain stagnation** — created `scripts/diag_d1_signals.py` to analyze WM channel values for stuck D1 domains (Memory, Category, Sequence, Logic, Equiv, AdvMath). Root cause: cross-domain gradient interference in shared scoring MLP. Channels have opposite discriminating value across domains (e.g., `edge_cnt` favors correct in TokenMath but anti-discriminates in Sequence). MLP converges to ineffective compromise weights.
- **Designed and implemented WM Activation State Summary** — 8 high-level features computed from `_ctx_activation` appended to each option's channel vector, giving the scoring MLP global activation context for domain-adaptive channel weighting:
  - `n_activated_norm`, `mean_activation`, `activation_entropy`, `mean_degree_norm`, `edge_density`, `n_sequences_norm`, `mean_hub_norm`, `activation_spread`
  - Channel layout expanded: 29 option channels + 8 activation summary + 1 ctrl_id = 38 total
  - Scoring MLP auto-migrates from 29→37 inputs via existing dimension detection logic
- **Fixed LlamaConvo generate→submit workflow** — `_do_generate()` now fills `output_buffer` directly so `generate→submit` is a valid D1 workflow without requiring `optionState`
- **Fixed LlamaConvo channel mismatch** — `_do_option_state` routed through `_get_scoring_state()` (30ch activated path) instead of calling `get_compact_state_structured()` directly (26ch)
- **Re-enabled LlamaConversation** in training rotation
- **Reduced domains per epoch** from 4 to 3, removed GenTrain as fixed domain
- **Fixed pre-existing bug** — `_sequence_count` → `_sequence_counter` in seq coverage computation

**Diagnostic results (D1 channel discrimination):**

| Domain | Channels favoring CORRECT | Channels favoring DISTRACTOR | Avg rank (1=best, 3=random) |
|--------|--------------------------|-----------------------------|-----------------------------|
| Sequence | 4 | 21 | ~3.0 |
| Logic | 0 | multiple | ~3.0 |
| Memory | few | many | ~3.0 |

**Training epochs 445-473** (autorun, various blocks):

| Domain | Lvl | Avg | Rand | pp>R | RunAvg |
|--------|-----|-----|------|------|--------|
| GapDetect | D4 | 64% | 20% | +44 | 33% |
| GenTrain | D3 | 54% | 20% | +34 | 44% |
| ReadComp | D3 | 55% | 20% | +35 | 43% |
| Kinship | D2 | 55% | 20% | +35 | 38% |
| WordRel | D3 | 52% | 20% | +32 | 15% |
| EpiRecall | D1 | 34% | 20% | +14 | 34% |
| AdvMath | D1 | 15% | 20% | -5 | 16% |
| Logic | D1 | 21% | 20% | +1 | 21% |
| Memory | D1 | 23% | 20% | +3 | 22% |
| Sequence | D1 | 16% | 20% | -4 | 18% |

**Files changed:**
- `src/world_model/token_graph_world_model.py` — `_compute_activation_summary()`, expanded `get_compact_state_activated()` to 38ch, `activated_num_signals()` → 38
- `src/environments/llama_conversation.py` — generate→submit fix (output_buffer), scoring state routing fix
- `scripts/train_incremental.py` — 3 domains/epoch, GenTrain not fixed, LlamaConvo re-enabled
- `scripts/diag_d1_signals.py` — new diagnostic script for D1 channel analysis
- Various env fixes: comedy, kinship, logic, reading_comp, wiki_comp, word_relations

**Next session:** Review 5-epoch training results with activation summary. Monitor whether D1 domains begin improving with the new MLP context. Continue training if positive signal.

---

## Session 64 — 2026-11-09 | WM-State Scoring Phase 1 — Implementation & Testing

**Tasks accomplished:**
- **Activation-based WM scoring implemented** (Phase 1 of WM-State Scoring):
  - `activate_context(tokens)` — absorbs context tokens with long-tail decay (0.99999 per token), no spreading
  - `clear_context_activation()` — resets activation state
  - `get_compact_state_activated(option_tokens)` — 14-channel feature vector per option from activation state
  - `activated_num_signals()` returning 14 (13 data + 1 ctrl_id)
  - Pre-computed embedding centroid for O(1) cosine similarity per option
  - `_direct_activated` set for efficient seq_cooc computation
- **13 activation-relative channels**: act_edge_sum, act_overlap, act_edge_rec, act_multihop, emb_cos, seq_cooc, opt_activation, max_nb_act, node_freq, node_rec, node_stab, familiarity, act_count
- **ControlEnv activated mode**: Added `use_activated` flag to `set_tools()` and `_get_scoring_state()` helper — `_do_evaluate` and `_do_submit` use correct scoring method
- **Dynamic scoring head**: AN's `scoring_head` now uses `num_signals - 1` instead of hardcoded 26, adapts to both 27-ch structured and 14-ch activated
- **Full training pipeline wired**: `train_focused.py` `collect_episodes` and `build_an` support `use_activated` parameter, `train_incremental.py` has `USE_ACTIVATED` flag
- **WordRel D1 A/B training comparison** completed (25 epochs x 5 eps each)
- **Full-domain activated training run** started (all domains D1, 5 epochs, fresh AN)

**A/B Test Results — WordRel D1 (25 epochs x 5 eps):**

| Metric | A: Structured (27ch) | B: Activated (14ch) |
|--------|---------------------|---------------------|
| Peak accuracy | 77% (ep 24) | 63% (ep 18) |
| Final accuracy | 69% (ep 25) | 62% (ep 25) |
| Early avg (ep 1-5) | 42% | 34% |
| Late avg (ep 21-25) | 72% | 54% |
| Total time | 457s | 211s |
| Time/epoch | 18.3s | 8.4s |
| Speedup | 1.0x | 2.2x faster |

**Channel discrimination (from earlier scoring test):**
- Strong signal: max_nb_activation (+0.33), seq_cooccurrence (+0.26), activated_overlap (+0.15), emb_cosine (+0.08)
- Speed: 6.5x faster at 4 ctx tokens, 14.1x faster at 22 ctx tokens vs structured

**Key design decisions:**
- No activation spreading on context absorption — only directly activated tokens. Spreading happens via `retrieve` control token.
- Embedding centroid computed once per scoring call, not per option
- `_direct_activated` set (tokens in `_ctx_activation_count`) avoids iterating full activation map for seq_cooc

**Files changed:**
- `src/world_model/token_graph_world_model.py` — activation fields, activate_context, clear_context_activation, get_compact_state_activated, activated_num_signals
- `src/environments/control_env.py` — use_activated flag, _get_scoring_state helper
- `src/neural_net/transformer_action_network.py` — dynamic scoring_head size from num_signals
- `scripts/train_focused.py` — use_activated support in collect_episodes and build_an
- `scripts/train_incremental.py` — USE_ACTIVATED flag, v19 checkpoint, all domains D1
- `scripts/test_activated_scoring.py` — A/B speed/channel test
- `scripts/test_activated_training.py` — A/B training comparison
- `docs/WM_STATE_SCORING.md` — full design document

**Next session:** Review full-domain activated training results. If accuracy is viable, continue training. Investigate channels that underperform vs structured to close the gap.

---

## Session 63 — 2026-11-09 | Control unblock, GenTrain fixes, WM-State Scoring concept

**Tasks accomplished:**
- Removed `_is_control_available` overrides from all 43 environments — AN has full control vocabulary everywhere
- GenTrain: percentile-based difficulty re-ranking, distractor gradient by difficulty, cumulative difficulty mix, removed STOP_WORDS filter
- Continuous sleepstate pressure ramp: 20K node / 100K edge soft caps, superlinear above cap, multi-pass forgetting
- FactsQA and Category D9/D10: TextGen generate mode with natural language question templates
- Added `--only` and `--epochs` CLI args to train_incremental.py for focused domain training
- Fixed auto_train.py subprocess output buffering
- Ran 4 auto-training cycles (ep 1112→1132), all controls active across all domains

**Training Results (ep 1112→1132, 4 cycles):**

| Domain | Lvl | C1 Avg | C4 Avg | RunAvg | pp>R | Eps |
|--------|-----|--------|--------|--------|------|-----|
| WordRel | D9 | 36% | 45% | 41% | +25 | 80 |
| GapDetect | D8 | 45% | 41% | 44% | +21 | 27 |
| FactsQA | D8 | 24% | 28% | 26% | +8 | 34 |
| Category | D8 | 23% | 23% | 21% | +3 | 29 |
| ConfCal | D6 | 43% | 40% | 38% | -10 | 74 |
| ReadComp | D5 | 53% | 60% | 54% | +40 | 45 |
| Kinship | D5 | 44% | 42% | 39% | +22 | 37 |
| TokenMath | D5 | 34% | 31% | 31% | +11 | 82 |
| Logic | D5 | 19% | 20% | 21% | +0 | 37 |
| EpiRecall | D4 | 27% | 29% | 30% | +9 | 37 |
| GenTrain | D3 | 37% | 40% | 39% | +20 | 90 |
| Equiv | D3 | 23% | 28% | 25% | +8 | 54 |
| Sequence | D2 | 31% | 30% | 30% | +10 | 82 |
| AdvMath | D1 | 9% | 16% | 18% | -4 | 79 |
| Memory | D1 | 26% | 30% | 25% | +10 | 79 |
| WikiComp | D1 | 21% | 24% | 23% | +4 | 82 |
| Comedy | D1 | — | — | 24% | — | 27 |

**D1 domain investigation:**
- D1 domains (AdvMath, Memory, WikiComp, Comedy) all stuck below 40% escalation threshold
- WM has 23 negative number tokens (-1 through -27) with decent connectivity — present from corpus, not AdvMath absorb
- Absorb now unblocked in all envs, negatives should accumulate further
- Profiled per-step speed: WikiComp 5 steps/s vs FactsQA 37 steps/s — 7x slower due to 25-token context (WM channel computation scales with context length)

**Ideas & concepts tested:**

WM-State Scoring concept (documented in `docs/WM_STATE_SCORING.md`):

The fundamental bottleneck is that 15 of 26 WM channels iterate over every context token per option. The proposed solution eliminates context iteration entirely by making the WM activation state the representation of context:

1. Context tokens are absorbed into WM on arrival, setting activation/recency values with long-tail decay that encodes temporal order (A=0.99998, B=0.99999, C=1.0 → C is newest)
2. No K limit — any length context gets compressed into WM node activation values
3. Scoring reads option's relationship to activated nodes directly: `sum(edge_weight × neighbor.activation)` instead of iterating context tokens
4. Control tokens modify WM activation state instead of a flat token buffer: retrieve re-activates nodes, review attenuates weak activations, decompose spreads activation to 2-hop neighbors
5. Cost becomes O(option_neighbors) per option instead of O(context_length × channels)
6. The MLP must learn to read minute activation differences as compressed data

This aligns with the project's long-term vision: the WM IS the agent's working memory, not a lookup table. Context absorption is continuous, and the agent's "active mental state" is the activation pattern in the WM graph.

**Next session:** Implement Phase 1 of WM-State Scoring — activation-based channel replacement, test on WordRel D1. Then continue D1 domain training.

---

## Session 62 — 2026-11-09 | GenTrain DB system, GapDetect D6-D10, diverse data sources, auto-training prep

**Tasks accomplished:**
- **GenTrain Question Database** (`src/data_generators/gentrain_db.py`): New persistent JSON database replaces raw passage cache. Per-question stats (attempts, correct, difficulty_tier, domain_tags, retired). Passage-local distractors (from same passage, not random words). Freshness-weighted sampling (inverse sqrt). Empirical difficulty adjustment after 10+ attempts. Auto-retirement after 20+ attempts if mastered (>80%) or broken (<10%).
- **No stop word filter**: Removed all stop word filtering — every token position is maskable including punctuation. Model must learn common words and punctuation patterns naturally.
- **Punctuation preserved in tokenizer**: `tokenize_simple()` in fetch_general_train.py no longer strips punctuation, just lowercases.
- **Diverse data sources**: fetch_general_train.py expanded with Wikipedia random (30%), Wikipedia topic (25%), Simple Wikipedia (15%), Wikiquote (10%), Wiktionary (10%), corpus/books fallback. `--rotate` flag retires stale passages and fetches replacements. `--status` shows DB stats.
- **Domain auto-tagging**: Keyword-based classification across 10 domains (science, geography, history, math, literature, etc.) stored per question.
- **GapDetect D6-D10 implemented**: D6-D8 use natural language question pools (answerable/misleading/nearmiss/unanswerable). D9-D10 require TextGen output. D9 checks answer-contains, D10 checks exact match. Constructor updated with `_use_nl` (D6+) and `_use_textgen` (D9+) flags.
- **ALWAYS_INCLUDE_GROUPS**: Group-based always-include mechanism replaces exact-name matching. GenTrain always appears in every epoch regardless of difficulty level escalation.
- **Per-domain control tracking**: `domain_controls` dict tracks control token usage per domain group. Output includes per-domain control breakout table.
- **Bare submit advances rounds** (S61 fix): Bare submit now calls `_on_content_selected(-1, "", info)` — advances round like a wrong answer + extra penalty. Previously caused infinite loops.
- **Output table sort order fixed**: Results now sorted by difficulty level descending (highest first).
- **Sequential domain rotation confirmed**: Domains rotate sequentially via `rotate_idx`, GenTrain excluded from rotation and always included.
- **Multiple environment expansions**: Analogy D6-D10 (NL questions, TextGen), Logic D6-D10, Noise D6-D10, WordRel D8-D10 (homophones, NL, TextGen).

**Training / Testing / Benchmark Results:**

Incremental training v18, epochs 838-872, persistent WM:

| Domain | Lvl | Avg | RunAvg | Eps | Notes |
|--------|-----|-----|--------|-----|-------|
| WordRel | D7 | 47% | 48% | 186 | Stable at cap |
| GapDetect | D6 | 63% | 56% | 42 | Freshly escalated, climbing |
| ReadComp | D1 | 38% | 41% | 72 | Flagged for escalation |
| Kinship | D1 | 51% | 52% | 87 | Solid |
| FactsQA | D1 | 56% | 54% | 94 | Solid |
| Category | D1 | 46% | 48% | 85 | Stable |
| Sequence | D1 | 42% | 43% | 78 | Stable |
| Equiv | D3 | 22% | 21% | 3 | Freshly escalated |
| TokenMath | D1 | 35% | 36% | 91 | Slow climb |
| Memory | D1 | 25% | 24% | 68 | Near random |
| GenTrain | D1 | 22% | 22% | 34 | New DB, honest distractors |
| AdvMath | D1 | 19% | 18% | 64 | Near random |
| Logic | D1 | 21% | 20% | 59 | Near random |
| WikiComp | D1 | 28% | 27% | 71 | Slightly above random |
| Comedy | D1 | 30% | 31% | 55 | Above random |
| Analogy | D1 | 24% | 23% | 48 | Near random |
| EpiRecall | D1 | 22% | 21% | 45 | Near random |
| SignalRec | D1 | 35% | 34% | 52 | Above random (33% baseline) |
| ConfCal | D1 | 52% | 51% | 61 | Above random (50% baseline) |

WM: 12,411 nodes, 34,128 edges at ep 872.

**Key design decisions:**
- GenTrain uses passage-local distractors only — ensures similar WM signal characteristics, making questions genuinely challenging rather than trivially distinguishable from random word salad.
- No artificial filters on maskable positions — the model needs to learn everything including stop words and punctuation.
- GenTrain as always-included domain — benefits all other domains over time by providing diverse cloze training.

**Next session:** Build auto_train.py wrapper for continuous autonomous training (5 epochs + sleepstate + periodic GenTrain refresh). Goal: run training autonomously without intervention.

---

## Sessions 60-61 — 2026-11-07/08 | Comedy env, WordRel D8, auto-escalation, per-round step cap, GeneralTrain env, bare submit fix

**Tasks accomplished:**
- Comedy env added (relation humor). WordRel D8 homophones. Auto-escalation with scaled thresholds. 6 new training domains.
- Per-round step cap enforced in ControlEnv (max_steps_per_round default 6). Escalating step cost 0.08 x step_number per round. max_rounds reduced to 20 across all domains.
- GeneralTrain env created — cloze-style training on cached web text. D1-D5 MC, D6-D8 TextGen.
- Bare submit fix: now advances rounds like a wrong answer + extra penalty, preventing infinite loops.

(Detailed results in commit messages — these sessions were not logged individually.)

---

## Session 59 — 2026-11-06 | Persistent WM, sleepstate forgetting, 27-channel MLP, incremental training ep 278-327

**Tasks accomplished:**
- **Persistent World Model**: WM state now saved in checkpoint (`wm_state` key) and loaded on resume. WM no longer rebuilt fresh each run — decay, sleepstate effects, and absorbed data accumulate across sessions.
- **Sleepstate forgetting** (`sleepstate_forget()` in WM): Probabilistic edge removal between training sessions. Edges qualify when weight AND recency AND count are all below adaptive thresholds. Each qualifying edge has a removal probability. Orphaned nodes (zero remaining edges) are tombstoned.
- **Adaptive forgetting pressure**: Two parameters control aggressiveness — `forget_pressure` (0.0-1.0) and `forget_target_edges` (desired WM size). Scale formula: `pressure * (1 + sqrt(size_overshoot))` — sub-linear growth prevents cliff-edge removal. Training runs at pressure=1.0/target=15K (aggressive), production would use 0.1/500K (minimal).
- **Sleepstate consolidation** (`sleepstate_consolidate()`): Creates transitive edges — for paths A->B->C where both edges are strong, creates weak direct A->C edge. Max 1000 new edges per pass.
- **Corpus replenishment**: Every 15 epochs, feeds 200 random corpus sequences to WM to counterbalance trimming.
- **27-channel WM system**: 15 original channels + 10 atomic features (A-J) + 1 candidate slot + 1 control token ID = 27 per option. Scoring MLP updated to `Linear(26,32)->ReLU->Linear(32,1)` (481 params).
- **LlamaConvo dropped from training**: Validated at 100%, too slow due to Llama API calls (~3-5 min per conversation). Commented out of ALL_DOMAINS.
- **WordRel bumped to D7**: Max difficulty — all 7 question types (synonyms, antonyms, definitions, analogies, chains, odd-one-out, relation ID).
- **LlamaConversation channel fix**: Line 404 had hardcoded `[:15]` for channel slicing — fixed to dynamic `opt_t.shape[1] - 1`.
- **Domain selection**: Returned to pure random shuffle (3 of 14 domains per epoch). Bottom-performer priority tested and rejected by user.

**Training / Testing / Benchmark Results:**

Incremental training v18, epochs 278-327, persistent WM, pressure=1.0:

| Domain | Running Avg (ep 278-327) | Previous (S58) | Trend |
|--------|-------------------------|-----------------|-------|
| FactsQA D1 | 57.1% | 53.8% | +3.3pp |
| Category D1 | 50.3% | 51.5% | -1.2pp (stable) |
| Sequence D1 | 42.7% | 32.8% | +9.9pp |
| TokenMath D1 | 34.4% | 55.5% | -21pp (regression) |
| Equiv D1 | 45.1% | 49.2% | -4.1pp |
| Kinship D1 | 57.6% | 55.7% | +1.9pp |
| GapDetect D1 | 57.5% | 87.2% | -30pp (regression) |
| Memory D1 | 24.1% | 24.0% | flat |
| SelfNoise D3 | 44.8% | 52.6% | -7.8pp |
| LlamaConvo | 100% | 100% | dropped mid-session |
| AdvMath D1 | 17.0% | 21.2% | -4.2pp (~random) |
| Logic D1 | 21.0% | 35.7% | -15pp (regression from focused) |
| WikiComp D1 | 27.0% | 12.5% | +14.5pp |
| SelfTrain D1 | 32.9% | 26.1% | +6.8pp |
| WordRel D7 | ~48% | 48.1% (focused) | stable at D7 |

Notable: TokenMath and GapDetect regressed from S57-S58 peaks. Likely due to (1) v17->v18 migration resetting scoring_head/option_proj layers for new 26-channel input, (2) persistent WM with aggressive forgetting vs fresh enriched WM each run. Logic regressed from focused training peak (35.7%) back toward random in interleaved setting — focused gains didn't fully transfer.

**WM Size Progression (persistent, pressure=1.0):**

| Checkpoint | Nodes | Edges | Sleepstate Effect |
|-----------|-------|-------|-------------------|
| ep 278 (start) | 866 | 12,242 | Enriched WM loaded |
| ep 322 (resumed) | 4,132 | 102,032 | Grew from training |
| ep 322 (post-sleep) | 4,116 | 76,274 | -26,758 forgotten, +1,000 consolidated, 16 tombstoned |
| ep 327 (current) | 4,252 | 81,599 | Net growth slowing |

WM growing from training absorption but sleepstate is counterbalancing. At pressure=1.0 with target=15K, forgetting removes ~25% of edges per pass. Convergence toward target is gradual due to sub-linear scaling.

**MLP Scoring Head Analysis (epoch 327):**

| Rank | Channel | Eff Contrib | % of Max |
|------|---------|-------------|----------|
| 1 | seq_fwd (13) | 1.418 | 100% |
| 2 | edge_rec (6) | 0.967 | 68% |
| 3 | unpos_rel (4) | 0.947 | 67% |
| 4 | match_conf (2) | 0.914 | 64% |
| 5 | outside_rel (1) | 0.851 | 60% |
| 6 | opt_familiar (11) | 0.829 | 58% |
| 7 | seq_cooc (12) | 0.811 | 57% |
| ... | ... | ... | ... |
| 26 | candidate_slot (25) | 0.462 | 33% |

Group breakdown: Original (ch 0-14) = 66.4%, Atomic A-J (ch 15-24) = 31.1%, Candidate slot = 2.5%.
Spread: 3.07x max/min ratio, 7.7% top-1 dominance — healthy differentiation, no single channel overwhelms.

Key neuron patterns: Neuron 4 (strongest positive w2) combines low seq_cooc/seq_fwd with high familiarity — novelty-seeking. Neuron 23 (strongest negative) penalizes high edge_aff + seq_fwd + edge_rec — suppresses "too obvious" matches. multihop_rec appears in 3/5 top negative neurons — MLP learned to discount multi-hop signals.

**Control usage (avg per epoch, ep 278-282 sample):**

| Control | Count/ep |
|---------|----------|
| optionState | 1,105 |
| submit | 874 |
| decompose | 614 |
| review | 570 |
| absorb | 390 |
| evaluate | 390 |
| retrieve | 335 |
| generate | 30 |

Top combos: optionState->submit (742), decompose->optionState->submit (143), optionState->review->submit (108), absorb->optionState->submit (106).

**Ideas & concepts tested:**
- Persistent WM validated — sleepstate effects accumulate across sessions, WM size converges under pressure
- Adaptive forgetting formula (sub-linear sqrt scaling) prevents cliff-edge removal that destroyed 94K->8K edges in first attempt (linear scaling with 4x multipliers)
- Bottom-performer domain priority tested and rejected — user preferred random shuffle for more natural coverage
- LlamaConvo confirmed dispensable for training — 100% accuracy means no learning signal, and API overhead dominates runtime
- MLP has learned meaningful channel weighting — seq_fwd as clear #1 makes architectural sense for content selection

**Files changed:**
- `src/world_model/token_graph_world_model.py` — Added `sleepstate()`, `sleepstate_forget()`, `sleepstate_consolidate()`, adaptive pressure parameters (+167 lines)
- `scripts/train_incremental.py` — Persistent WM load/save, sleepstate integration, corpus replenishment, domain config updates (+225/-77 lines)
- `src/environments/llama_conversation.py` — Fixed hardcoded channel slice `[:15]` -> `[:n_data_ch]`
- `docs/ARCHITECTURE_SPEC.md` — Updated 27-channel table, sleepstate/forgetting docs, adaptive pressure settings

**Next session:** Continue incremental training blocks. Monitor WM size convergence. Investigate TokenMath/GapDetect regressions — may need more training time for 26-channel MLP to recover. Consider SelfQuiz and DreamState roadmap items.

---

## Session 58 — 2026-11-04 | WordRelations D1-D7, relational meta-vocabulary, Logic breakthrough

**Tasks accomplished:**
- **WordRelations expanded to 7 difficulty levels**: D1 synonyms, D2 +antonyms, D3 +definitions, D4 +analogies ("A is to B as C is to ?"), D5 +two-hop chains ("synonym of opposite of X"), D6 +odd-one-out (group outlier detection), D7 +relationship identification (meta-relational reasoning).
- **New word data**: Intensity scales (14 scales, e.g. content→happy→joyful→ecstatic→euphoric), part-whole pairs (30 pairs, e.g. wheel/car, page/book), category membership (9 categories with 7-10 members each). Teaching sequences: 758→1477. WM: 714→866 nodes, 9932→12264 edges.
- **Relational meta-vocabulary**: Taught WM that relational terms themselves are synonymous — "opposite"/"not"/"antonym" linked as synonyms, "synonym"/"means"/"same_as" linked, "defined_as"/"is"/"definition" linked. 48 meta-sequences.
- **WordRelations added to incremental training**: WordRel_lv1 added to ALL_DOMAINS in train_incremental.py. Domain count 15→16.
- **Focused training script**: `scripts/train_focused_wordrel_logic.py` — resumable focused training on WordRel + Logic with per-epoch breakdown.

**Training / Testing / Benchmark Results:**

Focused training on WordRel + Logic, 45 epochs total (ep 247→312), loaded from incremental v17 checkpoint:

| Phase | Epochs | WordRel Level | WordRel Avg | WordRel Peak | Logic D1 Avg | Logic Peak |
|-------|--------|---------------|-------------|-------------|-------------|------------|
| 1 (D1 syn only) | 247-257 | D1 | 49.5% | 59% | 14.5% | 16% |
| 2 (D1→D3 chained) | 257-267 | D3 | 72.2% | 80% | 19.0% | 27% |
| 3 (D3 continued) | 267-282 | D3 | 70.2% | 85% | 20.6% | 26% |
| 4 (D4 analogies) | 282-292 | D4 | 67.3% | 77% | 31.1% | 37% |
| 5 (D7 all types) | 292-312 | D7 | 48.1% | 54% | 35.7% | 45% |

Key observations:
- **WordRel D7 at 48% = +28pp above random** with all 7 question types (synonyms, antonyms, definitions, analogies, chains, odd-one-out, relation ID)
- **WordRel D3 peaked at 85%** — strong synonym/antonym/definition recognition
- **Logic D1 broke through** from ~20% plateau to sustained 30-45% range (+15-25pp above random)
- Logic improvement correlated with expanded WM vocabulary (866 nodes with categories, intensity, part-whole data)
- Analogy questions learned quickly (D4 recovered from 46% dip to 77% within 5 epochs)

**Control usage / environment interaction:**

| Epoch Range | Top Combo | Submit Rate | Retrieve Trend |
|-------------|-----------|-------------|----------------|
| 247-267 | optionState→submit (95) | High | Low (~100/ep) |
| 282-292 | optionState→submit (63) | Medium | Rising (~140/ep) |
| 302-312 | optionState→submit (69) | Medium | High (~200+/ep) |

Retrieve usage climbed steadily as training progressed — model learning to query WM before answering. Decompose and review used as enrichment steps in secondary combos.

**Ideas & concepts tested:**
- Relational meta-vocabulary hypothesis validated: teaching WM that relationship terms are synonymous improves cross-phrasing generalization
- Expanded WM vocabulary (intensity/part-whole/categories) appeared to help Logic D1 break through its plateau
- D7 question types (chains, odd-one-out, relation ID) are fundamentally harder — require multi-step reasoning the architecture is learning gradually
- Logic D1 still architecturally limited for negation/conditional structure (identified last session)

**Next session:** Run WordRel D7 in main incremental training. Consider adding higher WordRel difficulties to domain list. Investigate what's driving Logic improvement — is it WM size, training time, or the combined training signal from WordRel? Update ROADMAP with validated results.

---

## Session 57 — 2026-11-04 | Context stripping fix, Memory redesign, 4 new domains

**Tasks accomplished:**
- **Context stripping bug fix (CRITICAL)**: Removed all context stripping from `_do_submit` in `control_env.py`. Old code used `set(candidates)` filtering which stripped problem tokens that matched distractors (e.g., "13" in "13-2=?" when 13 is a distractor). WM handles self-exclusion internally — graph channels use per-option filtered context, positional channels use full context.
- **Memory D1 redesign**: Swapped D1 from random sequences (unsolvable by WM) to ordered domains (days/months from WM teaching data). D2 becomes random sequence recall requiring absorb. Created `ORDERED_DOMAINS_WM` (days/months) and `ORDERED_DOMAINS_ALL` (5 domains). Weighted question distribution toward after/before/next/previous (3x) over ordinal/last (1x).
- **Diagnostic script**: `scripts/diag_scoring_channels.py` — dumps MLP channel importance, per-option channel values, DISCRIMINATES/ANTI flags. Key finding: seq_fwd is #1 channel at 11.4%.
- **WikiCompletionEnv** (NEW): Fill-in-the-blank passage completion from corpus. D1: same-topic distractors, D2: cross-domain distractors, D3: multi-token gaps. `src/environments/wiki_completion.py`.
- **SelfTrainEnv** (NEW): AN-directed learning. Three-phase rounds: pick topic → study passage → quiz. 10 topic pools (chemistry, physics, biology, etc.). Absorption bonus (+0.5) incentivizes absorb→quiz connection. `src/environments/self_train.py`.
- **Added 4 domains to incremental training**: AdvMath_lv1, Logic_lv1, WikiComp_lv1, SelfTrain_lv1. Domain count 11→15.

**Key bugs fixed:**
- Context stripping in `_do_submit` was the PRIMARY cause of Equiv/TokenMath stuck at 30%. Set-based filtering removed problem tokens matching distractors, zeroing all WM signal.

**Training Results — Focused test (4 new domains, 10 epochs, NOT saved to checkpoint):**

| Domain | Ep 1 | Ep 5 | Ep 10 | Random | Trend |
|--------|------|------|-------|--------|-------|
| Logic_lv1 | 15% | 6% | 35% | 20% | Strong late surge |
| WikiComp_lv1 | 23% | 22% | 19% | 20% | Flat (needs leading WM) |
| AdvMath_lv1 | 13% | 17% | 21% | 20% | Slight climb |
| SelfTrain_lv1 | 26% | 31% | 12% | 20% | Volatile, peaked ep 4-5 |

**Training Results — Incremental v17 (ep 238-247, 15 domains, 3/epoch):**

| Domain | Session Avg | Previous (ep 223-227) | Delta |
|--------|-----------|----------------------|-------|
| GapDetect D1 | 87.2% | 91% | -4pp |
| TokenMath D1 | **55.5%** | 30% | **+25.5pp** |
| Kinship D1 | 55.7% | 51% | +4.7pp |
| FactsQA D1 | 53.8% | — | — |
| SelfNoise D3 | 52.6% | 40% | +12.6pp |
| Category D1 | 51.5% | 55% | -3.5pp |
| Equiv D1 | **49.2%** | 31% | **+18.2pp** |
| Sequence D1 | 32.8% | 35% | -2.2pp |
| SelfTrain D1 | 26.1% | — | NEW (+6pp) |
| Memory D1 | 24.0% | 24% | 0pp |
| AdvMath D1 | 21.2% | — | NEW (~random) |
| Logic D1 | 16.8% | — | NEW |
| WikiComp D1 | 12.5% | — | NEW (below random) |
| LlamaConvo D1 | 100% | 100% | 0pp |

**Control usage (avg per epoch):**

| Control | Count/ep |
|---------|----------|
| optionState | 1137 |
| submit | 821 |
| review | 493 |
| decompose | 472 |
| absorb | 436 |
| evaluate | 321 |
| retrieve | 320 |
| generate | 30 |

**Top control combos:** optionState→submit (1340), submit alone (321), optionState→optionState→submit (181), optionState→review→submit (180), decompose→optionState→submit (164), absorb→optionState→submit (164).

**Ideas & concepts tested:**
- Context stripping was the root cause of math domain stagnation — not MLP dilution as initially hypothesized. The MLP already weighted seq_fwd as #1 channel (11.4%), but the signal was being zeroed by the bug.
- Memory D1 ordinal questions (first/last) still unsolvable because cyclic WM wrapping makes all day/month tokens identical. After/before/next questions work via sliding window. User decided to let MLP learn patterns through training rather than hand-feeding ordinal data.
- WikiComp needs the leading WM (45K nodes) — enriched WM (393 nodes) has insufficient corpus coverage for passage fill-in.
- SelfTrain's multi-phase flow is complex for the AN; needs more training time.

**Next session:** Continue incremental training. Consider running with leading WM for WikiComp/SelfTrain. Fresh MSI/CLS run. Investigate Sequence stagnation. Explore difficulty escalation for TokenMath/Equiv (now >45%).

---

## Session 56 — 2026-11-02 | LlamaConversation full pipeline, D2 design, training roadmap

**Tasks accomplished:**
- **Full-response TextGen flow**: Rewrote `_do_generate` — TextGen called with `"format a response from this context:" + context`, produces complete response string stored as selectable option. Multiple generates accumulate options. `optionState` selects one full response. `submit` sends to Llama.
- **Removed grading/prompting**: Llama replies naturally — no grade scoring, no system prompts. Transcript records raw conversation.
- **TextGen integration**: Loaded trained TextGen from `leading_model.pt`, extracted standalone to `checkpoints/textgen.pt`. Passed to LlamaConvo envs via `set_tools(wm, an=an, textgen=textgen)`.
- **Retrieve fallback for sparse WM**: Random WM node sampling when pivot candidates return nothing. Sorted by edge count ascending (outliers/less common nodes preferred).
- **Removed content fallback lists**: `_get_content_options` returns empty if no candidates — no hardcoded stopword fallbacks.
- **Integrated LlamaConvo as standard domain**: Added `LlamaConvo_lv1` (D1) and `LlamaConvo_lv2` (D2) to `train_incremental.py`. Same structure as all other domains — interleaved rotation, same controls, same PPO updates.
- **D1 reward**: `0.5 + 0.1 * min(len(output), 10)` content+length bonus + 0.3 different-content bonus.
- **D2 implemented**: WM growth reward (`0.3 base + 0.1 * new_nodes + 0.01 * new_edges`). AN controls absorb (no auto-absorb). 5 exchanges per episode. `_wm_snapshot` tracks pre-exchange WM size.
- **"hello" seed**: Both model-first and llama-first episodes seed with `["hello"]`.
- **Generate + retrieve enabled on ALL domains**: `ENABLED_CONTROLS` includes both for every environment.
- **Created `docs/TRAINING_ROADMAP.md`**: Difficulty progression plan for LlamaConversation (D1-D5) and all 9 standard domains (D1-D3), with escalation rules and training config.
- **Created `scripts/train_llama_conversation.py`**: Standalone conversation training script (superseded by incremental integration but retained).

**Key bugs fixed:**
- AN forward returns `(logits, value)` tuple, not dict — fixed unpacking in conversation training
- Dual-mode output_buffer/working_buffer prevented submit — unified to always build output_buffer
- `_is_control_available` filtered generate when TextGen not passed to env
- Median edge-count filter in retrieve eliminated all candidates at small WM scale
- Scoring head trained on math domains scored all content words identically (-0.660) — mitigated by full-response selection

**Training Results — Incremental v17 (10 epochs, 3 domains/epoch):**

| Domain | Accuracy (when sampled) |
|--------|------------------------|
| FactsQA | 60% |
| Category | 40% |
| TokenMath | 20% |
| Equiv | 20% |
| Sequence | 20% |
| Kinship | 40% |
| GapDetect | 60% |
| Memory | 20% |
| SelfNoise | 60% |
| LlamaConvo | 0% (multi-exchange metric issue) |

**Control usage (typical epoch):**
| Control | Count/epoch |
|---------|------------|
| optionState | ~8 |
| submit | ~5 |
| generate | ~3 |
| retrieve | ~2 |
| review | ~2 |
| absorb | ~1 |

**Ideas & concepts tested:**
- Full-response generate flow works — TextGen produces complete sentences, AN selects from multiple options. Quality limited by TextGen corpus (science-heavy regardless of topic).
- Scoring head bias toward math tokens is structural — trained on math/category domains. Full-response selection mitigates by operating on multi-token options.
- LlamaConvo acc=0% is a metric artifact — `collect_episodes` tracks per-step accuracy, but conversation correctness is per-exchange. Need conversation-specific metrics.

**Next session:** Test D2 conversation training. Run incremental training with LlamaConvo_lv2 and observe WM growth. Update ROADMAP.md with current status.

---

## Session 55 — 2026-11-01 | AN/MLP merge test — parallel training + weight averaging

**Tasks accomplished:**
- **Designed and ran AN/MLP merge experiment**: Trained two specialized models on same enriched WM — Model A (TokenMath, Equiv, Sequence) for 20 epochs, Model B (FactsQA, Category, Kinship) for 20 epochs
- **Tested MLP merge via weight averaging**: Averaged scoring_head weights from A+B, then trained on standard incremental setup (3 shuffled domains/epoch, all 9 domains) for 10 epochs
- **Created merge checkpoint pipeline**: `checkpoints/absorb_test_A.pt`, `absorb_test_B.pt`, `incremental_merged.pt`

**Training Results — Specialized Models (20 epochs each):**

| Model | Domain | Final Epoch Acc |
|-------|--------|----------------|
| A (Math) | TokenMath | 36% |
| A (Math) | Equiv | 33% |
| A (Math) | Sequence | 23% |
| B (Lang) | FactsQA | 69% |
| B (Lang) | Category | 48% |
| B (Lang) | Kinship | 54% |

**MLP Merge Results — 10 epochs incremental training (avg across appearances):**

| Domain | Control (fresh) | MLP Merge | Delta |
|--------|----------------|-----------|-------|
| FactsQA | 39% | 44% | +5pp |
| Category | 26% | 43% | **+17pp** |
| Sequence | 16% | 29% | **+13pp** |
| TokenMath | 17% | 24% | +7pp |
| Equiv | 20% | 17% | -3pp |
| Kinship | 43% | 48% | +5pp |
| GapDetect | 71% | 67% | -4pp |
| Memory | 23% | 23% | 0pp |
| SelfNoise | 56% | 59% | +3pp |

**Ideas & concepts tested:**
- **MLP merge works**: Averaged scoring_head from two domain-specialized models gives a fresh transformer a significantly better starting point. Category +17pp, Sequence +13pp — the MLP learns WM signal patterns that generalize across domains
- **Partial condition 3 (MLP + transformer merge)** also looked promising (Category 40%, Kinship 57% in first 5 epochs) but had timing anomalies — needs further investigation
- **Key insight**: The scoring MLP is the most transferable component. It learns to read WM channels in a domain-general way. Merging two specialized MLPs creates a scorer that handles both math and language signal patterns

**Next session:** Review llama absorb environment status. Consider full merge test (conditions 3+4). Update roadmap.

---

## Session 54 — 2026-11-01 | TokenMath regression fix, split sliding window, sleepstate analysis

**Tasks accomplished:**
- **Diagnosed TokenMath regression root cause**: Sliding window backward extensions overwrote forward scores (`-2 < +5` is true, so backward replaced forward). All options scored -1.0 after normalization — zero discrimination. Confirmed with chain trace: correct answer had valid forward match but got destroyed by backward match from other sequences.
- **Fixed sliding window forward/backward overwrite**: Split into separate `fwd_scores` and `bwd_scores` arrays. Forward wins when present, backward fills gaps. TokenMath recovered 15.7% → 42.1% over 20 epochs.
- **Split slide_win into two channels (v16)**: Channel 13 = `seq_forward` (positive, forward chain extension), channel 14 = `seq_backward` (positive, backward chain extension). Both normalized 0-1 independently. MLP learns when each matters. Scoring MLP input 14→15 channels, option tensor 15→16 wide.
- **v16 migration**: AN policy weights carried from v15, scoring_head + option_proj reset for new dimensions. Recovery to v15 levels in ~20 epochs.
- **Created docs/WM_SIGNALS.md**: Living document tracking all 15 WM channels, limitations, proposed additions (edge_distance, transition_prob, relative_position), ablation plan, signal interaction hypotheses. Includes full WM data store inventory.
- **Sleepstate analysis**: Tested `sleepstate_consolidate` on enriched WM. Created 5,000 transitive edges (+80% edges, avg neighbors 15.8→39.4). Category +10pp, Equiv +5pp, TokenMath +5pp. But Sequence -3pp, Kinship -4pp. New edges are weak (avg 0.52 vs 11.49) and distant (avg 4.1 vs 2.3). 32% math↔math, 50% other↔other. Helps broad connectivity domains, hurts precise sequential domains.

**Ideas & concepts tested:**
- Forward/backward sliding window signals are complementary, not conflicting — splitting them lets the MLP learn each independently
- Memory D1 "before" queries need seq_backward; "after" queries need seq_forward. With split channels, absorb→submit gives 60% on Memory (10% without absorb)
- Sleepstate creates useful category associations (France↔Italy, Thailand↔Japan) but also noisy cross-domain links (7↔followed_by, second↔liter, 36↔26). Need targeted consolidation that avoids polluting sequential structure.

**Training / Testing / Benchmark Results:**

v16 training (split sliding window, migrated from v15 epoch 170):

| Domain | v16 ep 180 | v16 ep 190 | v16s ep 200 (sleepstate) |
|--------|-----------|-----------|--------------------------|
| FactsQA | 41.9% | 66.9% | 66.5% |
| Category | 40.0% | 56.3% | 66.2% |
| Sequence | 25.8% | 39.3% | 36.1% |
| TokenMath | 18.0% | 33.3% | 38.1% |
| Equiv | 19.5% | 41.1% | 45.6% |
| Kinship | 49.6% | 50.9% | 46.8% |
| GapDetect | 75.9% | 93.9% | 93.8% |
| Memory | 22.4% | 23.6% | 21.9% |
| SelfNoise | 51.3% | 43.5% | 41.7% |

Sleepstate WM impact:

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Edges | 6,228 | 11,228 | +80% |
| Avg weight/edge | 11.42 | 6.66 | -42% |
| Avg neighbors/node | 15.8 | 39.4 | +149% |
| New edge avg dist | — | 4.1 | (vs 2.3 original) |

**Control usage (v16s ep 191-200):**

| Control | Per epoch |
|---------|----------|
| optionState | 1735 |
| submit | 1288 |
| absorb | 820 |
| review | 825 |
| decompose | 700 |
| evaluate | 322 |

**Next session:**
- Implement targeted sleepstate that avoids creating sequential noise (filter by edge type or limit to high-confidence category associations)
- Continue v16 training to see full convergence with split channels
- Add edge_distance and transition_probability channels (highest priority from WM_SIGNALS.md)
- Investigate Memory domain workflow — AN needs absorb→optionState→submit pattern consistently

---

## Session 53 — 2026-11-01 | Absorb ungating, directional sliding window, NoiseExploration, model integration roadmap

**Tasks accomplished:**
- **Discovered absorb was gated OFF in all environments**: Every training env had `CTRL_ABSORB` in `_is_control_available` return False. This is why absorb was never selected across 90+ epochs. Removed gate from all 8 training envs.
- **Added absorb cost controls**: Consecutive absorb penalty (-0.5), per-episode escalating cost (-0.05 * call_number), hard cap at 6 per episode. Prevents absorb spam that caused 180s/epoch slowdown.
- **Directional sliding window fix**: Backward chain extensions in `compute_sliding_window_signal` now score negative instead of same as forward. Normalization uses max absolute value to preserve sign. Fixes Sequence domain where predecessor scored same as successor.
- **New NoiseExplorationEnv**: Pure AN decision-making without WM context. D1=any selection (100%), D2=different from last (~55%), D3=pick unused (~7% raw). Difficulty is cumulative mix (D3 = 33% each lv1/lv2/lv3). Tests baseline AN competency.
- **Model-to-model integration roadmap**: Added 5-layer plan to P7 — WM merge, MLP merge, head integration (undetermined, preserves model identity), conversational knowledge extraction, generalized AI interaction.
- **Cyclic knowledge representation bug identified**: WM teaching data for days/months creates uniform positional coverage (every token at every position). Sliding window can't discriminate because intersection always finds overlap. Interesting architectural finding — logged for future investigation.

**Ideas & concepts tested:**
- Absorb creates co-occurrence edges but not ordinal structure — Memory D1 (ordinal recall) doesn't benefit because random word sequences have no pre-existing WM relationships
- Directional sliding window helps Sequence (21%→26-29%) but not a full breakthrough — other channels (nb_overlap, edge_rec, etc.) saturated at 1.0 for all day/month options, drowning the signal
- SelfNoise D3 level-3 (pick unused) is essentially unsolvable without episodic memory — the AN has no mechanism to remember previous round selections
- Model identity preservation: head weights encode behavioral identity, merging may erase individuality. Left as undetermined research question.

**Training Results:**

v15 checkpoint progression (loaded from v13 epoch 90, absorb ungated):

| Domain | Ep 91-100 | Ep 101-110 | Ep 111-120 | Ep 131-140 | Ep 141-150 |
|--------|-----------|------------|------------|------------|------------|
| GapDetect | 83.1% | 90.8% | 94.5% | 86.4% | 93.7% |
| FactsQA | 44.5% | 68.2% | 68.2% | 62.5% | 56.2% |
| Category | 44.6% | 53.2% | 61.3% | 52.4% | 51.4% |
| Kinship | 38.7% | 38.6% | 45.5% | 43.7% | 42.5% |
| Sequence | 20.7% | 22.6% | 21.8% | 29.0% | 24.9% |
| Memory | 20.7% | 24.3% | 21.6% | 23.0% | 22.1% |
| Equiv | 39.4% | 40.7% | 46.6% | 20.6% | 21.2% |
| TokenMath | 34.6% | 31.7% | 43.0% | 20.1% | 15.7% |
| SelfNoise | — | — | — | 40.5% | 38.5% |

Note: Ep 121-130+ added SelfNoise and switched to 3 random domains/epoch (no fixed). Equiv and TokenMath dropped after reduced training frequency.

**Control usage (ep 141-150 avg):**

| Control | Uses/ep |
|---------|---------|
| optionState | 1,687 |
| submit | 1,227 |
| decompose | 756 |
| review | 666 |
| absorb | 637 |
| evaluate | 589 |

**Key combos:** optionState→submit (dominant), absorb→optionState→submit (stable pattern), decompose→optionState→submit.

**Absorb trajectory:** 0 (gated) → 1,500/ep (ungated, no constraints) → 1,086/ep (with constraints) → 637/ep (stabilized). Healthy integration into workflow.

**Focused SelfNoise D3 test (v15, 10 epochs):** D1=100%, D2=40.1% (18%→55% climbing), D3=6.8% (stuck, needs episodic memory).

**Files changed:**
- `src/environments/control_env.py` — absorb consecutive penalty, escalating cost, episode cap
- `src/environments/*.py` (8 envs) — removed CTRL_ABSORB from gating
- `src/environments/noise_exploration.py` — new env
- `src/world_model/token_graph_world_model.py` — directional sliding window
- `scripts/train_incremental.py` — v15/v16 configs, NoiseExploration import, domain groups
- `ROADMAP.md` — model-to-model integration (P7)

**Next session:**
- Investigate TokenMath regression (15.7%, below random)
- Consider restoring fixed domain inclusion or increasing DOMAINS_PER_EPOCH to ensure coverage
- Continue v15 training or start v17 with adjusted config
- Logic puzzles domain (roadmap item)
- Model-to-model integration Layer 1 (WM merge) test when ready

---

## Session 52 (part 2) — 2026-10-31 | Live WM observation + performance diagnosis + architectural solutions

**Tasks accomplished:**
- Diagnosed Memory D1 stuck at random: WM has zero signal for episode-internal sequences (word pool tokens never observed together). All channels return 0.0 or noise.
- Implemented live WM observation: `observe_sequence(context_tokens)` at each step in ControlEnv. Base weight 0.1, boosted by AN confidence. Gives the WM live edges from the episode's token stream.
- Verified Memory D1 signal: sliding window correctly ranks answers 1st in 5/5 test trials (was 0.0 before).
- Discovered severe performance regression: one epoch went from ~80s to ~506s (6.3x slower) due to WM edge growth during training.
- Profiled leading WM (45K nodes, 2.8M edges) to isolate bottleneck sources.
- Tested 3 optimization approaches (cache, thinning, sampling) — none sufficient.
- Designed 2 long-term architectural solutions: parallel array edge storage + incremental embedding sums.
- Designed sleepstate concept: transitive edge creation pass (A-B + B-C → weak A-C).

**Performance diagnosis:**

| Metric | Before live obs | After live obs |
|--------|----------------|----------------|
| Epoch time (8 domains) | ~80s | ~506s |
| WM edges (start→end of epoch) | 6.7K→6.7K | 6.7K→23.6K |
| get_compact_state_structured avg | ~5ms | 15.8ms |
| observe_sequence avg | 0ms | 2.7ms |

**Bottleneck breakdown (TokenMath, 5 episodes):**

| Component | Time | % | Calls |
|-----------|------|---|-------|
| get_compact_state_structured | 37.5s | 70% | 2380 (15.8ms avg) |
| observe_sequence | 5.5s | 10% | 2000 (2.7ms avg) |
| Other (AN forward, PPO) | 10.2s | 20% | — |

**Per-channel costs inside get_compact_state_structured (at ~6.6K edges):**

| Channel | Time (5 opts) | % of total |
|---------|--------------|------------|
| multihop_recency | 1.41ms | 27% |
| pivot_affinity | 1.34ms | 26% |
| seq_cooccurrence | 0.89ms | 17% |
| rich (positional) | 0.35ms | 7% |
| unpositioned | 0.34ms | 7% |
| All others | 0.11ms | 2% |
| **TOTAL** | **5.22ms** | |

Top 3 channels (multihop, pivot, seq_cooc) account for 70% of query time. All involve neighbor traversal that scales with edge density. As WM grows from 6K to 20K+ edges, these become 3-4x slower.

**Deep profiling — leading WM (45K nodes, 2.8M edges):**

| Operation | Time | Details |
|-----------|------|---------|
| observe_sequence (bulk=True, edge creation only) | 0.0ms | Dict updates are O(1) per edge |
| observe_sequence (full, with embeddings) | 56.5ms | 56.4ms is `_update_embeddings` |
| _update_embeddings per call | 56ms | Iterates ALL neighbors of each observed token |

**Hub token neighbor counts (leading WM):**

| Token | Neighbors |
|-------|-----------|
| "the" | 30,846 |
| "is" | 8,729 |
| "what" | 4,740 |
| "of" | ~20K+ |

Root cause: `_update_embeddings` does `for nb_id in neighbors:` for each observed token. Hub tokens with 30K+ neighbors → 30K+ dict lookups × 2 (bidirectional edges) per call. Edge creation itself is O(context_window²) per observation and takes ~0ms.

**Edge growth from 40 observations at leading WM:** Only ~90 new edges created (existing edges just strengthened). The cost is NOT new edge creation — it's iterating existing neighbors for embedding convergence.

**Two time drains identified:**
1. `get_compact_state_structured`: 70% of epoch time. Neighbor traversal in multihop/pivot/seq_cooc channels. Scales with edge density per token.
2. `_update_embeddings` in `observe_sequence`: 56ms per call at leading WM. Iterates ALL neighbors of observed tokens for embedding convergence step.

**Sliding window uses positional sequence index, NOT edges:** `_token_pos_sequences` is a parallel data structure mapping `(token_id, position) → set[sequence_ids]`. This was flagged — all signal channels should eventually use WM edge data exclusively. The positional index is a shortcut that doesn't scale with the rest of the graph.

**Optimization approach comparison (v13 checkpoint, 3 domains × 5 eps each):**

| Approach | TokenMath | Memory | FactsQA | Total Time | Speedup |
|----------|-----------|--------|---------|------------|---------|
| Baseline | 33% | 30% | 36% | 123.4s | — |
| Cache (skip if ctx unchanged) | 36% | 35% | 34% | 122.1s | 1% |
| Thin20 (threshold 50→20) | 32% | 29% | 28% | 117.8s | 5% |
| Sample30 (cap 30 nb/token) | 33% | 38% | 28% | 106.9s | 13% |

- Cache: 9.9% hit rate — context changes almost every call, cache rarely fires
- Thin20: Modest speedup but accuracy hurt across all domains
- Sample30: Best speedup, best Memory, but FactsQA dropped 8pp from lost edge info
- None are dramatic wins — the fundamental issue is neighbor iteration scaling

**Architectural solutions designed (implementing next):**

1. **Incremental embedding sums**: Maintain running `_nb_embedding_sum[node_id]` and `_nb_total_weight[node_id]` per node. When a new edge is created or weight updated, adjust the running sum incrementally. `_update_embeddings` becomes O(sequence_length) instead of O(total_neighbors). Eliminates the 56ms bottleneck at leading WM scale.

2. **Sleepstate — transitive edge creation**: A WM update pass that creates edges from sequence-mediated paths. If A-B and B-C have edges, create weak A-C edge with discounted properties (weight = min(A-B, B-C) × discount, avg_distance = sum of component distances). Consolidates multi-hop relationships into direct edges, potentially replacing expensive multihop/pivot computation at query time. Could be implemented as a control token (AN decides when to "consolidate").

**Next:** Implement incremental embedding sums, create moderate WM for testing, implement sleepstate.

---

## Session 52 — 2026-10-31 | Sliding window channel + MemoryTestEnv + v13 training

**Tasks accomplished:**
- Built `compute_sliding_window_signal` — position-aware sequential matching in WM. Each option scored by chain depth up to its position (not full chain length). For chain `[1,+,8,=,9]`: option `8` scores 3, option `9` scores 5.
- Integrated as WM channel 13 (sliding_window). Option tensor now (N, 15): 14 WM channels + 1 control token ID.
- Updated scoring MLP input: 13 → 14 channels (481 params). Updated all channel slices in control_env.py and train_focused.py.
- Built `MemoryTestEnv` (src/environments/memory_test.py) — working memory and temporal reasoning:
  - D1: Random word sequence + ordinal/temporal recall (first, second, last, before, after)
  - D2: General knowledge ordering (days, months, seasons, numbers, alphabet) — no priming
  - D3: Historical temporal ordering (STUB, falls back to D2)
- Added answers_ready flag (env_flag in context tensor, dim 70) so AN detects when optionState has loaded answers
- Ran 40 epochs of v13 incremental training (8 domains, fresh checkpoint due to dimension change)

**Training Results (v13, 8 domains, epochs 1-40):**

| Domain | Ep 1 | Ep 10 | Ep 20 | Ep 30 | Ep 40 | Avg (31-40) |
|--------|------|-------|-------|-------|-------|-------------|
| FactsQA | 13% | 60% | 82% | 64% | 82% | 72.2% |
| Category | 29% | 42% | 58% | 44% | 55% | 52.1% |
| Sequence | 24% | 26% | 27% | 24% | 20% | 22.7% |
| TokenMath | 24% | 29% | 42% | 37% | 37% | 38.1% |
| Equiv | 19% | 34% | 46% | 39% | 33% | 40.5% |
| Kinship | 40% | 48% | 51% | 56% | 51% | 49.6% |
| GapDetect | 11% | 82% | 94% | 89% | 89% | 91.2% |
| Memory | 22% | 20% | 19% | 24% | 19% | 20.1% |

**Key findings:**
- Sliding window channel broke TokenMath out of random: was stuck at ~20% for 50 epochs in v12, now 38-44% in v13
- Equiv similarly improved: 20% → 40-48%
- Memory stuck at random (20%) through 40 epochs — needs investigation
- GapDetect near ceiling (91%+), FactsQA strong (72%+), Kinship stable (50%+)
- Sequence still at random — may need different WM signal approach

**Control usage (ep 31-40):**

| Combo | Count |
|-------|-------|
| optionState→submit | 5724 |
| submit (bare) | 3647 |
| optionState→optionState→submit | 1491 |
| decompose→optionState→submit | 1095 |
| evaluate→optionState→submit | 1044 |
| optionState→review→submit | 1034 |

**Architecture changes:**
- Channel layout: 0-12 unchanged, 13: sliding_window, 14: control_token_id
- compact_num_signals: 14 → 15
- Scoring MLP: Linear(14,32)→ReLU→Linear(32,1), 481 params
- Context tensor: 70d (69 + env_flag)
- New checkpoint: incremental_v13.pt (incompatible with v12)

**Next session:** Diagnose Memory domain — why stuck at random. Then continue training.

---

## Session 51 (part 5) — 2026-10-30 | Scoring MLP — parallel A/B/C/D test of 4 channel weighting approaches

**Tasks accomplished:**
- Designed and implemented 4 approaches to learned WM channel weighting, all in one test script (`scripts/test_channel_approaches.py`)
- Added `_submit_scorer` pluggable callback to `ControlEnv._do_submit` for testing alternative scoring functions
- Ran all 4 approaches in parallel on TokenMath D1 (20 epochs each, fresh AN, enriched WM)
- Identified Approach 2 (scoring MLP) as winner; Approach 4 (two-pass blend) as future enhancement
- Updated roadmap with validated scoring MLP, known gaps for context-independence, and Approach 4 as deferred item
- Updated README with scoring MLP in architecture diagram and submit spec

**4 approaches tested:**

| # | Approach | Architecture | Input |
|---|----------|-------------|-------|
| 1 | Feature weights | Linear(39,64)→ReLU→Linear(64,13)→Sigmoid | Per-channel range, entropy, max-vs-mean gap |
| 2 | Scoring MLP | Linear(13,32)→ReLU→Linear(32,1) per option | 13 normalized WM channels |
| 3 | Rank elimination | Same MLP but used in evaluate to eliminate worst option | 13 normalized WM channels |
| 4 | Two-pass blend | MLP + AN logits × learned alpha | WM channels + AN policy logits |

**Results (TokenMath D1, 20 epochs, random baseline = 20%):**

| Approach | Best Epoch | Avg (last 5) | Trend (1st→2nd half) | Verdict |
|----------|-----------|-------------|---------------------|---------|
| 1. Feature weights | 30% (ep 5) | 24.4% | -1.1% (declining) | Peaked early, regressed |
| **2. Scoring MLP** | **35% (ep 14)** | **25.5%** | **+3.2% (climbing)** | **Winner — best peak, positive trend** |
| 3. Rank elimination | 23% (ep 16) | 20.2% | +0.6% (flat) | Failed — stuck at random |
| **4. Two-pass blend** | **32% (ep 13)** | **25.8%** | **+6.7% (strongest climb)** | Future enhancement — alpha stuck at 0.5 |

**Key findings:**
- Nonlinear per-option scoring (Approach 2) outperforms all linear weight approaches (v3-v9 from part 4)
- The scoring MLP learns channel interactions that linear weights cannot express
- Approach 4's blend showed strongest trend but alpha didn't learn — the internal MLP did the work, AN logits were still random
- Approach 3 (adding evaluate complexity) hurt rather than helped — simpler is better
- Both winners use the same core: `Linear(13,32)→ReLU→Linear(32,1)` per option with shared weights

**Architecture decision:**
- Scoring MLP (Approach 2) adopted as the submit scoring mechanism
- 449 parameters, separate optimizer at lr=0.01, CE loss decoupled from PPO
- Pluggable via `_submit_scorer` callback for future experimentation
- Approach 4 deferred — revisit when AN policy matures and logits carry meaningful signal

**Next session:** Consolidate scoring MLP into core architecture. Fresh checkpoint with full 7 domains + full controls. Resume 10-epoch incremental training.

---

## Session 51 (part 4) — 2026-10-30 | Per-option exclusion fix, positional channel fix, channel weight head experiments

**Tasks accomplished:**
- Verified per-option self-exclusion implementation in WM `get_compact_state_structured`
- Discovered per-option exclusion breaks positional matching for Sequence domain — excluding a context token shortens the positional match, inflating "outside" scores for context tokens appearing as options
- **Fixed: split positional vs graph channels** — positional channels (blended, outside, match_count) use full unfiltered context; graph channels (affinity, overlap, etc.) use filtered context with per-option exclusion. Preserves positional accuracy while preventing graph self-boosting.
- Added roadmap item for longer-term positional match quality improvements
- Ran 6-domain training (v2 checkpoint, ep 1-20): FactsQA 86%, Category 84%, Kinship 79% learning well; TokenMath 22%, Equiv 21%, Sequence 14% stuck at random
- Focused training on 3 stuck domains (ep 21-30): all flat at random despite high WM ceilings (TokenMath 96%, Equiv 98%, Sequence 56%)
- **Per-channel diagnostic**: identified that channels 0,1 (blended/outside) pick correct answer 96-100% alone, but naive 13-channel sum drowns discrimination in 8-10 noise channels
- **Channel weight head experiments** (v3-v9):
  - v3: MLP head on transformer context, shared optimizer — no movement (weights stay ~0.5)
  - v4: Dedicated AN forward pass on answer options in submit — same issue, gradient too indirect
  - v5: Per-channel min-max normalization before weighting — better score separation but still flat
  - v6: Context-dependent MLP head (original design restored) — same as v3
  - v7: Detached context to decouple from PPO — still flat, gradients flow but too slow at lr=5e-4
  - v8: Separate optimizer at lr=0.01 for head — weights move but learn WRONG channels (zeroed blended, kept noise)
  - v9: Variance-based input (per-channel variance across options) — flat, variance patterns don't distinguish good channels

**Ideas & concepts tested:**
- Shared optimizer at PPO lr (5e-4) is too slow for channel weight convergence — needs ~20x higher lr
- But higher lr with transformer context representation learns wrong channels — PPO shapes the context for control selection, not answer discrimination
- Detaching context output prevents backprop interference but still feeds PPO-shaped features
- Channel variance across options is not a sufficient signal — same channels have similar variance whether they discriminate or not
- The fundamental challenge: gradient signal for "which channels discriminate" is indirect and context-dependent. Simple heads learn correlations that don't generalize.

**Training / Testing / Benchmark Results:**

WM ceilings (per-option exclusion with positional fix):

| Domain | WM Ceiling | Random |
|--------|-----------|--------|
| TokenMath D1 | 96% | 20% |
| Equiv D1 | 98% | 20% |
| Sequence D1 | 56% | 20% |
| FactsQA D1 | 100% | 20% |

Per-channel diagnostic (TokenMath/Equiv):

| Channel | TM picks correct | Equiv picks correct | Helps? |
|---------|-----------------|-------------------|--------|
| blended | 96% | 100% | HELPS |
| outside | 98% | 100% | HELPS |
| seq_cooc | 70% | 75% | HELPS |
| match_ct | 7% | 19% | HURTS |
| affinity | 2% | 9% | HURTS |
| nb_overlap | 2% | 9% | HURTS |
| edge_rec | 2% | 9% | HURTS |
| multihop_rec | 2% | 9% | HURTS |
| familiarity | 2% | 9% | HURTS |

6-domain training (incremental_v2, ep 1-20):

| Domain | Ep 1-10 Avg | Ep 11-20 Avg | Last Ep |
|--------|-------------|-------------|---------|
| FactsQA | 68.9% | 85.8% | 91% |
| Category | 56.2% | 84.4% | 88% |
| Kinship | 47.8% | 78.8% | 77% |
| TokenMath | 18.8% | 21.7% | 24% |
| Equiv | 19.5% | 20.9% | 23% |
| Sequence | 27.8% | 13.6% | 15% |

**Control usage:**
- optionState→submit dominant combo by ep 20 (4297 occurrences)
- Bare submits dropped from 4569 (ep 1-10) to 1724 (ep 11-20)
- AN learns workflow but not answer discrimination

**Next session:** Resolve learned channel weighting — core architecture feature needed for continual learning. See detailed plan below.

---

## Session 51 (part 3) — 2026-10-30 | Unified context architecture + evaluate control token

**Tasks accomplished:**
- Redesigned optionState/submit architecture: answer options injected directly into context as raw tokens, no separate AN forward pass for content selection
- Submit now reads highest-activated answer token via WM signal (sum of 13 channels)
- Removed content selection training step from `collect_episodes` — AN is purely a workflow controller
- Implemented `evaluate` control token: runs AN forward pass on answer tokens, removes lowest-scored (one per call). Inverse of review.
- Added control combo tracking to `collect_episodes` — tracks full control sequences per submit cycle
- Fresh checkpoint (`incremental_unified.pt`) trained from scratch with new architecture

**Architecture change — unified context:**
- **Before:** optionState ran a separate AN forward pass on content options. Two-pass architecture (AN for workflow + AN for content).
- **After:** optionState injects raw answer tokens into context. Submit reads WM activation to pick the answer. Single-pass — AN controls workflow only, WM does content reasoning.
- **evaluate:** AN forward pass available as optional control token. Removes weakest answer token from context (one per call). AN learns WHEN its evaluation is worth the step cost.

**Training results — Unified context, 7 domains D1 (epochs 1-40):**

| Block | TokenMath | FactsQA | Category | Sequence | GapDetect | Kinship | Equiv |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1-10 | 18.9% | 40.9% | 44.1% | 22.7% | 20.4% | 21.7% | 30.2% |
| 11-20 | 19.7% | 42.4% | 43.2% | 23.4% | 21.2% | 19.3% | 29.6% |
| 21-30 | 19.9% | 45.5% | 43.9% | 23.3% | 19.2% | 19.4% | 29.3% |
| 31-40 (+evaluate) | 21.5% | **57.6%** | **64.1%** | 20.0% | 20.5% | 20.7% | 29.7% |

**Control usage (ep 31-40 avg/ep):**

| Control | Count/ep |
|---------|----------|
| optionState | 4891 |
| submit | 3478 |
| decompose | 1841 |
| review | 1740 |
| evaluate | 542 |

**Key findings:**
- WM signal alone gives FactsQA 41% and Category 44% from epoch 1 (double random) — no AN content training needed
- evaluate token caused major accuracy jump: FactsQA 45.5%→57.6%, Category 43.9%→64.1%
- Evaluate being used ~542/ep — AN is learning when it's valuable
- GapDetect, Kinship, Sequence, TokenMath still near random — may need WM enrichment or more epochs
- Equiv stable at ~30% (above random) across all blocks

**Next steps:**
- Run 20 more epochs to check if stuck domains improve
- Track control combo sequences to understand workflow patterns
- If no improvement on stuck domains, investigate WM data coverage

---

## Session 51 (continued) — 2026-10-29 | Review unblock, 7-domain mixed training, transfer test

**Tasks accomplished:**
- Discovered review was blocked by `_is_control_available` in ALL 22+ environments — it could never be selected
- Removed CTRL_REVIEW from block lists across all environments (kept in envs that use it for special logic: text_fidelity, text_review, text_production, llama_interaction, source_evaluation, facts_gen)
- Added full code review as high-priority roadmap item
- Trained epochs 211-260 with review unblocked
- Transfer test: ran GapDetect, Kinship, Equiv at D1 with existing checkpoint
- Mixed all 7 domains (4 at D2 + 3 at D1) for combined training
- Added CLAUDE.md rule: new domains start at D1
- Documented per-epoch training process

**Training process breakdown (per epoch, per domain):**
1. **Collect 5 episodes** — each episode runs environment to completion with stochastic policy (sampled actions). WM observes problem tokens read-only. AN sees 14-channel compact state for context + control token options.
2. **Control selection** — AN outputs logits over control tokens, samples one. Environment executes it (decompose adds tokens, review removes lowest-scoring, optionState triggers content selection, submit delivers answer).
3. **Content selection** — when optionState fires, a second AN forward pass ranks the 5 answer options. Selection stored for submit. This generates an extra training step injected into the trajectory.
4. **GAE advantage computation** — rewards processed backward (discount=0.99, lambda=0.95) to compute per-step advantages.
5. **PPO update (4 passes)** — policy loss (clipped PPO), value loss (smooth L1), entropy bonus, confidence loss (BCE on correctness), novelty loss (MSE on WM familiarity). Gradients clipped at 0.5, Adam optimizer.
6. **Reported accuracy** = stochastic training accuracy on content selections across 5 episodes.

**Training results — Review unblock + mixed training (epochs 211-260):**

| Block | TokenMath D2 | FactsQA D2 | Category D2 | Sequence D2 | GapDetect D1 | Kinship D1 | Equiv D1 | review/ep |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 201-210 (pre-unblock) | 24.7% | 93.5% | 91.9% | 10.5% | — | — | — | 0 |
| 211-220 (review unblocked) | 22.9% | 80.7% | 70.7% | 17.1% | — | — | — | 2967 |
| 221-230 | 22.3% | 82.0% | 71.3% | 13.9% | — | — | — | 2899 |
| 231-240 (transfer test) | — | — | — | — | 20.0% | 21.3% | 31.1% | 950 |
| 241-250 | — | — | — | — | 20.8% | 20.5% | 28.4% | 944 |
| 251-260 (all mixed) | 21.5% | 78.9% | 71.7% | 17.4% | 20.2% | 20.4% | 30.7% | 3634 |

**Key findings:**
- Review was impossible to select for 90 epochs due to env-level blocking — not an exploration problem
- Once unblocked, review immediately adopted (~3000-4000/ep) and self-regulated via escalating cost
- Initial accuracy regression from review introduction, followed by recovery
- Transfer test: Equiv at 31% (above random) with stable control usage — previous review-looping trap is gone
- GapDetect/Kinship at random baseline (~20%) — need more training or stronger WM signals
- 7-domain mixed training shows no catastrophic forgetting

**Next steps:**
- Full code review (high priority) to catch similar hidden issues
- Continue mixed 7-domain training
- Discuss optionState redesign: unified context (no content/context separation), inject answer options into context tokens

---

## Session 51 — 2026-10-29 | Incremental training: progressive domain/control introduction

**Tasks accomplished:**
- Continued incremental training from epoch 110 to 210 (10 blocks of 10 epochs)
- Added domains progressively: TokenMath D2 + FactsQA D2 (ep 110) → +Category D2 (ep 141) → +Sequence D2 (ep 161)
- Added review control token at epoch 121 (alongside decompose, optionState, submit)
- Attempted entropy bump (0.15 → 0.25) at ep 201 to encourage review exploration
- Updated `train_incremental.py` with D2 combined reporting and session averages
- Added CLAUDE.md rules: single-domain iteration, domain difficulty ranking, difficulty mix definitions, new-domains-start-at-D1, always confirm before running, always save checkpoints, incremental training workflow
- Identified best environments for review training: Equiv > KinshipReasoning > GapDetection

**Ideas & concepts tested:**
- Progressive domain addition: add one domain at a time, observe transfer and regression
- Transfer learning confirmed: Category hit 63% on first epoch (workflow transfer from FactsQA/TokenMath training)
- FactsQA near ceiling despite domain additions — no catastrophic forgetting
- Review token never selected (0 usage across 90 epochs) — trained controls dominate logits, even 0.25 entropy insufficient
- Entropy alone cannot force exploration of a control with vanishingly small initial logit probability
- New domains should start at D1 (Sequence was introduced at D2, showed poor results ~8%)

**Training results — Incremental training (epochs 111-210):**

| Block | TokenMath D2 | FactsQA D2 | Category D2 | Sequence D2 | Controls |
|-------|:---:|:---:|:---:|:---:|----------|
| 111-120 (os+sub+dec) | 22.8% | 79.8% | — | — | dec=1614 os=3751 sub=2482 |
| 121-130 (+review) | 22.8% | 65.3% | — | — | dec=1614 os=3751 sub=2482 rev=0 |
| 131-140 | 23.7% | 79.8% | — | — | dec=1261 os=3585 sub=2927 rev=0 |
| 141-150 (+Category) | 22.8% | 84.1% | 79.1% | — | dec=2673 os=4749 sub=4487 rev=0 |
| 151-160 | 24.6% | 95.6% | 85.0% | — | dec=2197 os=4784 sub=4820 rev=0 |
| 161-170 (+Sequence) | 23.4% | 88.1% | 84.8% | 8.6% | dec=4691 os=5786 sub=5521 rev=0 |
| 171-180 | 24.0% | 89.0% | 82.1% | 6.8% | dec=4369 os=6340 sub=5290 rev=0 |
| 181-190 | 23.7% | 93.0% | 82.7% | 8.1% | dec=2523 os=7671 sub=5762 rev=0 |
| 191-200 | 24.1% | 88.1% | 80.3% | 8.3% | dec=2840 os=7524 sub=5525 rev=0 |
| 201-210 (ent=0.25) | 24.7% | 93.5% | 91.9% | 10.5% | dec=3395 os=6827 sub=5508 rev=0 |

**Key observations:**
- FactsQA: stable 88-96%, near ceiling
- Category: strong transfer, peaked 91.9% at ep 201-210
- TokenMath: plateaued ~23-25%, needs different approach or more WM signal
- Sequence: stuck at 6-10%, introduced at D2 (should have been D1)
- Review: zero usage across all 90 epochs — requires scaffolding or forced exploration
- Decompose usage trending down, optionState trending up — AN learning more direct workflow

**Next steps:**
- Test GapDetection D1 with review to find environment where review provides clear value signal
- Consider scaffolding review (temporary forced exploration) or dropping decompose temporarily
- Sequence needs D1-only training to build base competency
- Investigate TokenMath plateau — may need WM enrichment or architectural change

---
