# Summertalk architecture specification

**Session 126 · 1 January 2027** · [Overview](../README.md) · [Graph design](GRAPH_DESIGN.md) · [Session log](../SESSION_LOG.md)

## Graph only

The graph stores experience and selects actions directly. The graph worker uses its own checkpoint under `checkpoints/graph_only/`. The encoded trainer described later has a separate checkpoint and learning process.

### From observation to action

The positive half-life worker receives one external byte at a time. Controls
pause incoming bytes. Each control updates the graph before the next decision.
Training and sandbox share [one winner rule](GRAPH_DESIGN.md#interrupting-external-input).
While bytes remain, the highest score across live content and eligible controls
decides whether to read or act. A content win reads the next real byte without
activating the prediction. Training reserves the last 37 of 64 controls for the end of input. Eight consecutive idle decisions there or exhausting the action budget without completing the task records a miss. Only Submit sends the buffer.

1. Each observed byte, emitted byte or executed control advances the clock. Emissions preserve order within a write and share ordinary graph nodes. Only external bytes count toward next-byte accuracy or supply discovery. A node fires at activation 1 and decays exponentially with the configured half-life. Only the graph and one byte output buffer provide working memory.
2. The reader recognizes literal sequences and associations between earlier sources and current endpoints. A match can complete a higher association on the same tick. The worker admits up to eight association matches per tick.
3. The [forward forecast](GRAPH_DESIGN.md#activation-potential-v2) weights edge precision by confidence and timing match with one zero vote. One implicit success initializes each edge at full precision. Confidence starts at 20% and rises as (trials + 1)/(trials + 5). Real predictions alone update measured counters. Trial uncertainty separately raises exploration and the dashboard reports predictive gain over baseline. The model compares each signal to its earlier mean before updating the mean. These estimates have not been calibrated as probabilities.
4. One exploration fraction mixes exploitation of the focused forecast scaled by utility and uncertainty with graph-supported novelty, surprise and relative use. The [scoring sliders](GRAPH_DESIGN.md#checkpoint-scoring-settings) adjust confirmed discovery use, pressure on alternative controls and downstream novelty. Current incoming votes provide 75–100% of utility before taking the square root. The default is 0.25. Recovery and inhibition gate the result. The same fraction scales policy noise. Each control tracks its prior mean plus three sample standard deviations for diagnostics and jitter scaling. This threshold cannot veto the winner. Switching score scales resets incompatible support and threshold histories.
5. Only eligible members of the [39 controls](GRAPH_DESIGN.md#control-execution-and-timing) can execute. Forward support gates ordinary jitter. Sparse spikes can reach any unblocked control and grow as the forward prediction margin narrows. On an external byte, [backward use](GRAPH_DESIGN.md#backward-use) shares a single impulse across confirmed forecasts and fresh adjacent routes for up to 16 hops. It influences exploitation, exploration, retention and formation. The optional [shared MLP](GRAPH_DESIGN.md#experimental-mlp) uses the fixed blend as one of 36 inputs per candidate. It gives all unblocked controls a bid even with no incoming forecast.
6. A valid response can complete training on any observed prefix. Initial control tiers use short context followed by instructions. Misses repeat the challenge. Every fifth consecutive failure can trigger a passed example from a completed control tier. A review pass restores the challenge. Ten frontier wins advance the tier. Sandbox navigation requires an exact offered command. Predicted bytes cannot interrupt reading or end a draft.

### Formation and retention

Bytes and controls are permanent. All links compete for capacity, even between permanent nodes. Incoming limits apply during observation. Sleep ranks outgoing links per source and learned nodes across the graph.

Repeated observations build directed links. Lag one stays exact for adjacent composition. Each longer edge learns its mean delay and standard deviation from observations. Predictions match within half a tick plus two standard deviations of the mean, bounded to six ticks either side of the original lag. Distinct delays can form separate edges. Adjacent literals can form longer chunks. Other pairs can form timed associations, including associations of associations. The configured repetition threshold, promotion rules and available space constrain growth. Sleep can promote up to 100 candidates per cycle.

A confirmed forecast adds connection strength. The graph averages strict prediction surprise, inverse known literal length and lag-one connection rarity. Internal transitions receive the mean of the first contiguous observations within 16 ticks, discounted by time to the first byte. This discovery value feeds realized novelty in selection and scales confirmed backward credit from 5% to 100% using squared discovery before hop discounting. Fresh-only routes use squared discovery with no floor. Forecast hits remain unweighted. Measured hits and trials estimate predictive reliability. For example, 10 hits in 10 trials and 10 hits in 100 trials add the same strength but receive different reliability weights. Literal forecasts wait for the complete suffix. Historical strength is retained separately where misses were never recorded.

Sleep ranks learned nodes by backward use relative to observations, predictive reliability and activity. Edge ranking also favors shorter lags. Confirmed event credit propagates to learned constituents at half strength per level, split across operands. Sleep removes dependent associations in the same cycle and charges them to the trimming quota. See [retention formulas](GRAPH_DESIGN.md#retention-by-activity-over-the-lifetime-of-a-node-or-edge).

By default sleep runs every 200 actions. Learned-node trimming defaults to 10%. Repeated above-chance forecasts earn a bounded retention bonus. Mature disconnected nodes without activity, recall, credit or dependents are considered first. Sleep first removes unsupported single-occurrence edges older than or equal to 32 ticks at lags above three. Per-source trimming then defaults to 20% of remaining edges, rounded to whole links. New distant compound links are sampled by activation. See [compression and retention](GRAPH_DESIGN.md#formation-and-compression-review). For each source sleep removes the larger of the percentage quota and the number above capacity. Sleep applies 500 ticks of edge activation decay and [age-dependent retention credit](GRAPH_DESIGN.md#development-during-sleep). Incoming replacement during reading uses the original edge score. When active sources outnumber available slots, the graph reinforces existing matches first. New candidates have identical initial evidence, so it considers them by shortest lag then lowest source ID. It skips allocation once the strongest remaining candidate cannot survive. If trimming encounters a stale incoming entry, the worker rebuilds that destination’s reverse index from forward rows and retries once.

### Current representation and research boundary

A timed compound can connect two recurring events, including events involving controls. Its activation can support later predictions. A compound neither executes a stored program nor guarantees a concept shared across byte identities. The [first transfer comparison](../ROADMAP.md) asks whether equivalent relationships recruit shared graph structure across changed inputs. Region-specific scoring remains an experiment proposal. The fixed scorer uses a global exploration fraction.

### Evaluation boundary

A predicted activation can be a failed submit or a repeated page. Track task success and exploration separately from link accuracy. Compare the same tiers or pages across equivalent action budgets. Graph only uses no separate reward head or policy network.

## Encoded desktop trainer

The remaining sections describe the Session 115 neural architecture and its experimental byte-enabled checkpoint.

## Fresh encoded checkpoints

**New Encoded Checkpoint** and the Library pretraining button create `encoded_v1` with the saved corpus feed. The dashboard retains the direct checkpoint request name for compatibility. Existing checkpoints restore their saved reader.

Each decision reads the active nodes and every directed link between them, including splits. Each source aggregates learned 32-channel messages from its outgoing links. A shared projection connects each active node to 2,048 units. The pooled state passes through 512 units to 128 learned values. Policy, confidence, novelty, reward and value share this encoding and can train it. The separate answer scorer has its own encoder. Candidate rows retain their 29-neighbor limit. Inactive graph regions are outside the shared snapshot. Packing coverage measures records entering the network, not information preserved through compression.

Pretraining prefers encoded examples. For older direct examples it recovers only the stored nodes and links, leaving unavailable features zero. No historical graph or training counters are restored.

## Self-tests on new encoded runs

The `textprod_sparse_v1` reader samples an eligible byte on average once per 8,192 positions. During training, corpus feeds and automatic sandbox sessions it runs one isolated TextProd round using only the revealed prefix. Both question and self-test prompts activate the raw bytes alongside lexical context. A literal space is a protected byte node, and the space control can start an empty draft. A sampled target is a single byte in shutter notation. Case and whitespace matter. The regular question benchmark still scores whole answers, so the two accuracy rates can differ.

Self-tests use the same control policy, answer scorer and submission loop. A miss earns zero. An exact hit earns 3.5 points plus up to 1.75 points for unexpected success. Excess novelty is the positive difference between predicted novelty and the mean of preceding self-test novelty forecasts, divided by the remaining distance from that mean to 1. The initial mean is 0.5. The bonus is 1.75 times excess novelty times one minus predicted confidence. Confidence and novelty are measured at the opening decision. The reward head forecasts this payout independently from the confidence logit. Only confirmation earns points.

The value target `average_earned_reward_v1` estimates relative future value. Each subsequent self-test supplies a bootstrap for the prior round. Its target is the prior payout less the lifetime mean before that payout plus the next opening value. Detached pending features and running totals survive checkpoint reload. The last test always has one outstanding target.

For immediate policy credit, subtract the prior lifetime mean from earned reward and add the change from each action’s state value to the final decision's value. Preserve at least 1% of a hit when the average is unusually high. Cap the value adjustment at 25% of the smaller of the lifetime mean and absolute payout margin. Before the first hit, misses carry zero credit. Automatic sandbox actions use the confirmed margins arising during their observations and a similarly bounded successor-value adjustment. No sampled feedback means no sandbox policy update. A completed sandbox can still commit graph observations.

Self-test and sandbox credit use clipped SGD at 0.000025 without PPO advantage normalization, entropy bonuses or regular optimizer momentum. Private graph edits, DB attempts and library examples are discarded. Ordinary question training keeps its existing rewards. The preceding `textprod_round_v1` reader retains its forecast-minus-value policy rule and lifetime accuracy target.

## TextProd question rotation

The [Session 113 direct run](../SESSION_LOG.md) uses exact answers. Each draw samples uniformly with replacement from active, valid questions. Accuracy, attempts, source and tier do not change draw probability. The trainer records `question_sampling=uniform_active`. Difficulty tiers are for review only. Automatic and manual Sleepstate no longer replay the experience library. [Starting examples](experience-pretraining.md) initialize new checkpoints. The value head receives no bonus from pool metrics or time requests.

From Session 112, active questions are split across ten tiers as evenly as possible on load, maintenance and completed training epochs. Higher lifetime accuracy ranks easier, then fewer attempts, then stable ID. Fresh questions rank at zero accuracy and remain eligible for fresh sampling.

After each result, an active question with more than 90% lifetime accuracy and at least two attempts since entry or return gets an independent mastery draw. Its probability is one percentage point per lifetime attempt up to certainty at 100. Saves do not repeat the draw. Mastered counts only currently retired rows with that reason.

At a maintenance save after at least 1,600 additional attempts, the local database performs one rotation. It has a 10% chance to return one randomly chosen automatic retirement. Retries preserve lifetime counts and restart the minimum observation period. Curated retirements stay out.

- Sample up to five questions with no lifetime success and at least 30 attempts since entry or return.
- Keep questions with a success below the mastery threshold in circulation unless curated. Conflicting labels are retired during database maintenance. Other quality review is manual.
- At refresh, an existing pool admits up to 20 new items, sampling available sources at random. Initial population can fill available space. The 50,000-row ceiling includes retired items. At capacity, admission pauses and existing records remain intact. The scheduled GenTrain refresh requests up to ten passages when supply is healthy.

Each question retains up to 100 recent binary outcomes. Older aggregate counts remain intact. The dashboard compares up to ten recent attempts with lifetime accuracy on the same active questions and separately reports the share ever solved. The epoch log also compares 10 and 100 attempts with weights of two minus lifetime accuracy as a fraction. That diagnostic includes automatic retirements with history and excludes curated rows.

## Current initialization and input paths

The current benchmark uses `encoded_v1`, a 33,000-node ceiling and 1,200,000 directed links including splits. These are run settings. The action transformer has width 96, two layers and four attention heads. Each TextProd epoch collects eight episodes of twenty rounds. Automatic training typically runs ten epochs per process.

**Save Feed Config** persists the sources used for new checkpoints. The initial feed runs once before optional experience fitting. The current nine sources are math and facts starters, kinship, equivalence, word relations, causal and sequential patterns, taxonomy and up to 500 randomly sampled local corpus sequences. When enabled, webpage bytes go only to byte-enabled models. The web archive checkbox selects a collection. It is not itself an input source. Saving all sources off permits an empty graph.

**Feed World Model** explicitly adds another pass to a stopped checkpoint. The worker holds the trainer locks and writes the replacement atomically. It preserves the epoch, policy, scorer and optimizer state. It observes token sequences and, for shutter-enabled graphs, their bytes. Webpage inputs are raw bytes. Restoring a checkpoint does not reapply the saved sources. Optional corpus replenishment during training is a separate setting.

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

- Below a selected limit or with the ceiling off, sleepstate runs one inactivity sweep. Graph size and prediction accuracy do not affect eligibility. An edge must have weight, observation recency and activation below 0.08, with fewer than three observations and fewer than three coactivations. Any surviving parallel link protects its primary edge.
- Nodes must be disconnected after that sweep, outside current activation, observed fewer than three times and below 0.08 recency. Registration alone supplies no evidence of age. Control tokens and the byte alphabet are protected. The sweep reclaims previously empty slots without counting them as newly removed live nodes.
- At or above a selected limit, ranked pruning replaces the inactivity sweep for that pass. The target is 95% of the selected ceiling, subject to protected controls and byte symbols. The slider covers 1,000–500,000 nodes in steps of 1,000.
- Ranking uses frequency, recency, stability and strongest adjacent link support. Incident edges count toward removing at least 5% of directed links. Additional weak links are considered in opposite-direction pairs with their parallel edges.
- Compaction remaps live IDs, sequence postings and surviving links, clears transient state and rebuilds neighbor sums. Compare nodes across passes by label. Growth between passes and storage per node are unrestricted.

## Action network

Talk uses a two-layer transformer with width 96 and four attention heads. The legacy bands reader partitions nodes by ID into eight bands with 59 statistics each. The context has **472 values**. Each candidate has **474 values** consisting of the simulated change in those statistics, control identity and activation rank. The separate eight-value activation summary supplies the novelty target.

The earlier `direct_v1` reader uses the same widths for both networks. Eight context values describe counts, occupancy and overflow. Up to 48 nodes ordered by activation carry scaled ID, activation, frequency, recency and stability. Up to 32 directed links carry source and destination slots, weight, distance, connection strength, threshold and activation. A negative source slot marks a parallel link. Endpoint activations, weight and link activation determine priority. Up to eight places are reserved for parallel links among retained nodes. Empty places are zero-filled.

Each candidate has an eight-value header describing the node, context slot and neighborhood, followed by up to 29 neighbors with primary link features in both directions. Control identity and activation rank remain the final two values. Candidate records replace simulated band changes. The graph retains omitted records. Training history records context coverage under `packing`. The reader is fixed at checkpoint creation because the channels have different meanings. The novelty target remains unchanged.

| Output | Prediction or decision | Training signal |
|---|---|---|
| Policy | Select a control during a question or self-test | PPO with task rewards or bounded confirmed credit |
| Confidence | Probability that the next sampled byte guess succeeds | Binary cross-entropy on the observed hit |
| Novelty | Current unfamiliarity relative to prior average familiarity | Squared error against normalized activation familiarity |
| Reward | Expected payout in reward points | Binary cross-entropy on payout scaled by 5.25 |
| Value | Relative future value | Squared differential temporal-difference error |

The lifetime statistic is correct guesses divided by tests across training, automatic sandbox exposure and periodic corpus feeds. Checkpoint restoration preserves counts and sampling position. Before the first sample the statistic is unavailable. A finite prior keeps the network trainable at zero or perfect accuracy. Each new result changes the average by (hit − old average) / new count. A longer history adapts more slowly to changes in the input distribution.

For familiarity F and its previous running mean M, the novelty target is 0.5 + 0.5 × (M − F) / max(M + F, 1e−8). New rounds share the live familiarity baseline. Prediction accuracy covers sampled outcomes only. TextProd answers continue to train the policy and content scorer. They cannot replace sampled byte outcomes as labels for confidence, reward or value.

## Sparse next-byte self-tests

A self-test is a training event triggered by input exposure. It consumes no sandbox action. Ordinary online collection, periodic corpus replenishment and applied sandbox sessions are eligible. Evaluation, manual observation, the initial feed and manual graph feeds run outside the test scope.

1. Sample a geometric gap with probability 1/8,192 per eligible byte. Skip the first byte of each input and carry the random countdown across inputs. Keep document boundaries intact.
2. Activate the revealed prefix on a private graph and run one TextProd control sequence. Compare the submitted output to the next byte, preserving literal whitespace.
3. Apply the [bounded reward rule](#self-tests-on-new-encoded-runs). Checkpoint the pending value target, sampling state, familiarity statistics and cumulative counters. Complete sandbox sessions commit their staged updates. The original input is processed once by the live graph.

**Project KPIs.** Next-byte accuracy is lifetime correct predictions divided by sampled predictions. Avg composite score is 100 times the unweighted mean of running domain accuracies. For TextProd alone it equals cumulative answer accuracy in percentage points. Overview and Training show the same two values. The chart window affects only the trend lines. Compare runs with matching question pools and self-test readers.

Earlier `persistent_prefix_v1` runs used a 256-candidate byte decision. Their results measure a different prediction process.

The [sandbox-only experiment](SANDBOX_ONLY.md) is the next validation step. Its independent action schedule is proposed. The current automatic path still runs inside regular training.

## Controls and TextProd

The trainer configures 59 of 73 defined controls. Availability depends on environment and tool state. The [registry](CONTROL_TOKENS.md) covers individual actions. Seven option slots accept environment choices first, then model drafts. For choice tasks, submit scores occupied slots. Writing saves the current draft and Python runs the editor contents. Slots clear on submission.

TextProd activates the prompt and keeps the target separate. The model can use `readActivation` to populate its draft before submitting. Grading compares case-folded whitespace-separated words. The current exact-only text mode requires the entire normalized answer to match. Legacy containment probes can accept a contiguous target within a longer response. Image and sound classification require an exact label. Generation questions require a matching render. Exact matches are reported separately.

| Event | Reward contribution |
|---|---:|
| Each non-submit action, including one that triggers forced submission | −0.02 |
| Exact text submission | +3 plus 0.5 precision bonus |
| Incorrect nonempty submission | −1 |
| Empty submission | −1.5 |
| Each non-whitespace character beyond the target length, including on misses | −0.01 |

Since E2281 the trainer records the excess character price with the run. Precision bonuses remain unchanged. Sandbox traces distinguish the requested action from the executed one. The reward head learns the observed immediate outcome of the executed action. Forced substitutions contribute to the value history and are excluded from the policy objective and advantage normalization. The novelty comparison records 0.1 times the reduction in squared prediction error from conditioning on the action. It has no effect on reward.

The [paired evaluation](reviews/E2265-optimization.md) also reports answer specificity and output length.

The normal TextProd round limit is 12 actions. A forced ending grades the current result. The standard training blend is zero, so measured environment reward drives the policy. The intrinsic diagnostic rewards agreement with familiarity direction and includes a growth bonus. Novelty error trains its own forecast. Adding novelty accuracy to intrinsic reward is still proposed.

### Still image protocol

The desktop image channel uses eight bytes per still. Each byte describes one row of eight pixels, top to bottom. The high bit is the leftmost pixel, 1 means white and 0 means black. For example, `80 40 20 10 08 04 02 01` in hexadecimal draws a diagonal from the upper left. An eight-byte payload is always interpreted as raw rows. Pillow handles single-frame PNG and JPEG inputs up to 4 MiB and 4096² pixels, flattens transparency onto black, rescales luminance to 8 × 8 with a box filter and thresholds without dithering. This loses color, fine detail and the original aspect ratio.

- A TextProd question may include `"image": [128,64,32,16,8,4,2,1]`. Paired probes keep this field. The answer stays private. Existing questions have no new requirement.
- A sandbox host can set `page_images[page]` or supply image data in page content. The automatic sandbox also checks `data/sandbox_images/<page>.png` for registered page names such as `home` and `game`. No default images are installed.
- After reset, a host can call `env.present_image(source)` with eight raw bytes, an eight-integer list, encoded image bytes or a Pillow image. The input buffer clears at the next round or reset. The image is separate from the seven choice slots and the text draft.
- The world model activates shared byte nodes with a 0.97 recency factor per row from the bottom and activates recognized multi-byte chunks. Training and online sandbox exposure can teach the raw frame through the shutter without UTF-8 conversion or inserted spaces. Replaying the still and rendering output only activate it. Repeated rows share nodes, so the activation map alone can lose spatial order. The row cursor gives sequential access to the original frame.
- `imageGen` decodes shutter labels to bytes and ordinary text to UTF-8. It concatenates draft tokens without spaces, falling back to the staged token. It takes the first eight bytes and pads the bottom with black rows. The PNG is available as `env.image_output` during the round. The input still remains unchanged. The trainer replaces `logs/training_image.png` and the automatic sandbox replaces `logs/sandbox_image.png` on successful renders. Only the host chooses the output path. The policy receives activation feedback. Generation exercises use the ordinary submission reward and existing heads.

### Media curriculum

TextProd imports 332 exercises from `data/media_v2.json` by stable ID. Rebuild the training source with `python3 -m scripts.build_media_curriculum`. Refreshing preserves existing attempts. The 96 image recognition exercises cover quadrant, bar position relative to a dot and comparison of halves. The 108 audio recognition exercises cover beat count, peak timing, pitch contour and repeated phrases. The original held-out pilots remain separate.

Each modality adds 64 generation exercises. The first 48 use instructions to copy one symbol, repeat a pair twice or reverse a pair. The remaining 16 specify a white row or column on black, or a full-strength frequency band for two or four slices. The model builds a draft and calls the requested generator. Only the prompt enters the graph initially. The resulting render feeds back through the usual activation path.

Submission checks the most recent in-memory output of the requested type in this round. An image must match all eight decoded rows. A sound must match all 64 measured time and frequency levels after WAV encoding. This permits different waveforms with the same representation. The trainer uses the same rule for voluntary and forced submissions and matched probes. No render means a miss. Exact renders earn the usual correct reward and precision bonus. Draft text is tool input and carries no final answer length cost on these tasks. Action costs remain in effect. The dashboard marks reference previews as targets. Audio previews approximate the spectrum.

### Image classification pilot

**Media scoring · exact_label_v2.** The existing submit control grades the whole response against one private label, ignoring case and whitespace differences. For a picture of an 8, submit `8`. For a rising tone, submit `rising`. Extra guesses, prefixes and punctuation fail. The same rule applies to saved drafts, forced submission, scorer supervision and both halves of a sandbox comparison. Ordinary text retains containment scoring. Historical counters remain in place and the Questions view reports separate label-only hits and attempts. A coincidental exact byte match remains possible. Always check performance with swapped and blank inputs.

The desktop TextProd loader imports `data/vision/pilot.json` by stable image ID. Existing attempts, retirement and tier records survive a repeated import. The held-out file `data/benchmarks/image_v1.json` is excluded from the loader. Each split has five images per class across 28 classes. The fixed `image_level` describes task complexity while the ordinary difficulty tier can change during reranking. TextProd draws uniformly with replacement from all active, valid questions. Tiers are for review only. Source, attempt count and accuracy do not weight the draw.

Run `python3 scripts/build_image_questions.py` from the desktop project root to rebuild both sets from the local MNIST archives and translated templates. Run `python3 -m scripts.preview_image_questions` to rebuild the offline gallery. Run `python3 -m scripts.review_image_questions` to test the current checkpoint on the held-out panel, then repeat with each image replaced by one of a different class from the same task. Both passes use the same prompts, targets and seed. The routine uses disposable graphs and greedy actions. It leaves the training DB and model unchanged.

### Audio byte protocol

The host can call `env.present_audio(wav_bytes)` with up to 2 MiB of uncompressed mono or stereo PCM WAV (8 or 16 bits, 8–96 kHz). The reader averages channels, takes the first second, pads short clips with silence and analyzes eight consecutive 125 ms slices. A Hann window and Fourier transform measure amplitudes in eight bands with boundaries at 64, 192, 320, 480, 720, 1040, 1520, 2240 and 3600 Hz. The stored `audio` field has 64 levels in time order. Each input byte to the graph has three high bits for slice position and five low bits for amplitude. Frequency is the position within the slice. The shutter learns this byte sequence during exposure. The next round clears the local frame and cursor.

The renderer takes up to 64 draft bytes as amplitudes and zero-pads. It mixes the band centers, fades slice boundaries and emits an 8 kHz mono WAV, re-encoding the result for activation. The latest training and sandbox renders go to `logs/training_audio.wav` and `logs/sandbox_audio.wav`. Playback requires a user action. The dashboard reconstructs a preview from stored levels. Phase and fine frequency detail are lost.

Run `python3 -m scripts.build_audio_questions` to reproduce the synthetic pilots. Only `data/audio/pilot.json` enters training and sandbox listening pages. The 55-question held-out set uses different pitch and amplitude variations of the same patterns. Run `python3 -m scripts.review_image_questions --modality audio` for a frozen comparison with swapped and silent frames. Omit the flag to evaluate images.

### Webpage source bytes

By default the Web sandbox page rotates among three saved HTML slots. The host can call `env.present_web(source)` directly or replace a slot with `python3 -m scripts.capture_web_page 0 https://example.org/` or a local HTML path. This operator-only command saves up to 4096 uncompressed source bytes. It rejects redirects and non-HTML responses. Neither scripts nor embedded links are executed. The initial examples are locally authored pages on orbits, light and sound.

The agent can read the current page in 32-byte windows. The online sandbox learns the saved page on the session graph. The dashboard feed setting **Webpage source bytes** is off by default. Enabling it seeds the next fresh shutter-enabled checkpoint from those same snapshots before training. Existing checkpoints do not re-import them at startup. Initial snapshots are local. Explicit sandbox search can contact public providers under the limits below.

Under **World model sources**, select **Use archived web articles** and save the feed configuration to switch the next sandbox to the collection below. Leave **Webpage source bytes** off to exclude it from fresh checkpoint initialization. An archived session starts at a randomly chosen article and advances sequentially. Each local binary file contains 4096 consecutive HTML bytes from the article body. The dashboard displays provenance separately. The model receives neither the manifest nor an added title or URL. The manifest at `data/web/archive_v1/manifest.json` identifies the source Git blob and SHA-256 digest of each excerpt. The offsets below are zero-based UTF-8 byte positions in those archived copies. These historical excerpts do not track publisher updates.

| Source | Original page | Archived copy | Start byte |
|---|---|---|---:|
| Wikipedia | [Mozilla - Wikipedia](https://en.wikipedia.org/wiki/Mozilla) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/wikipedia/source.html) | 12463 |
| wikiHow | [4 Ways to Bake a Cake - wikiHow](http://www.wikihow.com/Bake-a-Cake) | [HTML](https://github.com/hunterhector/how-script/blob/aadd6613e3ad8031ff56c1bebc0beea2646f24bb/example_data/html_sample/bake-a-cake.html) | 18663 |
| The Seattle Times | [Alaskan halibut, caught by a century-old Seattle boat, provides a glimpse of Amazon’s strategy with Whole Foods – The Seattle Times](https://www.seattletimes.com/business/amazon/alaskan-halibut-caught-by-a-century-old-seattle-boat-provides-a-glimpse-of-amazons-strategy-with-whole-foods/) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/seattletimes-1/source.html) | 115301 |
| Firefox Nightly Blog | [These Weeks in Firefox: Issue 85 – Firefox Nightly News](https://blog.nightly.mozilla.org/2020/12/18/these-weeks-in-firefox-issue-85/) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/firefox-nightly-blog/source.html) | 11715 |
| Wikipedia | [New Zealand - Wikipedia](https://en.wikipedia.org/wiki/New_Zealand) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/wikipedia-2/source.html) | 53588 |
| wikiHow | [3 Ways to Steam Shrimp - wikiHow](http://www.wikihow.com/Steam-Shrimp) | [HTML](https://github.com/hunterhector/how-script/blob/aadd6613e3ad8031ff56c1bebc0beea2646f24bb/example_data/html_sample/Steam-Shrimp.html) | 24870 |
| CNN Money | [The 'birth lottery' and economic mobility - Feb. 1, 2016](http://money.cnn.com/2016/02/01/news/economy/poverty-inequality-united-states/index.html) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/cnn/source.html) | 154116 |
| GitLab Blog | [3 surprising findings from our 2024 Global DevSecOps Survey](https://about.gitlab.com/blog/2024/06/25/3-surprising-findings-from-our-2024-global-devsecops-survey/) | [HTML](https://github.com/mozilla/readability/blob/main/test/test-pages/gitlab-blog/source.html) | 18141 |

### Search and study

Library accepts a local topic or `browse`. Wikipedia filters local lookup to encyclopedia excerpts. Web provides the local catalog alongside its saved page. On Web and Wikipedia only, submitting `search` followed by a public query can contact DuckDuckGo or English Wikipedia. Opening a result can send another HTTPS request. Up to seven choices occupy option slots. Submit an exact title or let the scorer select one on an empty submit. The first 15 tokens activate the graph. Further passage requests use the normal reading controls. Web results also supply bounded byte input.

The session budget is four network calls and eight seconds including result opens. Each operation has a two-second deadline. Public search requires an available main-thread timer. Failure leaves local search available. See [Session 107](reviews/S107-training-pipeline.md) for outbound data, privacy limits and validation status.

### Local conversation

Converse sends a nonempty committed draft to the [Ollama chat API](https://docs.ollama.com/api/chat) on `127.0.0.1:11434` with model `llama3.1`. The host must already be running Ollama with that model available. The first 512 characters are sent. Generation is limited to 64 tokens and the response is capped at 1024 characters. The world model receives byte activation when the shutter is enabled and word activation otherwise. The dashboard logs the exchange. The reply never fills the draft or option slots.

A visit allows two requests. The most recent exchange can carry over to the next visit within a session. Empty submit or a forced exit leaves the page without sending. A further submit after two turns advances. Requests have a socket timeout of at most ten seconds. Each call uses the remaining allowance from a twenty-second session budget. An error disables further attempts for the session and records a status. No fallback text is inserted.

### Sandbox page behavior

Each visit allows three successful writes shared by the absorb controls. Empty and unsuccessful attempts leave the budget intact. Skip advances without submitting, grading a game, executing code or saving a draft. Writing an available page name in the draft before Skip routes to that destination. The Home page lists available destinations. News, articles, books, excerpts and web pages start at randomized positions.

Every page provides an explanation through world-model activation. Each visit begins with an empty draft, staged token and undo history. Game preloads option slots on entry. Searches populate slots when results arrive. Other pages allow the agent to copy drafts into slots. The agent can read its activations into the draft, so a saved note may repeat an input.

| Page | Interaction |
|---|---|
| Home | Read the introduction and news excerpt. |
| Reading | Use `query_forward` and `query_backward` to inspect 15-token windows of an article. |
| Game | Compare the problem’s choices in the shared bank and submit a selection. |
| Converse | Submit the draft to local Ollama. Read the reply through activation and optionally follow up. |
| Writing | Submit to save a nonempty committed draft and advance. |
| Python | Submit or run Python to execute the editor contents within the existing limits. Skip exits. |
| Library | Browse a book excerpt in 15-token windows using the same controls as Reading. |
| Listening | Inspect the supplied audio frame and its slices. |
| Web | Read successive windows of saved HTML or search for a public page. |
| Wikipedia | Submit a topic, choose an article and read successive passages. |
| Gallery | Inspect a training image by row and use the existing drawing tool. |

Writing appends one JSON record per successful save to local `data/sandbox_notes.jsonl`. Each record contains the timestamp, round, step and text. Draft tokens use the same space-separated representation as the dashboard. Control markers, staged tokens and comparison slots are excluded. Empty submissions and forced exits save nothing. A write error leaves the draft in place for retry. A new visit starts blank. Submit `edit` to reopen the last note saved in this session. A later save records a new ID and parent ID. Archived notes are outside model memory and are never automatically fed into training.

Game outcomes, writing status and absorption status enter world-model activation. Page changes preserve feedback for the next action. These signals add no page-specific reward. Snake accepts equally short legal moves toward food and pet care accepts tied lowest needs. Four-in-a-row uses the first available tier of immediate wins, blocks or central columns. Multiple offered moves can satisfy that tier. Four-in-a-row carries its board between visits. Voluntary legal moves trigger an opponent reply until the match ends. Forced submissions leave the board unchanged.

### Sandbox visit history

The desktop dashboard groups consecutive actions by page and round. Each bar counts visits, including a partial visit at the end. Selecting a page opens the most recent visit. The visit selector lists earlier step ranges in the same log or snapshot.

Each step records its page before dispatch, the executed action and reward. The first action records the initial context and options. Changes to the staged token and text draft appear separately from the selected answer. Python and text generation expose their requests and results to the local sandbox log. These copies never enter the policy input. Draft and tool text previews are limited to 4096 characters each. Listening pages support a reconstructed preview. Web pages expose the initial window and subsequent reads as escaped text. Older records cannot reconstruct missing drafts or reliably attribute a page transition.

### Tools

In TextProd and the sandbox, `generate`, `generateConstrained` and `runPython` return results through activation. They leave the draft intact and expose status in step metadata. A later deliberate read or write can put an activated result into the answer. Constrained generation retains known vocabulary. TextGen requires explicit training.

The [Python editor](python_editor.md) also accepts an explicit submit to run a draft. Forced submission does not execute it. A short-lived process interprets a restricted syntax tree with a one-second deadline. See the editor document for the supported subset, macOS memory limitations and revision rules.

## Sandbox transfer

The Overview and Sandbox headline uses the last five complete applied sessions from the transfer history. Sum the paired gains minus losses, divide by the total number of matched attempts, and multiply by 100 for percentage points. Each session contributes 100 questions. The previous five applied sessions provide the comparison. Snapshot selection and chart window changes leave this measure fixed. The expanded history also includes trials, labeled separately.

Labyrinth remembers separate windows for epoch charts, sandbox head and value traces, and the transfer chart across checkpoints. Defaults are 30 epochs, 50 actions and ten complete sessions. Select All to view full history. Lifetime summaries retain their full scope.

Every 25 completed epochs, sample 100 active TextProd questions without replacement. Score greedily, run a sampled sandbox session on a working copy, then score the same panel in the same order. Evaluation runs on disposable copies. Benchmark labels never train the sandbox learner.

The automated session starts at 320 actions and can earn [extra time](SANDBOX_LEARNING.md#earned-sandbox-time) with batches of 64 actions and a final partial batch if needed. With `average_earned_reward_v1`, only observed credit triggers policy updates. A batch without feedback can still contribute graph changes. With `lifetime_self_test_accuracy_v1`, sandbox policy credit combines observed changes in lifetime accuracy, the change in the value forecast at the next decision, and 0.01 times any positive increase in relative novelty within the batch. At an update boundary the next state supplies the successor value. A missing successor contributes no forecast change. The 64-action batch size schedules optimization only. The world model can absorb experience. TextGen and the content scorer stay fixed. Each automatic session works on a copy. After a matched retest, the trainer adopts the graph and network weights from a complete session with finite learned parameters, then saves the epoch checkpoint. Gains and losses are both retained. Neither score decides whether the session is applied. The trainer keeps its existing optimizer state. Sandbox optimizer moments are session-local. Timeouts and incomplete sessions do not transfer model updates. Manual observation remains isolated.

In the dashboard, Applied means the trainer accepted the changes in memory. Check the subsequent epoch save in the training log to confirm durability. Historical sessions without an applied flag are trials.

Report accuracy change in percentage points, gains, losses, retention and actual updates. Incomplete sessions are excluded from averages. The [review rubric](review_template.md#matched-sandbox-comparison) distinguishes transfer from generalization and manual observation.

After a qualifying lookup, the evaluator checks exact completion on up to four opened passages and comparison excerpts before and after the session. The next consecutive sandbox can repeat the opened prompts from the last applied snapshot before its own exposure. These optional checks never decide persistence. See [the measurement protocol](reviews/S107-training-pipeline.md#measuring-independent-progress).

## Checkpoint management

The active desktop file is `checkpoints/incremental_v44_rewhead.pt`. It contains the graph, policy and scorer, optimizer states, TextGen state, head target versions, pending value samples and training progress. Check the saved epoch separately from the latest history row.

| Operation | Effect |
|---|---|
| Start Train | Resume the active checkpoint and its stored shutter mode |
| New Legacy Checkpoint | Archive the run and initialize a standard graph from saved token sources |
| New Encoded Checkpoint | Initialize encoded graph inputs with the shutter and saved sources, skipping library fitting |
| New pretrained checkpoint | Initialize the encoded graph, then fit compatible starting examples for six passes |
| Feed World Model | Add the selected material to the current graph without resetting the run |
| `python3 scripts/new_checkpoint.py --byte-shutter` | With training stopped, archive and reset into byte mode on the configured desktop |
| Restore | Load an archived run with its original graph mode |

#### Source inventory

The desktop corpus stores historical source counts in `data/text_corpus/corpus.json`. The adjacent `inventory.json` records source metadata, Gutenberg IDs and titles, cached topics and original file information. Compressed math inventories preserve item identifiers. The inventory cannot reconstruct every original token sequence.

The training feed, TextFidelity and TextGen corpus loader now reuse GenTrain passage tokens in memory. At E2975 this provided 1,909 passages. The reading environments and sandbox library use the 313 named excerpts from six books when the full library is absent. Excerpts do not represent complete chapters. Source counts describe historical ingestion, not the current sample pool. Rebuilding from raw math exports or original books requires fetching those sources again. Compare results across this change with the smaller feed in mind.

Only the project owner starts and stops training through Labyrinth. A manual sandbox request during training returns a message. Automatic paired sandbox sessions keep their regular schedule. Closing the server leaves the trainer alone.

#### Checkpoint space

The training log and Labyrinth status display warn when free space falls below 3 GiB plus the larger of 512 MiB or twice the active checkpoint size. Training and routine saves continue below this advisory level. If a model or training history write actually encounters a full disk or quota, the trainer keeps the pending state in memory, removes the partial temporary file and retries every 60 seconds. Progress waits for that write. The previous complete file remains available. Other write failures can still interrupt a run.

Manual initialization, archive creation and restoration retain a 2 GiB reserve plus estimated staging space. When a policy milestone lacks this reserve, the trainer reports the skipped extra archive and continues after its regular save. The dashboard's legacy restore also budgets a backup of the active model.

Block summaries report peak resident memory, free disk space and checkpoint size. A reopened dashboard recognizes the auto-trainer lock. Stop Train requests a stop after the current block when the dashboard was opened separately from the trainer.

New desktop archives retain one verified model under `checkpoints/archives/<timestamp>/checkpoints/`. The dashboard's `saved_ep…pt` entry is a relative symbolic link to that model where supported. Move the complete checkpoints directory together. When exporting a standalone model, copy the link target. Each successful link creation also checks older local dashboard copies against their matching timestamped models. Only identical files are replaced with links. Cloud-only entries, missing targets, different contents, unrelated legacy files and the active model are excluded. Run `python3 -m scripts.checkpoint_storage` to preview or add `--apply` to compact verified duplicates.

TextProd-only blocks skip article preparation for TextFidelity. Corpus reads retry twice after a filesystem timeout. If the optional scheduled feed still times out, the trainer logs the skipped feed and continues. Required data failures and invalid JSON remain visible.

Question databases and their counters have independent checkpoints. The cross-run sandbox summary also survives resets. The automatic trainer reloads Python code when the next block starts. An already running dashboard server needs a restart for server-side changes.

## Implementation map

| Local path | Responsibility |
|---|---|
| `src/world_model/token_graph_world_model.py` | Observation, activation, bands and serialization |
| `src/world_model/shutter.py`, `capacity.py` | Live byte recognition, promotion and ranked pruning |
| `src/world_model/byte_test.py` | Random prediction schedule, immediate feedback, calibration and correlation metrics |
| `scripts/new_checkpoint.py`, `scripts/feed_world_model.py`, `scripts/start_examples.py` | Saved source initialization, additive feed and library fitting |
| `src/world_model/byte_graph.py`, `scripts/byte_growth.py` | Isolated byte-only pilot |
| `src/neural_net/transformer_action_network.py` | Action and head predictions |
| `scripts/train_focused.py`, `scripts/value_rate.py` | Action collection, supervised targets and updates |
| `scripts/train_incremental.py`, `scripts/sandbox_eval.py` | Training blocks and paired sandbox sessions |
| `scripts/transfer_kpi.py`, `scripts/review_progress.py` | Cross-run history and review |
