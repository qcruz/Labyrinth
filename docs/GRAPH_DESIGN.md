# Graph-Only Model — Design Notes

**Updated 1 January 2027 · activation_use_v17**

## What it is

A byte-level compression model. Every byte the agent observes flows through
a directed graph. Recurring byte patterns form compound nodes (chunks).
Chunks that co-occur form association edges. Over time the graph builds a
hierarchy: bytes → bigrams → longer chunks → cross-chunk associations.

The graph is simultaneously the world model and the action selector. There
is no separate neural network — selection emerges from activation dynamics.

## Live byte spans

A fresh graph contains 256 byte nodes and 39 active controls. Streaming training and sandbox use the same graph. Each incoming byte completes every contiguous suffix of the observed input. Each distinct multi-byte suffix uses one ordinary literal node. Controls advance the graph clock without entering the observed text. A new input resets the prefix.

Suffixes predict subsequent bytes and controls through the graph's existing lagged edges. A literal can also receive an edge from the byte immediately preceding its start when the timing matches. Complete questions earn retention under the same rule as other compounds.

The dashboard defaults to 65,536 nodes, 3,072 incoming edges per ordinary node and 6,144 per control. All nodes share a 3,000,000 link budget and 48 MiB of literal payload. Pressure sleep frees space without promoting additional candidates. If an observation cannot fit after consolidation, the worker stops before processing that byte. Legacy checkpoints with a separate span store require a fresh graph.

## Core loop

```
read one external byte → update graph → compare all eligible scores → act or read on
```

Each `activate()` call ticks the clock, decays all activations, creates edges
from recent sources to the new node, and updates forward potential.

### Interrupting external input

The dashboard worker enables streaming for positive half-life training and
sandbox sessions. Controls use only the graph and output buffer.
Control output and internal scans remain atomic. An action can end a round
before the rest of the prompt arrives. The unread suffix is then discarded.

Each active control has its own running count, mean and squared
deviation sum in threshold_history. The shared training and sandbox graph
persists these statistics under score scale `activation_use_v17`. Loading an older
scale retains graph data and progress but starts fresh threshold and support histories. On each
decision, including after the last byte, compute thresholds from prior history.
Update the history using only deterministic potentials and Welford's algorithm,
including on waits. Compare the explored potential against the threshold.

During input, ordinary jitter requires forward evidence. A sparse spike can
give any unblocked control a competing score, even without learned edges.
Only sandbox navigation uses a control-only choice after input ends.
While input remains, compare the strongest live content score with the
eligible controls after exploration. Content includes bytes, literal sequences
and intact associations. Only the maximum content score is needed to decide
the winner. On an exact tie with content, or with no positive score, read on.
A control win executes one impulse and the graph scores again. There is no
per-byte action cap.

A content win consumes no action, activates no predicted node and earns no
backward credit. The reader observes the next actual byte even if the prediction
was wrong. The normal observation and matching rules apply. Explicit controls
may induce recall. Training reserves 37 of 64 actions for post-input processing.
After 27 actions during a read, remaining bytes stream without interruptions.
At the end, the same competition continues. Eight consecutive idle decisions
end the question as a miss. A control resets that count. Idle decisions do
not insert graph events. Empty inputs miss immediately.

Thresholds still scale jitter and describe control timing. They do not veto
a winner or promote a runner-up. Each threshold is the prior mean plus three
sample standard deviations, capped just below one. The dashboard distinguishes
deterministic and noise-assisted crossings from below-threshold control wins
during input and at end of input. Percentages use streaming actions since
start or resume. Content wins and no-signal waits are counted separately.
For pre-noise ranking, passive candidates contribute one entry, their maximum.

## Activation potential v2

Training and sandbox use one positive half-life policy. Zero half-life keeps
the older lag-only behavior. All deterministic policy inputs are in [0,1].
The graph stores raw counts and timestamps in their natural units.

### Forward forecast

Lag one stays exact for adjacent composition. Each longer edge learns its mean delay and standard deviation from observations. Predictions match within half a tick plus two standard deviations of the mean, bounded to six ticks either side of the original lag. Distinct delays can form separate edges. Learning admits differences of up to one tick plus two standard deviations and accepts repeats of the original lag. Forecasts and induced recall use the highest-count matching edge. Older edges start at their stored lag with zero spread.
For each active edge compute the following quantities.

```
baseline = (destination_activations + 32/295) / (destination_lifetime_ticks + 32)
precision = (hits + 1) / (trials + 1)
confidence = (trials + 1) / (trials + 5)
strength = precision * confidence
edge_uncertainty = 1 - confidence
error = max(0, abs(source_activation - center) / center - (1 - decay ** (2 * lag_sd)))
match = exp(-0.5 * (error / 0.03)^2)
weight = match * (1 - attenuation)
forecast = sum(weight * strength) / (1 + sum(weight))
uncertainty = sum(weight * edge_uncertainty) / (1 + sum(weight))
```

An induced source uses its recall strength in place of match. Weights at or below
1e-10 are ignored. The extra denominator unit shrinks sparse evidence. Sleep and prediction share a baseline smoothed with 32 ticks at the uniform rate over 256 bytes and 39 controls. The dashboard reports gain as (weighted mean strength − baseline) / (1 − baseline), before adding the denominator unit. A first occurrence gives the policy one implicit success. Untested edges therefore start at full precision and 20% confidence. Gain includes this prior. Measured hits and trials exclude it. A blank indicates no matching evidence. Gain is diagnostic only. This
forecast ranks next activations. It is not a calibrated probability. Controls
and literal candidates use the same forward data. Only controls execute.

### Repeated decisions on the same activation

The streaming policy multiplies the local saturation draw probability by one minus the maximum byte forecast on a fresh tick. Following a passive wait without a graph activation, it restores the full draw probability and divides the passive bid by one plus the number of waits at this tick. An activation or reader reset restores the full passive bid. The learned forecast stays unchanged. Neither rule examines the input length, task label or requested action.

### Checkpoint scoring settings

Each slider ranges from zero to one. The three experimental sliders default to
0.5 for fresh dashboard runs. Setting all three to zero restores the v13
equations. Exploration still sets the main exploration and exploitation balance.

- Discovery usefulness shifts incoming use toward credit per confirmation
  weighted by the discovery those confirmed edges led to. At full strength
  only the active incoming paths contribute to utility.
- Loop pressure gives alternatives an extra chance of a spike when a dominant,
  well-established control leads to little observed discovery. A control
  can dominate again after its direct activation has faded. This adjustment
  uses current predictions and learned edge histories without a loop counter.
- Novelty reach favors the more novel downstream branches over the existing
  four hops. It can also increase the appeal of Submit when that action leads
  to novel input.

The worker writes the actual scores' parameters, graph limits, half-life,
formation threshold and sleep settings into the checkpoint header. On resume,
saved settings take precedence over global defaults. Explicit edits override
saved settings for that run and persist on the next checkpoint save. Earlier
graphs retain their stored knobs and use dashboard defaults for the new sliders
and sleep interval. The sandbox schedule remains independent.

### Relative support and observed novelty

Let P be the forecast after temporary focus, A the effective activation,
I the combined temporal and repetition inhibition, and N the effective
novelty including realized novelty. The baseline always uses the unfocused
forecast. Read the prior mean once per scored tick before advancing it.

```
spike = max(0, P - prior) / (0.1 + P + prior)
exploit = P * (0.25 + 0.75 * (uncertainty + (1 - uncertainty) * utility))
relative_use(mass, count) = mass / (1 + count + mass)
regular = relative_use(edge_use, co_occurrences)
confirmed = relative_use(edge_use, hits) * realized_discovery
path_use = sum(vote * ((1 - discovery_use) * regular + discovery_use * confirmed)) / sum(vote)
local_share = 0.75 + 0.25 * discovery_use
node_use = relative_use(destination_use_mass, destination_activations)
utility = sqrt(local_share * path_use + (1 - local_share) * node_use)
discovery = (spike + N) / 2
explore = sqrt(P + (1 - P) * uncertainty) * (discovery + 0.35 * utility * (1 - discovery))
gate = (1 - 0.35 * A) * (1 - 0.5 * I)
score = ((1 - ratio) * exploit + ratio * explore) * gate
next_mean = 0.98 * prior + 0.02 * forecast
```

The dashboard **Utility** column shows the value before either score adjustment.
At zero uncertainty and zero utility, a mature prediction keeps 25% of focused
support in exploitation. As uncertainty rises, developing paths retain more
of their support. At full utility the prediction keeps all of it. This scaling
leaves the raw next-byte forecast and hit statistics intact.
All current positive votes contribute to the denominator, including links
with no use credit. The shared node term measures how often that candidate
has helped predict later observations as a source. It can transfer across
prompts that support the same candidate. With no support, utility is zero.
There are no byte classes or question labels. The square root gives small
use rates a measurable effect. The bonus fills at most 35% of the remaining
discovery range. It changes neither forecast precision nor credit assignment.

The exploration ratio is the primary policy setting. At zero the scorer
uses gated exploitation alone. At one it favors supported novelty, surprise and utility.
None can create deterministic support from zero. The initial
0.25 is a test setting. This ratio is a score weight, not a fraction of
actions chosen randomly. No correctness labels enter this equation.

The dashboard shows the last decision for eligible controls. Forecast is
unfocused. Exploit includes focus, utility and uncertainty. Score shows the MLP bid when enabled.
After noise is the score compared with Threshold. Policy changes compares
pre-noise ranking against gated exploitation on supported decisions. With
the MLP enabled it also reflects the learned policy. Random choice compares the
pre-noise winner with the selected control. Disabled controls show dashes.

Confirmed edges optionally store an eighth value, realized novelty. This
starts at zero and moves 20% toward the discovery value on each resolved hit.
For each actual external byte, P uses strict votes from before the observation.
L is the longest pre-existing literal suffix length, or one. C is the
lag-one edge occurrence count from the preceding primary activation (byte
or control) to the observed byte, or zero for a missing edge. The incoming
byte cannot supply its own evidence. Induced recall never opens a trial.

```
P = sum(strict_byte_votes) / (1 + count(strict_byte_votes))
discovery = ((1 - P) + 1/L + 1/sqrt(1 + C)) / 3
```

A direct hit receives this value immediately. Internal hits each receive one
update from the first consecutive external observations within the following
16 graph ticks. Average those values and multiply by 0.8 raised to the
delay in ticks to the first observation. For example, observations at ticks
two and three followed by an internal action at tick four give the two-byte
mean times 0.64. A window without observations moves realized novelty toward
zero. This delayed average affects future rankings through realized novelty.
Confirmed and newly observed paths share one use impulse per external byte.
Missed forecasts update precision only. Pending credit is transient and
cleared at graph boundaries or compaction. Prior learned values persist.

Average realized novelty using the incoming votes as weights. The resulting
value fills that fraction of the space between effective novelty and one.
It leaves the raw forecast unchanged. This measures discovery, not correctness.

### Reachable novelty

Positive-lag edges may connect a node to itself. A repeated byte can
therefore predict another occurrence without firing itself. When a literal
covers a byte, the byte retains its immediate byte predecessor and the
literal receives the older context. Reader boundaries clear predecessors.

The graph assigns local novelty to each live node. Recency recovers with
the activation half-life. Unfamiliarity decreases with lifetime uses. The
uncertainty term measures scarcity of outgoing forecast trials. The separate
decaying fire counter remains diagnostic only.

```
trace = 2^(-ticks_since_activation / half_life)  # zero if never activated
uncertainty = weighted_mean(1 / sqrt(1 + outgoing_trials), weight)
local = 0.325 * (1 - trace) + 0.40 / sqrt(1 + lifetime_uses) + 0.275 * uncertainty
direct = (0.40 / sqrt(1 + lifetime_uses) + 0.275 * uncertainty) / 0.675
p_ij = weight_ij / sum(outgoing_weights_i)
future_0 = 0
x_ij = exp(-lag_ij / 128) * (local(j) + future_(h-1)(j))
mean = sum_j p_ij * x_ij
cubic = (sum_j p_ij * x_ij^3)^(1/3)
c = (1 + novelty_reach) / 2
future_h(i) = 0.8 * ((1 - c) * mean + c * cubic)
reachable_novelty = future_4 / (0.8 + 0.8^2 + 0.8^3 + 0.8^4)
mixed = 0.5 * direct + 0.5 * reachable_novelty
effective_novelty = mixed + novelty_reach * reachable_novelty * (1 - mixed)
```

Uncertainty defaults to 1 without outgoing trials. The denominator uses
undiscounted edge weights, so even a sole distant connection loses value.
Four synchronous sweeps limit cycles and bound the result to [0, 1]. Paths
can include byte sequences, associations and controls.
Dormant associations are excluded. The cubic term gives unusual destinations
more influence in a broad neighborhood. For one destination both means agree.
The cubic share starts at one half with the novelty reach slider at zero.
Direct novelty excludes recency because candidate recovery already applies it.
As downstream destinations, controls use the stronger of impulse and graph recency when computing local
novelty. Internal writes cannot manufacture freshness by advancing graph time.

`src/world_model/novelty.py` builds a sparse projection from existing graph
records. Small graphs refresh every tick. As edge counts grow, the edge
snapshot interval rises to at most 512 graph ticks and the recency and
propagation interval to 16 ticks. At 65,536 projected edges or more,
SciPy can reuse two compressed sparse matrices for the linear and cubic
terms. The NumPy fallback evaluates the same four sweeps. Changes can take that long to affect scores.
New compounds receive local novelty before their edges enter the projection.
Load and sleep invalidate the cache. No separate trained weights are saved.

The dashboard control table pairs downstream-only **Avg reach** at selection with **New
nodes / use** formed during external reads before the next control in the
same reader. Both averages use completed intervals, including intervals with
no new nodes. Sleep, scans and emitted bytes are excluded. Statistics begin
with this version and follow the selected environment and page. Compare
similar graph occupancy, since a full graph cannot form new nodes until
space opens. These passive measurements cannot establish causation.

### Temporal inhibition

Only control candidates receive inhibition. Bytes, compound nodes and controls can all supply it. Look up surviving incoming links
at all lags, including beyond the learned timing window used by forward prediction.
A source must still be active. Missing edges and dormant sources are neutral.

For each source and control pair, count occurrences across all surviving
lag buckets. A bucket must hold more than half the occurrences and have at
least two measured forecast hits. Equally common alternatives cancel this
source's inhibition. A current match within the ordinary lag window and
1% activation tolerance also cancels it, even if a later bucket dominates.

```
lead = stored_lag - (clock + 1 - last_source_tick)
consistency = max(0, 2 * bucket_occurrences / total_occurrences - 1)
early = 1 - exp(-lead / 4)
weight = ((hits + 1) / (trials + 5)) * (1 + ln(1 + hits))
vote = weight / (1 + weight) * consistency * source_activation * early * (1 - match)
inhibition = sum(vote²) / sum(vote) if sum(vote) > 0 else 0
```

Use only positive leads with source activation more than 1% above the
learned center. A just-observed source with a lag-12 link is 11 ticks early
for the next decision. Its vote fades toward zero as the expected tick
approaches. At or after that tick it cannot suppress the destination.

The control table shows normalized inhibition alongside forward support. Zero
support already implies zero deterministic score, so the scoring path skips
inhibition there. The dashboard can still show future evidence. The fourth
scoring feature combines timing inhibition and repetition load.

### Occasional exploration of the scoring factors

The noise scale is twice the exploration ratio. At zero, control ranking
uses no stochastic tie break, jitter or spikes. Explicit random controls,
graph growth and environment sampling still have their own randomness.

Per-factor exponent probability is 3% times the noise scale. Independently
draw exponents log-uniformly from 1/16 to 16 for exploit, explore and gate.
Restore the original peak before jitter. During streaming, each eligible
control receives symmetric jitter up to 5% of its threshold times noise scale.
Conditional on the graph, each control can independently spike.

```
pressure = leader_support / total_support * leader_activation * (1 - leader_novelty)
leader_chance = noise_scale * 0.001
budget = loop_pressure * leader_forecast * leader_forecast_share * (1 - leader_realized) * (1 - leader_Q)
other_chance = noise_scale * (0.001 + 0.009 * pressure² + budget / number_of_alternatives)
uncertainty = 1 - (highest_forward_support - second_highest_forward_support)
pulse = exploration_ratio * (1 + uncertainty) * uniform(1, 2)
```

The margin includes live content whenever waiting is allowed. A missing
runner-up has zero support. The margin measures ambiguity. A pulse changes
only the current score.

After ordinary exploration, each intact source activated on this tick with a
retained lag-one row supplies pressure p = activity × repeats / (repeats + 4)
× (1 − reachable novelty). Repeats exclude the first activation. Pressure
does not require a dominant continuation or a confirmed prediction.
Overlapping sources share one opportunity at the maximum pressure P.

With probability 0.20 × noise_scale × P, sample one unblocked control below
the current peak, allowing all unblocked controls if the peak is zero.
The weight is the p-weighted mean of 1 / sqrt(1 + count) across these
sources. Count is the retained lag-one occurrence count to that control.
Missing links count as zero. This lookup neither creates edges nor preserves
retired counts. Equal weights give uniform exploration. `local_weighted_spikes`
counts draws with unequal weights. `local_unseen_spikes` counts draws where
the chosen control had no edge from any contributing source.
Add exploration_ratio × (1 + P) × uniform(1, 2) before normalization.
No established control forecast is required. The extra draw uses no cursor,
question labels or buffer contents. A strict overtake increments
`predictable_wins`. The reader separately counts post-input attempts
and overtakes for review. These counters do not affect scoring.
Divide by the greater of one
and the explored peak and floor negatives at zero before choosing the winner.

### Experimental MLP

In Graph only, check **Experimental MLP** before starting or resuming a
positive half-life training run. Off uses the fixed equation. A checked
run changes control choices and therefore learned graph data. Switching it
off preserves those graph changes. For a comparison start a separate fresh graph.

**First layer.** For K candidates, form a K × 36 matrix. Each row describes
one node. All rows use the same 36 × 32 matrix and 32 biases. There is no
parameter indexed by node ID. Edges carry context into the node features.
The two peak inputs summarize competing byte and control forecasts.
The checkpoint node cap bounds the batch. Rows for inactive content are skipped.

```
H1 = tanh(X  @ W1 + b1)       # K × 32
H2 = tanh(H1 @ W2 + b2)       # K × 16
bid = sigmoid(6 × (H2 @ W3 + b3))
```

There are 1,729 trainable parameters. The ordered feature names are in
`src/world_model/scoring_experiment.py` and the saved report. They include
activation, recency, support, inhibition, edge reliability, lag error, novelty,
uncertainty, relative use, focus, attenuation, exploration and the fixed
score in scaled log odds. Initialization routes the fixed score through one
unit of each layer so its ordering provides a starting point. All weights can
change. No task label, correct answer or tier enters this calculation.

V3 scores supported content and every unblocked control directly. Unsupported
controls can win. The fixed equation's factor redraw is disabled in this
mode. Streaming jitter, sparse exploration and the passive wait discount
still apply. Graph byte accuracy always uses the underlying forward forecast.

**Live search.** Each arm uses one sign of the same random perturbation.
It runs for at least 32 training actions, ends at a question boundary and
requires a frontier attempt. Reviews consume actions but earn no credit.
Sandbox actions are excluded. Byte measurements include passive reads.
For each arm, aggregate the following over frontier attempts.

```
progress = 100 × frontier wins × 32 / training actions
accuracy = byte hits / byte trials
compression = 1 - symbols / external bytes
efficiency = byte hits / (byte trials + summed nodes / 10000 + summed edges / 1000000)
score = progress + accuracy + compression + efficiency
```

Each secondary term ranges from zero to one and is zero without observations.
The node and edge sums sample graph size at each prediction. Efficiency is
a size proxy, not wall-clock timing. The score difference compares gains
between arms. Ties leave weights unchanged. Tier changes discard unmatched
comparisons. Sequential arms experience different questions and evolving
graphs, so compare progress across fresh runs before adopting a formula.

The checkpoint saves version 3 weights and optimizer state. V1 and V2 used
incompatible residual outputs. Enabling V3 on those graphs initializes a
new scorer. The worker writes `checkpoints/graph_only/scoring_mlp.json`
with weights, recent windows and a quadratic approximation to the learned
control bids once sufficient samples and updates exist. Holdout error measures
agreement with the network on later samples, not training performance.

## Control execution and timing

At tick `t`, a source last observed at `s` predicts the next tick using lag
`t + 1 - s`. A source firing now can therefore predict its immediate
successor. Pending edge confirmations use the next actual activation.

### What each impulse changes

Training and sandbox share 39 controls. The graph holds activation, recall,
attenuation and focus. The only separate working memory is the output buffer.
Every writer appends immediately. A writer with no qualifying literal emits
nothing. A write fires its control first, records retrieval markers and then
activates each emitted byte in order. Each emission starts a separate prefix.
The same literal and association mechanisms operate on that prefix. A repeated
byte gets a new graph tick. External input resumes at its unchanged cursor.
The reader runs no intermediate control decision inside the write. Each tick
checks capacity in the dashboard worker. Long writes can therefore increase
runtime and pressure sleeps. Buffer edits do not replay earlier bytes.

Internal ticks can confirm temporal forecasts. They cannot advance the
external accuracy denominator, generate direct novelty or award reverse use.
Later external observations can credit a confirmed path through those ticks.
Only controls and external observations age the impulse clock. A non-writing
recall can still vote without creating a temporal event. Access recency uses
the later of observation and retrieval.

The latest recall marker persists across rounds and checkpoint reloads and
retires with its node. Older checkpoints start without markers. Active recall
strength is transient. The dashboard shows writes and recall IDs in its rolling
trace. Neither the trace nor an unbounded event history feeds the graph.

When choosing a literal, `appendNovel` multiplies effective novelty by
`1 - decay ** ticks_since_access`. It reads observation and recall times on
every choice, even between novelty cache updates. A newly formed literal
with no observation or recall retains its full score. A just-accessed literal
has zero weight and recovers half its score after one activation half-life
(45 ticks in this experiment). Lag-only mode uses the same 0.88 decay as
induced recall. If all candidates have zero weight the writer emits nothing.
All writers use the same emission mechanism.

For a prompt ending in 9, `appendActive` can write 9 and `submit` can send it.
A genuine zero byte remains a valid literal.

| Controls | Effect |
|---|---|
| appendActive, appendRandom, appendPotential | Write the most active, random active or highest supported byte. |
| appendCompound, appendActiveCompound | Write the highest scoring or most active literal sequence. |
| appendRecent | Write the byte with the newest direct activation. Internal emissions count. Induced recall alone does not. |
| appendNovel, appendOldest | Write a novel supported literal or the least recently accessed used literal with current activity or positive score. |
| appendConnected, appendPrevious | Follow links from output content forward or backward to a literal. |
| boostActive, boostRandom, boostOldest, boostPotential | Recall content selected by activation, chance, age or potential. |
| boostOutput, suppressOutput, suppressActive | Refresh or attenuate output content, or suppress the most active content. |
| dampen, sharpen | Attenuate all active content uniformly or in proportion to weakness. |
| scanOlder, scan, scanNewer | Recall up to 32 nodes in (0, .5], (.5, .8] or (.8, 1]. |
| spreadForward, spreadBackward, spread, converge | Recall content neighbors of output or active content. Connected control bids receive positive focus equal to half the bounded link weight. Convergence requires two distinct output sources. |
| decompose, compose, isolate | Recall output bytes or known spans, or attenuate competing content. |
| boostPeak, boostWeak, flatten | Modulate supported nodes by rank within controls, bytes and literals. The old pulseWave and pulsePairs IDs are dormant. |
| keepFirst, keepLast, backspace, removeFirst, reverse, clear, submit | Retain one endpoint, delete the last or first byte, reverse the bytes, clear or send the output. |

Positive focus moves support toward one. Negative focus scales support down.
Unsupported nodes stay at zero. Old tape and staging IDs remain reserved for
checkpoint compatibility. New writers use new IDs. A fresh checkpoint avoids
carrying historical edges into comparisons.

### Repetition and timing

Backspace needs output and Converge needs two distinct output bytes. Submit remains
eligible during input. Each external byte or control increments the impulse
clock once. Internal edits do not create extra ticks. For each actuator, the
last impulse supplies a trace with the configured activation half-life. Use
the larger of this trace and raw activation in recovery and exploration.

A separate load accumulates one unit per firing and halves every four
impulse ticks. Move temporal inhibition toward one by bound(max(0, load − 1)).
This experimental decay permits a first use without extra inhibition.
The same calculation applies to all controls, including at end of input.
Repetition remains possible, including deliberate repeated writes. The
round limit remains the hard stop. Transient traces reset at reader boundaries.
The impulse adjustments apply to positive half-life graph scoring.

No synthetic staging or buffer-state nodes enter the graph. Historical IDs
in old checkpoints cannot fire through the reader.

The dashboard retains the last five successful sequences per tier or sandbox
page in the checkpoint. Each step records the chosen control, its rank before
noise, the emitted bytes and a buffer preview. Previews are limited to 48 bytes.
These records are diagnostic only.

## Compression dynamics

1. **Byte pairs**: when two bytes co-occur during external input, a bigram
   node is created (e.g., `th`, `he`). These are the first compression step.

2. **Chunk growth**: during sleep, edges with weight >= threshold between
   adjacent chunks/bytes form new, longer chunks. `th` + `e` → `the`.

3. **Edge formation**: every `activate()` creates edges from recent sources
   to the current node, with lag = clock difference. Edges store the
   source's activation level as `activation_center`.

4. **Edge reinforcement**: edges have `connection_strength` (_EC) that
   increments when the edge correctly predicts the next activation
   (confirmed prediction via cross-tick pending dict).

5. **Activation-center matching** uses continuous votes. Only matches
   within 1% relative error open measured trials, preserving the previous
   accuracy definition and avoiding multiple misses from weak timing tails.

### Hierarchical recognition

The matcher starts with the current byte or control and the longest matched
literal when present. It looks up associations by
destination and checks their recorded lag against earlier source activations.
New matches can be destinations of higher associations on the same tick.
At most eight associations activate per tick, preferring shallow matches
and shorter lags. The limit bounds the added work per observation.

A matched compound becomes a source of predictions for subsequent ticks.
A learned link to a control contributes to its forward potential. Only
individual controls can execute. Association recognition never queues
actions, replays controls or advances the graph clock.

For each resolved edge forecast, record one trial and, if correct, one hit.
Literal forecasts wait for the full sequence before checking the suffix.
A hit measures prediction of an activation, even when a submission fails.

### Backward use

Every matching forecast gets a hit. Each external byte awards at most
one use impulse. Collect confirmed byte and completed literal forecasts and
fresh adjacent primitive and compound routes. Use the strongest stored prior
trace per source. When the same first edge qualifies twice, preserve its
measured vote and the longer valid trace. Keep up to 16 hops. Group routes
by primitive versus learned source. Each group competes with its peak weight,
so redundant suffixes cannot multiply the group budget.

```
confirmed weight = prediction strength × timing match × (1 - attenuation) × source activation
fresh-only weight = prediction strength of the observed adjacent edge
share = group peak / sum of peaks × weight / sum of group weights
confirmed use = share × (0.05 + 0.95 × discovery²) × 0.8^hop
fresh-only use = share × discovery² × 0.8^hop
```

Each edge and its source receive this credit starting at hop one. Count fresh
routes in `discovery_paths`, paid routes in `use_routes` and external bytes
with new routes in `discovery_impulses`. First-hop fresh-only credit and the
withheld floor are recorded in `discovery_credit_mass` and `discovery_credit_withheld`.
New links receive discovery discounted by delay once per observation.
Discovery uses the three pre-observation signals above. Forecast hits remain unweighted. A missing or replaced
edge ends the chain. Firing a control or recalling a byte alone earns no use.

Use influences selection, retention and formation. Reader boundaries and reload clear
transient chains. Resuming retains existing totals, including any credit
from earlier versions that rewarded control execution directly.

## Retention by activity over the lifetime of a node or edge

Age is measured in graph ticks. A smoothing term of 128 ticks limits the
initial advantage of a new observation. Checkpoints preserve creation times
independently of last activation. When loading an older checkpoint, existing
learned nodes and edges receive an estimated age of 2,048 ticks or the graph
age, whichever is smaller. This estimate is used once and persisted.

### Nodes

Sleep protects fixed bytes and controls. It removes already broken associations
first, then retires the weakest remaining nodes and all associations that depend
on them, including through either operand of an OR event. Each removal counts
once toward the quota. Cleanup finishes the last cascade even if it exceeds
the target. Counters record previously broken nodes (`orphaned_removed`),
new dependent removals (`cascade_removed`) and excess (`cascade_over_budget`).

A path keeps its assigned share of direct credit. Each credited event shares
half its credit equally among distinct learned operands. Each level repeats
this rule, combining shares at common ancestors. Literal bytestring nodes
are leaves. Fixed bytes and controls get no inherited credit. Inherited credit
updates node activation usefulness only. It cannot fire controls or add
prediction hits, observations or edge credit. The graph tracks the number
of inherited updates in `dependency_credits` and their sum in `dependency_mass`.


New nodes cannot reuse retired IDs. Older nodes lose retention ties.
Use the following shared formula for nodes and edges.

```
rate(x) = 32*x / (32*x + age + 128)
relative_use(u,x) = u / (1 + x + u)
retention = 0.60*relative_use(activation_use,opportunities) + 0.30*hits/(trials+2) + 0.10*rate(observations)
```

Node opportunities count activations alone. Node observations also count incident confirmations. Edge opportunities equal edge observations. During sleep, before the age bonus, add the following to node retention.

```
repeats = max(0, activations - 1)
expected = sum(outgoing_trials * destination_baseline)
lift = max(0, hits - expected) / (hits + expected + 4)
bonus = (1 - retention) * 0.25 * repeats / (repeats + 4) * lift
```

This gives repeated, reliable predictors up to a quarter of the remaining headroom. Hits and
trials pool outgoing forecasts. Edge observations count co-occurrences and
confirmations. The initial smoothing protects twice-observed links against
immediate replacement by a slightly shorter single observation.

### Formation and compression review

The three headline measures are next-byte accuracy, compression and curriculum progression.
Compression divides streamed external bytes by the fewest non-overlapping graph symbols
needed to represent them. For each new prefix, the reader takes the cheaper of a single
byte after the prior prefix or one previously available literal after a shorter prefix.
It checks availability before promoting the current suffixes. Costs reset per input,
including after an interrupted question. Only cumulative byte and symbol counts persist.
Output ticks and recalls are excluded. This measures reuse of the graph vocabulary and
does not include the cost of storing the vocabulary or edges. Earlier runs start counting
when the updated worker resumes. The measurement has no effect on selection or learning.


For a new link from a compound beyond lag three, the live learner samples with probability equal to the source activation. Matching existing edges always reinforce. Short links, base sources and exhaustive literal formation remain unaffected. Before percentage trimming, sleep discards links beyond lag three that are at least 32 ticks old with exactly one occurrence, zero confirmations and no activation-use credit. The ordinary quota applies to the survivors.

The dashboard counts the top forward byte before each external byte after the first in a frame, including the effects of intervening controls. Zero support counts as a miss. Ties favor the lowest byte ID. Efficiency divides accuracy in percentage points by average graph size across those trials, measured in units of 10,000 nodes or one million edges. These measurements never feed the policy. Confirmed edge share is a snapshot, refreshed with graph records.

### Accuracy relative to chance

Sleep estimates the chance of a destination activating on a random tick from the smoothed activation frequency defined in the forward forecast. For a link with at least 32 ticks of history and eight resolved forecasts, expected hits equal trials times that rate. Links below expectation go first within the normal outgoing trim budget. Sleep removes a link outright if the deficit exceeds twice the square root of expected hits times one minus the rate, even when the percentage quota rounds to zero. This margin is a heuristic because forecasts may overlap. Base nodes remain permanent.

Learned nodes use the sum of expected hits across their outgoing forecasts. Mature nodes with at least eight forecasts and fewer hits than expected rank behind idle nodes for removal and before unproven singletons. They remain subject to the node budget. Young links and nodes still compete under existing capacity, unsupported-link and percentage rules. The accuracy tests use graph observations alone and do not assess task success.

### Development during sleep

Sleep normally runs every 200 actions. Age counts graph ticks since creation, including observations and control activations. Use the node retention score above or the edge score after lag adjustment as the base.

```
development = 0.05 * 2^(-max(0, age) / 8000)
sleep_priority = base + (1 - base) * development
```

This adds up to five percentage points at creation, halving every 8,000 ticks. The lowest priorities still compete immediately. Legacy edges without creation metadata receive no age bonus. The bonus affects neither action selection nor incoming replacement.

Each sleep decays edge activation by 500 ticks. The learned-node budget defaults to 10% (rounded down, at least one when available). First consider nodes at least 8,000 graph ticks old with no activations, recall marker, use credit, incoming or outgoing links, or surviving compound references at the start of sleep. Rank by ordinary sleep priority within each group. Next consider nodes aged at least 32 ticks with at most one activation, no recall, no activation-use credit and no confirmed connections. Fill the remaining quota from other learned nodes. No protected base nodes enter the ranking.

Outgoing trimming defaults independently to 20% per source. Zero disables percentage trimming while leaving the cap intact. Counters separate capacity removals (`edges_cap_trimmed`) from total outgoing cuts (`edges_trimmed`). Subtract capacity cuts, below-chance cuts and unsupported removals to obtain percentage losses. Credited cuts are recorded in `credited_cap_trimmed` and `credited_pct_trimmed`. `idle_removed` counts nodes taken from the first group. Removing a node also removes its incident edges. Source capacity can require additional removals. Sleep promotes at most 100 new compounds into available space. Further formation can happen while reading.

### Edges

Incoming replacement uses partial selection with the same tie rules as
full ranking. Dashboard graph records refresh every three minutes and at
run end. The live counters and two-minute checkpoint schedule are independent.
Incoming replacement and outgoing sleep trimming share the base score
`retention / sqrt(lag)`. Control destinations use a separate incoming cap,
initially twice the general cap in dashboard settings. Sleep promotion ranks
candidate associations by `rate(occurrences) * strength * (1 + relative_use(activation_use,occurrences)) / (1 + lag)`.
For adjacent literals the denominator is combined length. Used edges can
retry immediate formation at multiples of the formation threshold.
Shorter lags win ties, then lower node IDs. Sleep rounds the per-source
percentage to the nearest whole edge and enforces the outgoing cap.
Sparse sources can retain their sole edge.

Worker counters distinguish proposed links (`edge_candidates`), proposals
discarded on their creation tick (`edge_rejected`), older links displaced
by the incoming limit (`edge_displaced`) and nodes removed on their first
sleep (`first_sleep_removed`). These counters do not influence selection.

## Novelty search agent

The agent operates as a novelty search agent. It randomly tests controls
until consistent patterns emerge that move it toward discovering new node
and byte combinations:

1. **Exploration via noise**. Rare pre-threshold spikes keep
   strong learned paths from permanently excluding unused controls. The
   pulse uses no task labels. Both draws count toward Random choice.

2. **New patterns form new nodes**: when novel byte sequences appear in
   output, they form edges. Recurring sequences exceed the formation
   threshold and create new chunk nodes.

3. **New nodes form new connections**: chunk nodes participate in edges
   with their context. These edges accumulate connection strength when
   they predict correctly.

4. **Retention**. Confirmed links improve survival odds. Every learned node
   still competes for space, including highly connected compounds.

5. **Recall**. Recognized patterns can increase control potential. A useful
   sequence must win one decision at a time. Repeated failures can also
   become predictable, so task outcomes must be checked independently.

## What success looks like

- Early: random control firing, occasional accidental correct submissions
- Mid: forward signal develops on controls that follow common byte patterns.
  The same control sequences fire reliably after similar inputs.
- Late: the agent learns multi-step workflows (read → decompose → isolate
  target → append → submit) as reinforced edge chains. New questions
  activate the same workflow via matching activation centers.

## Current status (Dec 2026)

- 39 active controls across writing, activation, recall, links, potential and output
- Scoring follows [activation potential v2](#activation-potential-v2)
- Edge fields: [weight, activation_center, connection_strength, edge_activation, created_tick, optional trials, hits, realized novelty and activation_use]
- Sleep has separate learned-node and per-source edge trim settings. New edges are subject to an incoming limit per destination.
- Soft timing width 3%, measured forecast tolerance 1%
- Firing frequency retained for diagnostics
- 42% attempt accuracy observed on pool questions (early run)


## Reading Graph only

Fresh checkpoints use 16 tiers with ten wins per tier. Review wins do not advance the current tier.

| Tiers | Goal | Sequence |
|---|---|---|
| 1–4 | Control and output | control → submit → write → nonempty |
| 5–6 | Find a letter or digit anywhere | containsLetter → containsDigit |
| 7–10 | Narrow the allowed uppercase letters | A–N → M–Z → M–O → containsN |
| 11–14 | Submit exact sequences | N → NE → NEX → NEXT |
| 15–16 | Copy a visible answer, then predict a hidden answer | copyAnswer → answer |

The ranges are inclusive. For example, `abc N xyz` passes all three ranges
and containsN. Exact N requires the single byte `N`. After ten passes at
the final tier, answer training continues.

Auto sandbox defaults to enabled. Its countdown starts after ten frontier
wins on each control tier through NEXT on new runs, when copyAnswer begins. A manual
jump to a later stage does not certify completion. Older saves infer completed
tiers from seen entries and historical successes. Legacy curricula use their
original tier list. The existing settings persist across new checkpoints.

By default every 10,000 eligible training actions, the worker waits for a
round boundary and switches to the same graph in the sandbox for 320 actions
or up to an hour. Sandbox actions do not advance the training counter. The
worker then resumes the next question. Disabling the schedule cancels future
visits and interrupts an ongoing automatic visit at the next settings refresh.
Standalone sandbox runs remain available separately.

Sandbox observations include the page and the exact offered commands.
Only a submitted command matching a current offer navigates. Byte predictions
contribute to graph learning and buffer writes. They never end a round.

Selection and outcomes compares the highest eligible score before exploration
noise with the action actually selected. Both use the same tiny tie-break.
A matched choice can still involve randomness inside the control. With
half-life zero, selections are reported as unmeasured.

- Random choice divides changed selections by all paired selections.
- A round is changed if any choice changed. Each completed round contributes
  one outcome, attributed to its starting stage or page. Rounds missing
  any comparison appear separately.
- Success means an accepted training response or a valid sandbox command.
  Historical byte exits remain in the round count. Success per submit excludes
  byte exits, misses without submission and non-submit control or write wins.
  At the action cap, unfinished rounds end without sending the buffer.
  A valid training action may complete the round on any observed prefix.
  Ignore the unread remainder. Scans and emitted bytes never advance the external cursor.
  Control, Submit, Write and Non-empty show up to one through four context words
  respectively, capped at 12 characters per allowed word in total, then the instruction.
  Later tiers retain their existing formats. Misses clear the output buffer and repeat
  the current prompt. Every fifth consecutive miss, if available, sample a previously
  passed question from a completed control tier. Retry the review until passed,
  then restore the saved challenge. Reviews leave tier wins and the pool cursor unchanged.
  Sandbox navigation and its 30-action budget are unchanged.
  Any control completes the first training tier. Only an actual submit counts
  toward submission accuracy there. The second tier requires submission.
  The write tier ends when a control actually appends bytes to the buffer.
  Staging alone does not count. The next tier requires a nonempty submission.
  These same rules apply to reviews.
- History separates training and sandbox totals. Counts start with the
  updated worker. Only the last 12 completed traces per environment are kept.
  A partial round is visible while active and contributes to action windows,
  but enters outcome metrics only on completion.

Compare similar stages and round lengths. Longer rounds have more chances
to change. This comparison cannot establish the success rate of a separate
noise-free run.

### Sleep experiments and prediction use

The graph dashboard shows cumulative counters from the first run with
these mechanisms. Resuming a checkpoint preserves counts. A new graph starts
at zero. The ordinary node and edge limits still apply.

* **Adaptive tails.** A node needs two activations and positive path credit.
  At activation, let H be the configured half-life, I the age in ticks divided
  by activations, and U the accumulated activation-use credit. The new
  half-life is H × (1 + 3 × max(0, (I − H)/(I + H)) × U/(1 + U)).
  This extends the direct trace up to fourfold. Potential is recomputed.
  Extended counts individual activations. Delayed trials count resolved
  forecasts made from an extended trace after at least one tick of decay.
  Some might also have succeeded under the original decay.
* **Alternative inputs.** Regular sleep can use up to 20 of its 100 promotion
  slots, limited to one per ten observed live nodes. The shuffled allocation
  is eight shared confirmed successors, five shared confirmed predecessors,
  five pairs with both traces at least 0.1 and two random observed pairs.
  Missing pools leave slots for ordinary compounds. Duplicate pairs and
  members with two existing alternatives are skipped. Pressure sleep only trims.
* **Soft merging.** A zero-lag event stores two alternative constituents and
  its discovery method. Either member activates the event once per tick.
  At most two of the eight event matches can be alternatives. Both original
  nodes retain their own evidence. The shared node starts with no predictions,
  earns its own outgoing confirmations and competes in ordinary sleep.
  Losing a constituent retires the event during that sleep. No compound executes actions.
* **Timing consolidation.** Regular sleep compares surviving variable delays
  with the same source and destination, within six anchor ticks, each with at
  least four observations. Both means must lie within one standard deviation
  of each other using the narrower spread. The absorbed estimate must fit
  within the retained lookup window at two standard deviations. Exact
  adjacency and anchors used by temporal compounds are excluded. Counts
  and path mass sum. Delay moments pool by observation count. Only forecasts
  resolved after consolidation count toward post-merge results.

Proposals count sampled pairs before duplicate and membership checks.
Stored equals formed minus removed, including dormant events. Hits and trials
count outgoing edge forecasts, potentially many per activation. Path credits
count rewarded path steps. A forecast may contribute to multiple rows.
These counters measure use and predictive precision. To demonstrate transfer,
trace a successor learned after one member and predicted after the other.
