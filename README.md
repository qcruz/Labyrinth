# Summertalk

[![License MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**29 December 2026** · [Session 123](SESSION_LOG.md) · [Architecture](docs/ARCHITECTURE_SPEC.md) · [Graph mechanics](docs/GRAPH_DESIGN.md)

**Summertalk** is a continual learning experiment. **Labyrinth** provides its environments and dashboard. The current experiment asks whether the same graph can compress a stream of bytes and learn which actions bring useful new observations.

## Research focus

**Can the agent use what it discovers in one situation to make better predictions and decisions in another?** Our hypothesis is that seeking information can create a positive feedback loop. Useful observations build relationships, those relationships improve prediction, and better predictions guide the agent toward further learning.

For example, an agent that outputs the final byte can appear to understand a copying task. Change which symbol is requested and put an unrelated byte at the end. Success across new symbols and wording would give us a reason to investigate whether the graph learned a reusable relationship.

Every [progress review](docs/review_template.md) looks for generalization, useful predictive paths, abstractions that support analogy, exploration that improves later prediction and reusable control sequences. These are open questions. The [roadmap](ROADMAP.md) includes a proposed experiment with different scoring weights in different graph neighborhoods. The current fixed equation uses one global exploration setting.

[Milestones](MILESTONES.md) · [Design and retention](docs/GRAPH_DESIGN.md) · [Session history](SESSION_LOG.md)

## Graph only

Open **Graph only** in the dashboard. Training presents questions of increasing difficulty. Sandbox pages describe the commands available at each step. During input, a winning byte or compound prediction lets the next real byte arrive. Only a winning control executes. Both environments select actions from [38 controls](docs/GRAPH_DESIGN.md#control-execution-and-timing). Writers append graph literals directly to the single output buffer. Each emitted byte also advances the graph as an internal event. Its connections can learn order and repetition. Only external bytes earn discovery credit or enter next-byte accuracy. The graph provides all other working memory. Auto sandbox starts its countdown after all control tiers are complete. The default visit lasts 320 actions every 10,000 training actions, starting at a round boundary. The graph can recognize a sequence involving several controls, but each control still has to win its own decision.

Continuous training is checked by default. The dashboard starts a worker only when you choose **Start new graph** or **Resume graph**. Default sleep runs every 200 actions, trims 20% of learned nodes, removes [unsupported distant links](docs/GRAPH_DESIGN.md#formation-and-compression-review) and targets 20% of remaining outgoing edges per source. The dashboard sets these rates independently. Mature disconnected nodes without activity, recall, use credit or dependents go first. The outgoing cap still applies. New relationships receive a temporary [retention bonus](docs/GRAPH_DESIGN.md#development-during-sleep). Saved settings can override defaults.

In **Graph settings**, **Exploration** sets the [policy balance](#graph-scoring-equation) from 0 to 1. Start with 0.25 for 25% exploration and 75% exploitation. **Policy changes** measures how often the pre-noise policy chooses a different leader from exploitation alone. **Random choice** measures changes after exploration noise. The control table shows the last decision, including forecast, policy inputs and cumulative use credit.

For optional [Experimental MLP](docs/GRAPH_DESIGN.md#experimental-mlp) runs, enable the toggle before starting or resuming training. Leave it unchecked for fixed scoring.

The streaming worker reports `activation_use_v13_unified`. It learns all contiguous external byte spans as they arrive, including across intervening controls. [Span timing and memory budgets](docs/GRAPH_DESIGN.md#live-byte-spans) describe how these forecasts contribute to action selection. A confirmed forecast contributes to precision regardless of novelty. The graph weighs [prediction surprise, compression and connection rarity](docs/reviews/novelty-20985.md) equally when an external byte arrives. It uses no answer labels in that calculation. The **Utility** column measures relative use of active connections and the candidate node. This signal influences both exploration and exploitation. For a clean comparison with v12, start a fresh checkpoint. Earlier single-graph saves retain use totals. Experimental saves with separate span data require a fresh graph.

For faster novelty propagation on large graphs, optionally install SciPy with `python3 -m pip install scipy`. The worker falls back to NumPy when SciPy is unavailable.

- **Questions passed** includes repeat successes. **Unique passed** counts distinct question IDs. Tier progress tracks the frontier, which can differ from the question under review.
- **Random choice** measures how often adding exploration noise changes the winning action. Some controls also sample internally.
- **Graph records** shows which kinds of nodes activate and how often their links predict later activations. Compare these with success on fresh questions and valid sandbox commands.

The graph estimates [reachable novelty](docs/GRAPH_DESIGN.md#reachable-novelty) up to four directed links ahead. Every live node gets a 50/50 blend of its own novelty and the novelty reachable through its edges. Compare downstream-only **Avg reach** with **New nodes / use** in the control table to see whether higher estimates precede more discoveries.

The next milestone is to demonstrate that learned connections improve navigation on unfamiliar sandbox pages. Repeatedly predicting the same page could also improve graph accuracy. [Session 118](SESSION_LOG.md) describes how to distinguish these outcomes.

For a read-only preview of the saved graph, run `python3 -m scripts.graph_sleep_review --nodes 5 --edges 4`. It samples nodes and separates losses from node removal, outgoing capacity and percentage trimming. See the [review checklist](docs/review_template.md).

## Graph scoring equation

Training and sandbox share the `activation_use_v13` scorer with all streaming compounds stored in the same graph. At each decision the graph asks two questions. **Which node does the recent stream predict?** Then **which supported path has led to useful observations?** The same equation scores bytes, compounds and controls. Only a control can perform an action.

### The fixed score

The dashboard shows the inputs to this calculation. **Exploration** sets `r` between 0 and 1, with a default of 0.25. It controls the weight of exploration and the scale of random perturbations. A setting of 0.25 does not mean one in four choices is random.

```text
spike     = max(0, P - prior) / (0.1 + P + prior)
discovery = (spike + N) / 2
exploit   = P × (0.25 + 0.75 × (Q + (1 - Q) × U))
explore   = sqrt(P + (1 - P) × Q) × (discovery + 0.35 × U × (1 - discovery))
gate      = (1 - 0.35 × A) × (1 - 0.50 × I)
score     = ((1 - r) × exploit + r × explore) × gate
```

| Dashboard field | Meaning |
|---|---|
| Forecast | Raw forward support from the graph, before focus. This is an evidence score, not a calibrated probability. |
| Exploit | Focused forecast P scaled by utility and uncertainty. Focus can increase or decrease existing support. |
| Baseline | Destination activation frequency smoothed with 32 ticks at the uniform base-symbol rate. |
| Uncertainty (Q) | Remaining uncertainty in matched edges. This gives developing links an allowance in exploitation and raises exploration. |
| Gain | Weighted mean edge precision above baseline divided by the remaining headroom. Blank when no edges contribute. |
| Prior | Moving average of raw support before this decision. |
| Spike | How far focused support rises above the prior. This term is deterministic. |
| Novelty (`N`) | Unfamiliarity and uncertainty here, novelty reachable downstream, and novelty observed on prior visits. |
| Utility (`U`) | Relative use of the current incoming paths and the candidate itself. |
| Activation (`A`) | Current effective activation. Recently active nodes receive less weight. |
| Inhibition (`I`) | Evidence that a control is due later, combined with repeated firing. |
| Score | Policy score before random perturbations, including the optional MLP correction when enabled. |
| After noise | Final normalized decision score. Threshold scales jitter and classifies decisions. It cannot veto the winner. |

At `r = 0`, the policy uses gated, utility-weighted support. At `r = 1`, the exploration term still requires support. Utility fills up to 35% of the gap between discovery and one. It cannot create a deterministic score from zero.

### Worked example

With uncertainty set to zero, two controls have the same novelty (0.40), prior (0.30) and gate (1.00). Set exploration to 0.50 and turn off the MLP. These are synthetic inputs from the [scoring regression test](scripts/test_activation_use.py).

| Candidate | P | U | Spike | Explore | Score with U set to zero | Score with U |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.32 | 0.00 | 0.0278 | 0.1210 | **0.1005** | 0.1005 |
| B | 0.30 | 0.50 | 0.0000 | 0.1862 | 0.0923 | **0.1869** |

For B, discovery is 0.20. Utility adds `0.35 × 0.50 × 0.80 = 0.14`. Multiplying 0.34 by `sqrt(0.30)` gives 0.1862. B wins before noise even though A still has the stronger forecast. The example demonstrates a change in ranking. Live training determines whether that improves performance.

### How the graph computes each input

#### 1. Forward support and focus

A source activated at time `t` predicts the next tick at lag `clock + 1 - t`. Lag one stays exact for adjacent composition. Each longer edge learns its mean delay and standard deviation from observations. Predictions match within half a tick plus two standard deviations of the mean, bounded to six ticks either side of the original lag. Distinct delays can form separate edges. The highest-count matching edge contributes once per source and destination.

```text
baseline = (destination_activations + 32/294) / (destination_lifetime_ticks + 32)
precision = (hits + 4 * baseline) / (trials + 4)
edge_uncertainty = 4 / (trials + 4)
error     = max(0, abs(source_activation - learned_center) / learned_center - (1 - decay ** (2 * lag_sd)))
match     = exp(-0.5 × (error / 0.03)²)
weight    = match × (1 - source_attenuation)
forecast  = sum(weight × precision) / (1 + sum(weight))
Q         = sum(weight × edge_uncertainty) / (1 + sum(weight))
```

The extra denominator unit prevents a single weakly supported link from dominating. Induced recall can add a vote of effective recall strength times precision within its learned delay range. Only observed sources within 1% timing error open measured trials. Literal forecasts wait for the full sequence.

Positive focus `f` adds `f × (1 - forecast)` when support exists. Negative focus multiplies support by `1 + f`. After scoring, the graph updates the prior once per scored tick with `0.98 × prior + 0.02 × forecast`.

#### 2. Novelty and downstream reach

```text
familiarity_gap = 1 / sqrt(1 + lifetime_activations)
uncertainty     = weighted_mean(1 / sqrt(1 + outgoing_edge_trials))
local           = 0.325 × (1 - trace) + 0.40 × familiarity_gap + 0.275 × uncertainty
direct          = (0.40 × familiarity_gap + 0.275 × uncertainty) / 0.675
mixed           = (direct + reach) / 2
N               = mixed + (1 - mixed) × realized
```

The trace decays exponentially with the activation half-life. A never-activated node has zero trace. Direct novelty omits recency because the gate already handles it. Uncertainty defaults to one without outgoing evidence.

[Reach](docs/GRAPH_DESIGN.md#reachable-novelty) looks four hops ahead. Each hop discounts a destination's local novelty plus its previous downstream estimate by `exp(-lag / 128)`. It averages the weighted arithmetic and cubic means, then multiplies by 0.8. Edge weights are precision times `1 + ln(1 + hits)`. Divide the fourth estimate by the sum of the four powers of 0.8 to obtain reach. Realized novelty is the incoming vote-weighted mean of the discovery values learned on those edges.

#### 3. Utility and backward credit

```text
relative_use(mass, count) = mass / (1 + count + mass)
path_use = sum(vote × relative_use(edge_use, edge_occurrences)) / sum(vote)
node_use = relative_use(candidate_use, candidate_activations)
U        = sqrt(0.75 × path_use + 0.25 × node_use)
```

All positive votes count in the denominator, including unused links. With no support, utility is zero. Path use reflects the current context. Node use carries a smaller share of the candidate's history as a source into other contexts. For example, a useful AppendActive control can receive some credit in a new prompt if that prompt already supports it. The graph needs no letter categories.

When an external byte arrives, the graph measures discovery before adding any edges or creating a new pair. This is the feedback signal for an observed byte. The forward-looking novelty term N above still estimates where to explore.

```text
p = sum(strict byte votes) / (1 + count(strict byte votes))
L = longest previously known literal ending at this byte, in bytes (default 1)
C = prior lag-one occurrences from the preceding byte or control to this byte (default 0)

observed_value = ((1 - p) + 1/L + 1/sqrt(1 + C)) / 3
use_credit     = (0.25 + 0.75 × observed_value) × 0.8^hop
```

Every confirmed forecast gets a hit. Only the strongest confirmed byte or literal path receives backward use credit. Its edges and source nodes receive credit for up to 16 hops, starting at hop one. Correct predictions of familiar bytes retain a credit floor.

Confirmed edges move 20% toward the observed value. For a confirmed internal transition, average the first uninterrupted run of external bytes within the next 16 graph ticks. Discount that mean by 0.8 raised to the delay before the first byte. Update once when reading is interrupted or the window closes. Repeating an equally novel byte earns no extra credit from stream length alone. Expired credit moves toward zero. **Use measures contribution to confirmed observations.** A failed submission can still lead to new bytes and earn credit. Question outcomes do not enter the fixed score.

#### 4. Recovery and inhibition

Effective activation takes the stronger of observed and induced activation, then applies attenuation. A control also retains its own impulse trace. Its firing load increases by one per use and halves every four impulse ticks.

```text
excess = max(0, load - 1)
I      = timing_inhibition + (1 - timing_inhibition) × excess / (1 + excess)
```

[Timing inhibition](docs/GRAPH_DESIGN.md#temporal-inhibition) uses active sources whose reliable majority lag predicts the control later. A prediction due now overrides that source's later evidence. Passive content has zero inhibition.

### From score to action

The optional [experimental MLP](docs/GRAPH_DESIGN.md#experimental-mlp) adjusts the fixed score before noise. With correction `d`, the adjusted score is `score × exp(d) / (1 + score × (exp(d) - 1))`. The default fixed policy skips this step.

For the streaming reader, let `s = 2 × r`. At zero exploration all policy noise is disabled.

1. **Factor variation.** Each of exploit, explore and gate independently has probability `0.03 × s` of receiving a log-uniform exponent from 1/16 to 16. The same draws apply across eligible controls. Restore the original peak after rescoring.
2. **Jitter.** Each eligible control receives uniform noise within `±0.05 × s × threshold`. The threshold is the prior mean plus three sample standard deviations, capped just below one. Ordinary jitter requires forward support while reading.
3. **Sparse spikes.** Any unblocked control can receive a pulse, even without support. Repetition increases the chance for alternatives. Ambiguous forecasts increase the pulse size.

```text
pressure = leader_share_of_focused_support × leader_activation × (1 - leader_novelty)
leader_chance = s × 0.001
other_chance  = s × (0.001 + 0.009 × pressure²)
ambiguity     = 1 - (highest_raw_forecast - second_highest_raw_forecast)
pulse         = r × (1 + ambiguity) × uniform(1, 2)
```

Pressure is zero without a supported leader. Ambiguity includes live content only while reading. Missing forecasts count as zero. Floor negative scores at zero and divide by the greater of one and the winning score.

While input remains, the strongest control competes with the strongest passive prediction. A passive win, tie with content or lack of a positive score advances the stream without activating the prediction. At the end of input only controls compete. If none has support, all unblocked controls can compete to bootstrap a choice. Each decision executes at most one control.

See the implementation in [activation_tail.py](src/world_model/activation_tail.py), [novelty.py](src/world_model/novelty.py), [activation_use.py](src/world_model/activation_use.py) and [potential.py](src/world_model/potential.py).

## Earlier encoded trainer

The following sections describe the separate neural training path. Its next-byte and composite scores belong to that experiment. See the [encoded sandbox proposal](docs/SANDBOX_ONLY.md).

## Design goals

- **Continual learning.** Incorporate new observations while preserving useful knowledge across tasks.
- **Adaptive representation.** Discover recurring patterns at different scales and measure the cost of storing them.
- **Self-directed learning.** Develop internal feedback that can guide exploration when no answer key is available.
- **Transfer.** Test whether experience in one environment improves performance in another.

## How the agent works

```mermaid
flowchart LR
    A[Observation] --> B[Graph memory]
    B -->|Active patterns| C[Transformer]
    C -->|Control token| D{Action}
    D -->|Explore or update memory| B
    D -->|Call a tool| E[Tool result]
    E --> B
    D -->|Write or compare| F[Drafts]
    F -->|Read or absorb| B
    D -->|Submit| G[Evaluation]
    F -->|Candidate answers| G
    G -. Training feedback .-> C
```

### A graph that learns its own building blocks

The graph serves as the agent’s **world model**, its internal representation of what it has observed. Nodes represent whole text tokens and recurring sequences of bytes. Connections record order, distance, frequency and recency. A pair of nodes can have multiple links with different activation thresholds, allowing the graph to represent different contexts and directions of association.

During periodic consolidation, the agent combines frequently adjacent patterns into larger units. Once it recognizes `th`, for example, it can learn to combine that unit with `e`. The same process can discover patterns that span word boundaries.

Here is how one trained model divided a sentence into seven units. Spaces inside the brackets are part of the learned patterns.

```text
the cat sat on the mat
[the ][ca][t ][sa][t on][ the][ mat]
```

The encoder selects the fewest known units that reproduce each input segment exactly. Whole tokens remain available for writing answers. The project measures both the number of symbols needed to represent an observation and the memory needed to store the resulting graph.

### Control tokens as actions

At each step, the transformer compares the current pattern of graph activity with the estimated effect of each available action. It selects a **control token**, an instruction that the environment executes. The agent can use several actions before committing to an answer.

| Control | What it does |
|---|---|
| `readActivation` | Builds a draft from strongly active nodes |
| `refine` | Filters out below-average activation and reduces the influence of weak connections |
| `absorb` | Reinforces relationships in the current draft |
| `optionState` | Saves a draft for comparison with other candidates |
| `generate` · `runPython` | Calls a text generator or a restricted Python interpreter |
| `submit` | Commits the current draft or selects among stored alternatives |

For example, suppose the agent has written `print(6 * 7)` in its draft. Choosing `runPython` activates `42` in the graph and leaves the code intact. The agent can inspect the result, revise the calculation or write an answer. This gives information from tools the same route into decision-making as other observations.

## Training and feedback

Training tasks include sequence completion, arithmetic, word relationships and program output prediction. The desktop run combines four forms of learning.

- **Graph learning** updates connections as the agent encounters patterns. Consolidation combines recurring sequences, while decay and forgetting reduce the influence of weak associations.
- **Reinforcement learning** uses Proximal Policy Optimization (PPO) to train action selection. Correct answers earn rewards, precise answers earn a bonus, and extra steps and excess output carry small costs.
- **Supervised learning** trains a separate network to rank candidate answers when a correct choice is known. The same comparison mechanism handles choices supplied by an environment and alternatives the agent writes itself.
- **Self-supervised learning** occasionally predicts the next incoming byte from the visible prefix. The revealed byte provides feedback to the same action network and its reward head. [How self-tests work](docs/ARCHITECTURE_SPEC.md#sparse-next-byte-self-tests)

Four prediction heads help the agent anticipate the consequences of an action. **Confidence** estimates the chance of a correct prediction. **Novelty** estimates unfamiliarity relative to prior experience. **Reward** forecasts the confirmed payout. **Value** estimates future reward above the historical average.

## Testing learning through exploration

The current paired test measures immediate transfer during mixed training. A copy of the trained agent answers a set of questions, explores a sandbox where it can read, write, play games and run restricted Python, then answers the same questions again. After a complete automatic session, the trainer retains the learned graph and network weights. The benchmark measures the change without supplying training labels.

In the earlier E550 study, exact hits fell from 247 to 183 over 2,200 matched attempts. The planned [sandbox-only comparison](docs/SANDBOX_ONLY.md) will test whether changes persist and whether byte feedback contributes. The comparison tracks newly correct answers, lost answers and retained knowledge. Measuring all three reveals whether gains on some questions come at the expense of others. The [evaluation report](docs/reviews/byte-model-evaluation.md) presents the observed results, scoring rules and limitations of the experiment.

See the [documentation index](docs/README.md) for the technical specifications, research background and earlier experiments.

## License

Original project materials are available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). This source-available license excludes Anthropic and the other parties defined in the license. Third-party materials retain their respective licenses.
