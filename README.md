# Summertalk

[![License MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**26 December 2026** · [Session 118](SESSION_LOG.md) · [Architecture](docs/ARCHITECTURE_SPEC.md) · [Graph mechanics](docs/GRAPH_DESIGN.md)

**Summertalk** is a continual learning experiment. **Labyrinth** provides its environments and dashboard. The current experiment asks whether the same graph can compress a stream of bytes and learn which actions bring useful new observations.

## Graph only

Open **Graph only** in the dashboard. Training presents questions of increasing difficulty. Sandbox pages describe the commands available at each step. Both environments use the same graph to choose bytes and controls. The graph can recognize a sequence involving several controls, but each control still has to win its own decision.

For example, after a write the graph observes a nonempty buffer. A recurring association between the prompt, the write and the buffer state can increase the potential of submit. Only the environment can say whether the submitted bytes solved the question.

- **Questions passed** includes repeat successes. **Unique passed** counts distinct question IDs. Tier progress tracks the frontier, which can differ from the question under review.
- **Random choice** measures how often adding exploration noise changes the winning action. Some controls also sample internally.
- **Graph records** shows which kinds of nodes activate and how often their links predict later activations. Compare these with success on fresh questions and valid sandbox commands.

The next milestone is to demonstrate that learned connections improve navigation on unfamiliar sandbox pages. Repeatedly predicting the same page could also improve graph accuracy. [Session 118](SESSION_LOG.md) describes how to distinguish these outcomes.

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
