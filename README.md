# Labyrinth

**A continual learning agent that builds a graph of its experience and learns how to use it.**

Labyrinth studies a practical question in machine learning. Can an agent improve at a task by exploring on its own, while retaining what it already knows?

The agent learns in two ways. It records relationships between observations in a persistent graph. It also trains a neural network to decide which relationships to explore, when to use a tool and what to submit as an answer. This separation makes it possible to measure changes in memory, decision-making and task performance independently.

In a 30-epoch text experiment, the agent learned to represent recurring text with fewer symbols. Its rate of matching recorded answers during training rose from **0.94% to 3.44%** across the first and last ten epochs. The first paired before-and-after test found **no improvement from independent exploration**. The agent answered five questions correctly before the session and two afterward.

[Architecture](#how-the-agent-works) · [Examples](#examples-of-training-data) · [Results](#measured-performance) · [Evaluation notes](docs/reviews/byte-model-evaluation.md)

## How the agent works

```mermaid
flowchart LR
    A[Question or observation] --> B[Graph memory]
    B -->|Current state and possible actions| C[Decision network]
    C --> D{Action}
    D -->|Explore relationships| B
    D -->|Use a tool| E[Tool result]
    E --> B
    D -->|Write or revise| F[Answer draft]
    F -->|Continue reasoning| B
    F -->|Submit| G[Evaluation]
    G -. Learning signal .-> C
```

### Memory that learns recurring patterns

The graph represents individual bytes, whole words and recurring groups of bytes as nodes. Connections record how often two patterns occur together, their relative distance and how recently they appeared. Separate links in each direction let the system distinguish what tends to come before a pattern from what follows it.

The text encoder begins with 256 possible byte values. As it reads, it counts consecutive pairs in order. During periodic consolidation, sufficiently frequent pairs become reusable units. Those units can then combine into longer patterns. The agent selects the fewest known units that reproduce each input segment exactly.

For example, the model saved after 25 epochs divided the following sentence into seven units. Spaces inside the brackets belong to the learned patterns.

```text
Input       the cat sat on the mat
Encoding    [the ][ca][t ][sa][t on][ the][ mat]
```

The sentence takes 22 bytes in UTF-8. Its seven units illustrate how patterns can cross word boundaries. The graph also retains whole words so the agent can recover readable text. Storing these additional patterns and their connections consumes memory.

### Decisions and feedback

An observation activates the corresponding nodes and some of their neighbors. The system summarizes that activity and estimates how the pattern would change under each available action. A transformer, a neural network that compares related inputs, uses those summaries to choose an action.

The agent can follow connections, compare up to seven alternatives, edit an answer or call a tool. A restricted Python interpreter and a text generator can return information through the graph. The agent must choose to read that information into its answer. Calling a tool alone earns no credit.

Four predictions help the agent learn from each decision.

| Prediction | Question it answers |
|---|---|
| Confidence | Will the next state be more familiar? |
| Novelty | How much will the pattern of activity change? |
| Immediate reward | What feedback will this action earn? |
| Long-term value | At what rate will the agent earn reward over the next 64 and 256 actions? |

During ordinary training, the agent learns from the outcomes of its actions. A correct answer earns a reward, with a larger bonus for precision. Extra actions and excess output carry small costs. During independent exploration, the agent uses its own reward predictions to guide learning.

## Examples of training data

These examples come from the question database. The right column contains the expected answer, which the agent does not see in the prompt.

| Task | Input | Expected answer |
|---|---|---|
| Sequence completion | `a b c` | `d` |
| Word meaning | `synonym of happy` | `joyful` |
| Relational analogy | `France has_capital Paris :: Germany has_capital` | `Berlin` |
| Arithmetic | `what is 75 percent of 80` | `60` |
| Multiword response | `write 23 + 24 in English words without and or punctuation =` | `forty seven` |
| Program output | `Python >>> print ( 1 + 3 ) Output:` | `4` |

The evaluator accepts the expected words in order as a contiguous phrase, ignoring case. For example, both `Berlin` and `the capital is Berlin` contain the target. Only `Berlin` receives an exact match. Reporting both measures distinguishes locating an answer from producing it precisely.

## Measured performance

### Learning during training

The December 2026 experiment used 1,600 answer attempts per ten-epoch interval. Each epoch comprised 160 attempts. Questions were sampled from the training database and could recur.

| Training epochs | Target present in output | Exact answers | Input bytes per selected unit | Graph connections at interval end |
|---|---:|---:|---:|---:|
| 1–10 | 15 / 1,600 · 0.94% | 0 | 1.00 | 9,914 |
| 11–20 | 38 / 1,600 · 2.38% | 0 | 1.95 | 99,336 |
| 21–30 | 55 / 1,600 · 3.44% | 1 | 2.91 | 233,289 |

The model reused longer patterns, but its graph grew substantially. Across 4,800 attempts, 108 outputs contained the recorded target and only one matched it exactly. These figures measure training behavior. The task mix varied, and an [audit of arithmetic labels](docs/reviews/byte-model-evaluation.md#arithmetic-label-audit) identified errors in a subset of the recorded answers. The labels were corrected after this measurement window.

### Learning through independent exploration

Every 25 epochs, a copy of the agent answers 100 randomly selected questions. It then explores an environment where it can read, write, play games and run restricted Python. After learning from that experience, it answers the same questions in the same order. The evaluation answers are withheld throughout the learning session.

| First paired test · Epoch 25 | Result |
|---|---:|
| Correct before exploration | 5 / 100 |
| Correct after 320 actions and five learning updates | 2 / 100 |
| Previously correct answers retained | 2 of 5 |
| Newly correct answers | 0 |
| Change in accuracy | **−3 percentage points** |

The agent lost three previously correct answers. A single session cannot establish a reliable effect across tasks or training runs.

## Technical references

The implementation uses Python and PyTorch. The decision network learns through reinforcement learning using proximal policy optimization. A separate network learns to rank candidate answers from labeled examples.

- [Architecture specification](docs/ARCHITECTURE_SPEC.md) — graph structure, input representation, network design and learning objectives
- [Evaluation notes and measurements](docs/reviews/byte-model-evaluation.md) — data sources, calculations, limitations and reproducibility
- [Environment catalog](docs/ENVIRONMENTS.md) — task formats and interactions
- [Documentation index](docs/README.md) — research background and historical experiments

The reported experiment used a local version of the byte-processing code, training data and saved model. The public repository does not contain all artifacts required to reproduce these results.
