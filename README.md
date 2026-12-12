# Labyrinth

Labyrinth is a **continual learning** research project built with Python and PyTorch. It combines a graph that stores relationships between observations with a transformer that decides how to use that knowledge.

The central question is whether an agent can learn from its own actions, apply what it learns to new tasks and retain earlier skills.

## Project goals

- **Retain knowledge over time.** Learn from new experiences while preserving useful relationships from earlier ones.
- **Discover reusable patterns.** Learn which parts of an input belong together, from individual bytes to recurring sequences.
- **Learn from independent exploration.** Develop an internal reward signal that can guide learning when an environment provides no answer key.
- **Use resources efficiently.** Keep memory use and computation manageable as experience accumulates.

## How it works

### Graph memory

The agent represents text as whole tokens and sequences of bytes. Each observation activates nodes in a shared graph. Connections between nodes record relationships such as order, distance and frequency.

During periodic consolidation, the agent combines recurring sequences into larger units and weakens less useful connections. For example, once the graph recognizes `th`, it can learn that `th` followed by `e` forms `the`. The same process can capture patterns that span several words.

### Decision-making

A transformer compares the current state of the graph with the estimated effect of each available action. The agent can explore related concepts, compare candidate answers, revise a draft or use tools such as a text generator and a restricted Python interpreter.

Tool results activate the graph. The agent then decides whether to use that information, investigate further or submit an answer.

### Learning and evaluation

The agent learns from feedback on tasks such as sequence completion, arithmetic, word relationships and code output prediction. It also learns to predict how familiar the next state will be, how much the graph’s activity will change, what reward an action will earn and how quickly it can accumulate reward over time.

To test learning through exploration, a copy of the agent answers a set of questions, explores a sandbox using its own reward predictions, then answers the same questions again. Comparing the two sets of answers shows which problems it learned to solve and which earlier successes it lost.

## Documentation

- [Architecture](docs/ARCHITECTURE_SPEC.md) — graph memory, neural networks and training methods
- [Environments](docs/ENVIRONMENTS.md) — tasks and ways the agent interacts with them
- [Evaluation report](docs/reviews/byte-model-evaluation.md) — measured results, limitations and reproducibility
- [Documentation index](docs/README.md) — design references and research history
