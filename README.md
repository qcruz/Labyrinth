# Labyrinth · Continual Learner

Can an agent improve through its own experience and still remember what it knew before? Labyrinth tests that question with a graph that learns from observations and a transformer that chooses how to explore, reason and answer. The agent is called **Summertalk**.

The primary test is **sandbox transfer**. Every 25 training epochs, the system draws 100 active TextProd questions, scores a model copy, lets it learn in the sandbox and scores the same questions again. The difference in accuracy measures the immediate effect of that session. The live trainer keeps its own weights.

## Current experiment · December 2026

The desktop run combines whole text tokens and learned UTF-8 chunks in one world model. A byte shutter selects the fewest known chunks that cover each input frame exactly. Sleepstate promotes recurring ordered pairs into larger chunks. The node ceiling is off so we can observe how quickly the graph grows under ordinary decay and forgetting.

At epoch 25 the graph held **2,773 learned chunks**. It could read `the cat sat on the mat` as seven symbols. In the first paired sandbox session, correct answers fell from **5 to 2 out of 100**. The model retained two answers, lost three and gained none. Chunk reuse is working. Improvement from self-directed learning remains an open goal. See the [session evidence](SESSION_LOG.md) and [review protocol](docs/review_template.md#matched-sandbox-comparison).

**Repository scope.** These documents describe the active desktop implementation. The experimental shutter, recent training changes, private datasets and checkpoints are still local. A checkout of this branch alone cannot reproduce the byte run. The [architecture specification](docs/ARCHITECTURE_SPEC.md) identifies the implementation paths and the checkpoint marker.

## How a step works

1. **Summer**, the world model, activates prompt tokens and recent chunks. It summarizes the current graph and simulates each available action.
2. **Talk**, the action network, chooses a control. Confidence and novelty forecast how the state will change. Reward estimates the immediate outcome. Value estimates the longer-term rate of reward per action.
3. The control changes activation, edits a draft, saves an option, calls a tool or submits an answer. TextGen and restricted Python return results through activation. The model must read or write the result to include it in an answer.
4. Training compares forecasts with observed outcomes. In the online sandbox, predicted rewards drive local learning. The paired test checks whether the resulting changes help.

## Run and review

Use a Python environment with PyTorch and the dependencies in [requirements.txt](requirements.txt). The training workflow uses POSIX file locks. From the configured desktop project root, run the dashboard and the read-only review in separate terminals.

```sh
python3 dashboard/serve.py
```

Open [the local dashboard](http://localhost:8080). **Start Train** resumes the active checkpoint. **New Checkpoint** archives the current run and resets learned state. The desktop byte experiment uses a separate reset option described in [checkpoint management](docs/ARCHITECTURE_SPEC.md#checkpoint-management). Database statistics are managed independently.

```sh
python3 scripts/review_progress.py
```

| Dashboard location | What to inspect |
|---|---|
| Overview → Sandbox transfer | Expand for before and after scores, gains, losses, retention and updates across runs |
| Overview → History | Compare bytes per symbol, node turnover, new nodes per million input bytes, graph size and epoch time |
| Run controls → Node ceiling | Beside Corpus Feed. Off preserves ordinary forgetting. A chosen limit applies at sleepstate |
| Sandbox | Inspect a session trace and its matched comparison when available |

## Project guide

- [Roadmap](ROADMAP.md) and [milestones](MILESTONES.md) explain the next decisions and success criteria.
- [Architecture](docs/ARCHITECTURE_SPEC.md), [controls](docs/CONTROL_TOKENS.md) and [environments](docs/ENVIRONMENTS.md) describe the running system.
- [Project principles](CLAUDE.md#primary-goals), [original design notes](docs/research/user_design_notes_2026-10-27.md) and [documentation index](docs/README.md) explain the design history.
- [Session log](SESSION_LOG.md), [historical results](docs/archive/README-v43-results.md) and [benchmark tracker](experiments/BENCHMARK_TRACKER.md) preserve earlier runs and evaluation methods.
