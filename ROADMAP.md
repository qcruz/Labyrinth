# Continual Learner — Roadmap

A dual-architecture system for continual learning: a **World Model** that accumulates and compresses knowledge, and an **Action Network** trained to use it.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   WORLD MODEL                       │
│  ┌───────────┐ ┌──────────┐ ┌────────────────────┐ │
│  │ Concept   │ │ Relation │ │ State Memory       │ │
│  │ Registry  │ │ Graph    │ │ (episodic/working) │ │
│  └───────────┘ └──────────┘ └────────────────────┘ │
│  ┌───────────┐ ┌──────────┐ ┌────────────────────┐ │
│  │ Verbal    │ │ Spatial  │ │ Temporal           │ │
│  │ Context   │ │ Map      │ │ Sequence Buffer    │ │
│  └───────────┘ └──────────┘ └────────────────────┘ │
│                                                     │
│  Fixed-format tensor interface (Action Net reads)   │
└──────────────────────┬──────────────────────────────┘
                       │ observation + world state
                       ▼
┌─────────────────────────────────────────────────────┐
│                  ACTION NETWORK                     │
│  Inputs: world model snapshot (fixed tensor format) │
│  Outputs: action logits for current environment     │
│  Training: backprop + evolutionary variations       │
└─────────────────────────────────────────────────────┘
```

**Key Design Constraint:** The world model's *interface* to the action network is fixed-format tensors, even as the internal knowledge grows. This lets the action network train on a stable input shape while the world model evolves underneath.

---

## Phases

### Phase 1 — Foundation (current)
- [x] Project structure and roadmap
- [ ] World model v0: fixed-size state tensor with concept slots, relation matrix, working memory
- [ ] Action network v0: small MLP that reads world model tensor → outputs actions
- [ ] Environment v0: **2D racetrack** — cars navigate a simple oval, observations are raycasts
- [ ] Training loop: run episodes, update world model with observations, backprop action net
- [ ] Visualization: pygame or matplotlib render of car on track + world model heatmap
- [ ] Baseline metrics: lap time, crash rate, world model utilization

### Phase 2 — Multi-Task & Compression
- [ ] Environment v1: **Number math game** — agent sees digit sequences, must output answers
- [ ] Environment v2: **Obstacle avoidance** — 2D agent dodging moving obstacles
- [ ] World model v1: add concept consolidation (merge similar concepts, compress stale ones)
- [ ] Cross-task transfer: train on racetrack, then math, measure if world model helps
- [ ] World model metrics: compression ratio, retrieval accuracy, concept drift

### Phase 3 — Richer Modalities
- [ ] Environment v3: **Word game** — Wordle-style or anagram challenges
- [ ] Multi-modal ingestion: text encoder + visual encoder feeding into world model
- [ ] Relation graph: explicit edges between concepts (causal, spatial, temporal)
- [ ] Action net v1: attention mechanism over world model concept slots

### Phase 4 — Complex Worlds
- [ ] Environment v4: **Grid world RPG** — agent explores, collects items, solves puzzles
- [ ] World model v2: hierarchical memory (short-term → long-term consolidation)
- [ ] Episodic replay: world model replays past experiences for offline learning
- [ ] Scaling experiments: how does performance change with world model capacity?

### Phase 5 — Toward Realistic Simulation
- [ ] 3D environments (simple physics, Pybullet or custom)
- [ ] Continuous action spaces
- [ ] Multi-agent scenarios
- [ ] World model v3: predictive capabilities (predict next state from action)

---

## Success Metrics (Two Fronts)

### World Model Quality
- **Compression:** bits used per concept over time (should decrease as knowledge consolidates)
- **Coverage:** fraction of environment dynamics captured
- **Transfer:** does pre-populated world model improve new-task learning speed?

### Action Network Performance
- **Task reward:** standard RL metrics per environment
- **Learning speed:** episodes to threshold performance (should decrease with richer world model)
- **Robustness:** performance when environment parameters shift

---

## Technical Decisions
- **Language:** Python 3.11+
- **ML framework:** PyTorch
- **Visualization:** Pygame for interactive environments, Matplotlib for metrics
- **No external RL libraries** — we build from scratch to control the architecture
- **Local only** — no cloud training, designed for laptop-scale experiments
