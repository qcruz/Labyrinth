# Continual Learner — Project Instructions

## Session Start
1. Read ROADMAP.md to see current phase and next tasks
2. Pick up from the first unchecked item in the current phase

## Architecture Rules
- The world model exposes a FIXED-FORMAT tensor interface to the action network
- The world model's internal structure can evolve, but its output shape cannot change mid-phase
- All environments must implement a common `Environment` base class
- Training loops must log both world model metrics and action network metrics

## Code Style
- Python 3.11+, type hints on public functions
- PyTorch for all neural net code
- Keep files focused — one class per file where practical
- Tests in `tests/` mirroring `src/` structure

## Stack
- PyTorch (neural nets)
- Pygame (visual environments)
- Matplotlib (metrics/plotting)
- NumPy (world model internals)
- No external RL libraries (Stable Baselines, RLlib, etc.)

## Project Structure
```
src/
  world_model/    — world model components (concept registry, relation graph, memory)
  neural_net/     — action network architectures
  environments/   — training environments (racetrack, math, etc.)
  training/       — training loops, loggers, evaluation
  utils/          — shared utilities
configs/          — hyperparameter configs (YAML)
docs/             — architecture notes and experiment logs
notebooks/        — Jupyter notebooks for analysis
checkpoints/      — saved model states (gitignored)
```
