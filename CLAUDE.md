# Labyrinth — Project Instructions

## Session Start
1. Read `ROADMAP.md` for priorities and current results
2. Read `SESSION_LOG.md` — the most recent entry tells you where we left off
3. Identify the next work item:
   - Check which priority tier the last session worked on
   - Start with the **first item in the next priority tier** (cycle P1→P2→...→P6→P1)
   - If a tier is empty or all items are blocked, skip to the next tier
4. Roadmap maintenance (every session):
   - **Remove completed items** from the roadmap — they belong in the session log, not the roadmap
   - **Add new items** discovered during the session (new tasks, ideas, blockers identified)
   - **Continuous/recurring items** (e.g., "run report card", "scale testing") cycle to the bottom of their tier, not removed
   - The roadmap should only contain forward-looking work
5. When the session ends or the user says to commit, append a new entry to the **top** of `SESSION_LOG.md`

## Session Log Rules
- Log lives in `SESSION_LOG.md` (reverse chronological — newest first)
- Each entry: date, priority tier worked on, 2-4 bullet points of what was accomplished
- Include key metrics/results if experiments were run
- Note what the next session should pick up

## Collaboration Rules
- **Discuss before implementing**: When diagnosing an issue, present the analysis and proposed solution to the user BEFORE writing code. Do not assume a fix is correct — discuss it first to ensure alignment with long-term project goals.
- **No unilateral architectural changes**: Changes to the WM, AN, or their interfaces must be discussed and confirmed before proceeding.

## Design Principles
- **Smallest change for biggest impact**: Always find the minimal architectural change that produces the largest improvement. Prefer adjusting existing mechanisms over adding new ones. Three lines of code that shift a weight is better than a new subsystem.
- **Observe, don't engineer**: Insight and emergent behaviors should arise from the architecture, not be hardcoded. Build benchmarks to observe them, not scaffolding to force them.
- **Generalize across domains**: No domain-specific encoding in the WM or AN. Features that help one domain should help all domains.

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
