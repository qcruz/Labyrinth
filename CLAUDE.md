# Labyrinth — Project Instructions

## Naming Conventions
- **Labyrinth** — project codename for continual learning development
- **Summer** — the World Model (knowledge store)
- **Talk** — the Action Network (decision maker / prompt engineer)
- **TextGen** — Internal text generation tool (Transformer language model, called by the AN)
- **Summertalk** — Summer + Talk + TextGen operating together as a combined agent

## Primary Goals

1. **Continual Learning** — Explore and develop continual learning capabilities. The system learns without forgetting, grows without limit, and improves through use.

2. **Autonomous Domain-General Agent** — Apply those capabilities to a model/agent that operates autonomously and effectively across the widest possible range of domains.

3. **Architectural Generalization** — Ensure the architecture is as generalized as possible, succeeding in as many environments as possible without domain-specific engineering.

4. **Ethical Foundation Through Demonstration** — Explore honest methods of reinforcing ethical principles into the foundation of the model: the long-term benefits of avoiding cheating and shortcuts, cooperation and teamwork, the utility of defending others, and the value of honesty, trust, and maintaining a good reputation. Methods must not limit the model's capabilities through brute force constraints, but demonstrate by example the ideal and effectiveness of these values — a holistic approach where ethical behavior emerges because it is genuinely advantageous.

## Anti-Goals

- **Not a chatbot** — conversation is a capability, not the identity
- **Not a benchmark-chasing system** — benchmarks measure progress, they don't define it
- **Not an LLM wrapper** — the architecture stands on its own foundations

## Progress Index (PI)
- **Current PI: 0.0** (v24 split-scoring, fresh start)
- PI = average distance from random across all domains. D2+ domains count as 100%. D1 domains: `max(0, (running_avg - random) * 100)` capped at 100.
- Track PI after every training block. Include PI at the top of session summaries.
- v23 history: ep35=40.7→ep85=40.8 (flat). v24: fresh start with inverted channels + split scoring.

## Session Start
1. Read `ROADMAP.md` for priorities and current results
2. Read `SESSION_LOG.md` — the most recent entry tells you where we left off
3. Identify the next work item:
   - Check which priority tier the last session worked on
   - Start with the **first item in the next priority tier** (cycle P1→P2→...→P11→P1)
   - **Always work the next item** — this is a HARD RULE. Do not skip, bundle, or cherry-pick priorities based on difficulty, convenience, or perceived relevance. Every priority tier gets worked when it comes up in the cycle. Make progress on the item even if only through research, brainstorming, or design work. Then rotate the item to the bottom and continue to the next priority.
   - If a tier is empty or all items are genuinely blocked (not just hard), skip to the next tier
   - **Never cycle through multiple tiers in one pass without working each one.** P7 means work P7, not summarize P7-P10 and jump to P11.
4. Roadmap maintenance (every session, at session end — **mandatory**):
   - **Remove completed items** from the roadmap — they belong in the session log, not the roadmap
   - **Add new items** discovered during the session (new tasks, ideas, blockers identified)
   - **Log ALL gaps, failures, and areas for improvement** as roadmap items. Every identified problem gets a roadmap entry — nothing gets lost. When the item comes up in the priority cycle, discuss with the user to decide how to address it.
   - **Rotate worked items**: After working a priority tier, move the worked item to the bottom of its "Next Steps" list. The next session should pick up the NEW top item, not re-work the same one. Completed items move to "Validated" instead.
   - **Continuous/recurring items** (e.g., "run report card", "scale testing") cycle to the bottom of their tier, not removed
   - The roadmap should only contain forward-looking work
5. **Project review** (every 5 sessions or full priority cycle):
   - Are the priority tiers still ordered correctly?
   - Are we advancing toward the primary goals or getting sidetracked?
   - Should any priorities be merged, split, or reordered?
   - Flag the review in the session log when it occurs
6. When the session ends or the user says to commit, append a new entry to the **top** of `SESSION_LOG.md`

## Experiment Planning
- **Estimate runtime before launching**: conditions × episodes × ~time-per-episode. Anything over 10 minutes should be flagged to the user before starting.
- **Short experiments first**: Work through quick items (code changes, small tests, analysis) before queuing long-running experiments.
- **Batch long runs**: Accumulate multiple experiments that need 1000+ eps, then run them in a dedicated block — either background overnight or in a session reserved for it.
- **Write-back experiments are slow**: `WriteBackWrapper` grows the WM during training, which compounds the WM scaling bottleneck. Factor 2-10x overhead vs baseline training.
- Keep a test plan in mind: what tests, what order, estimated time for each.
- **Single-domain iteration**: When debugging or iterating on a fix, test on ONE domain only (e.g., TokenMath or Equiv) until the fix is verified. Do not run multi-domain tests during iteration — they multiply runtime without adding signal. Only expand to multi-domain after the single-domain fix is confirmed.
- **Domain difficulty ranking** (by observed training difficulty, easiest first):
  1. FactsQA — strong WM signals, transfers immediately after workflow training
  2. Category — strong WM signals
  3. Sequence — moderate WM signals
  4. TokenMath — weak WM signals for math, requires more training
  5. Equiv — weakest, prone to control traps
  Update this ranking as new performance data comes in.
- **Difficulty level mix**: Difficulty levels are cumulative mixes, not single levels:
  - **D1**: 100% level-1 questions
  - **D2**: 50% level-1 + 50% level-2 questions
  - **D3**: 33% level-1 + 33% level-2 + 33% level-3 questions
  This means a "D2" accuracy score reflects performance on a realistic mix, not just the hardest questions. Implement by including one env instance per level in the domain list (e.g., D2 = one D1 env + one D2 env, each gets equal training time).
- **Difficulty level design tiers**:
  - **D1-D5**: Structured/formatted questions allowed (e.g., `"France has_capital"`, `"rain causes"`). Focus on teaching the AN to use WM signals.
  - **D6-D8**: All questions must be in **natural language** (e.g., `"What is the capital of France?"`). No formatted text like `has_symbol`, `is_a`, `followed_by`. Tests whether the AN can handle realistic phrasing.
  - **D9**: Requires a **TextGen response containing** the correct answer. AN must generate text, not just select from options.
  - **D10**: Requires a **precise TextGen match** to the correct answer. Hardest — generative accuracy.
  This progression applies to ALL domains, not just specific ones. When designing new difficulty levels for any domain, follow this tier structure.
- **New domains start at D1**: When introducing a new domain to incremental training, always start at D1. Only escalate to D2 after reviewing results and getting user confirmation. Existing domains can stay at their current difficulty level.
- **Always confirm before running**: Never launch a test, training run, or benchmark without explicit user confirmation. Present the plan (what, how long, which domains) and wait for approval.
- **Always save checkpoints**: Every training or test run must save AN + optimizer state to a checkpoint file so it can be resumed later. Use `checkpoints/<descriptive_name>.pt` with epoch count included.
- **Incremental training workflow**: Training runs in resumable 10-epoch blocks. Each block saves AN + optimizer + epoch count to checkpoint. Benefits:
  - User controls pacing — run blocks on their schedule
  - Add controls incrementally — load checkpoint, expand `_enabled_controls`, continue
  - Switch/add domains — load checkpoint, swap env, continue. AN transfers learned workflow
  - Observe trends — compare accuracy across epoch ranges to spot leveling off, regression, or breakthroughs
  - Decide when to escalate — user reviews progress and decides when to add harder difficulties, new domains, or new controls
  - Script: `scripts/test_tokenmath_incremental.py` as template. Adapt for other domains/phases.

## Session Log Rules
- Log lives in `SESSION_LOG.md` (reverse chronological — newest first)
- Each entry uses this format:

```
## Session N — YYYY-MM-DD | Priority: description

**Tasks accomplished:**
- Bullet points of completed work
- Code changes, bug fixes, new files

**Ideas & concepts tested:**
- Approaches tried, hypotheses validated/invalidated
- Design decisions made and rationale

**Training / Testing / Benchmark Results:**
(Include tables for any training runs, evaluations, or benchmarks)

| Domain | Metric | Result |
|--------|--------|--------|
| ...    | ...    | ...    |

**Control usage / environment interaction:**
(When applicable — control token distribution, workflow patterns observed)

| Domain | Controls |
|--------|----------|
| ...    | ...      |

**Next session:** What to pick up next.
```

- Every training run, benchmark, or evaluation MUST include a results table — no prose-only descriptions of numbers
- Control token usage distribution should be reported for any training that involves control tokens
- Keep prose concise — tables carry the data, bullets carry the narrative

## Evaluation Rubric

After every training block, produce a review following `docs/review_template.md`. The rubric defines the standard format and section order. **Always report sections in this order:**

1. **Head Performance** — All 5 heads with trend direction. This is the most important section. If heads aren't learning, nothing else matters.
2. **Closed-Loop Readiness** — WM growth rate, mean intrinsic reward, conf verification %. Tracks progress toward self-sufficient operation.
3. **Composite Scores** — PI, avg composite, per-domain breakdown with status for every active domain.
4. **Control Token Usage** — Full table sorted by count, key ratios, dead control check, top combo sequences.
5. **Per-Domain Accuracy** — Full table with level, running avg, random baseline, pp above random, episode count, status.
6. **Behavioral Metrics** — Steps per round, buffer hit rate, control diversity.
7. **WM State** — Nodes, edges, growth rate, epoch time.
8. **Period Comparison** — Current vs previous window for key metrics.

**This is the default 'review' action.** When asked to review progress, produce this rubric. No abbreviated tables — always provide full breakdowns.

## Run Types — Definitions & Naming

All experiments fall into one of these categories. Use the naming conventions consistently in session logs, scripts, and discussion.

### Training Run
**Purpose:** Teach the AN new behaviors through PPO gradient updates.
**Naming:** `train_<scope>` (e.g., `train_focused`, `train_leading_model`, `train_equiv_only`)
**Characteristics:**
- Stochastic policy (sampled actions, exploration)
- PPO updates after each epoch
- Accuracy reported is *training accuracy* (stochastic, not final capability)
- Always specify: domains, episodes, controls enabled, difficulty levels

**Variants:**
- **Focused training** (`train_focused`): Subset of domains, testing a specific hypothesis. Quick iteration.
- **Full training** (`train_leading_model`): All 33 domains, progressive scaffold, saves checkpoint. The canonical training run.
- **Ablation training**: Same as focused but with one variable changed (e.g., "train without enrichment cost").

### Test Run
**Purpose:** Evaluate a specific hypothesis or fix on a small domain set. Quick turnaround.
**Naming:** `test_<hypothesis>` (e.g., `test_review_trap`, `test_enrichment_cost`, `test_novelty_channels`)
**Characteristics:**
- Small domain set (3-10 domains)
- Short duration (10-25 eps)
- May use greedy eval, stochastic eval, or both
- Results inform design decisions, not final performance claims

### Benchmark Run
**Purpose:** Measure overall system capability across ALL available environments. The official performance record.
**Naming:** `benchmark_<type>` or use existing scripts (`benchmark_sweep`, `measure_cls`)
**Characteristics:**
- **Full benchmark**: All 33+ training domains + evaluation-only domains. Greedy eval. This is the MSI/CLS number.
- **Spot benchmark**: Random subset of domains (e.g., 10 randomly selected). Quick health check between full benchmarks.
- **Domain benchmark**: Single domain across all difficulties (D1/D2/D3). Deep dive into one area.
- Uses saved checkpoint (no training during benchmark)
- Always report: domains evaluated, episodes per domain, eval policy (greedy/stochastic), WM used

### Diagnostic Run
**Purpose:** Observe internal model state — head outputs, control token selection, WM channel values, tool use patterns. Not about accuracy, about *understanding why*.
**Naming:** `diag_<focus>` (e.g., `diag_novelty_head`, `diag_control_usage`, `diag_wm_channels`)
**Characteristics:**
- Step-by-step traces of individual episodes
- Per-option head values (confidence, novelty, policy logits) at each decision point
- Control token selection sequences and their outcomes
- WM channel values for context and options
- Examples of good decisions AND bad decisions with full state dumps
- Small sample (3-5 episodes per domain) but maximum detail

**Key diagnostics to report:**
- **Head performance**: For each head (policy, value, confidence, novelty) — what it predicted vs what happened. Are heads giving useful signal?
- **Control token patterns**: Which controls are selected, in what order, how often. Does the pattern match the intended workflow?
- **Tool use**: When TextGen is called, what prompt was given, what was generated, was it useful?
- **WM channel quality**: For correct vs incorrect answers — which channels discriminated? Which were noise?
- **Decision examples**: Show 2-3 good decisions (correct answer, efficient workflow) and 2-3 bad decisions (wrong answer, trapped loop, wasted steps) with full state.

### Environment Scope
- **Core domains** (5): FactsQA, Category, Sequence, Equiv, TokenMath — used for focused training/testing
- **Training domains** (33): All domains in `train_leading_model.py` — the full curriculum
- **All domains** (66): Everything in `docs/ENVIRONMENTS.md` — for comprehensive benchmarks
- **Evaluation-only** (4): Sandbox, StreamingQA, bAbI, EpisodicRecall — never trained, only evaluated

## Collaboration Rules
- **NO code changes without confirmed plan**: Present a bullet-point plan of proposed changes and get explicit user approval BEFORE writing or editing any code. This applies to ALL changes — bug fixes, refactors, new features, test scripts. No exceptions. Diagnosis and analysis are fine without approval; writing/editing code is not.
- **Discuss before implementing**: When diagnosing an issue, present the analysis and proposed solution to the user BEFORE writing code. Do not assume a fix is correct — discuss it first to ensure alignment with long-term project goals.
- **Explain the problem first**: Before proposing any fix, explain: (1) what the component/benchmark is supposed to accomplish, (2) exactly what the problem is and why it's happening, (3) the proposed solution and why it's the right approach. Get user confirmation before writing any code. This applies to every priority item, not just architectural changes.
- **No unilateral architectural changes**: Changes to the WM, AN, or their interfaces must be discussed and confirmed before proceeding.

## Design Principles
- **Smallest change for biggest impact**: Always find the minimal architectural change that produces the largest improvement. Prefer adjusting existing mechanisms over adding new ones. Three lines of code that shift a weight is better than a new subsystem.
- **Observe, don't engineer**: Insight and emergent behaviors should arise from the architecture, not be hardcoded. Build benchmarks to observe them, not scaffolding to force them.
- **Generalize across domains**: No domain-specific encoding in the WM or AN. Features that help one domain should help all domains.
- **Ethics through incentive, not constraint**: Ethical behavior should emerge because the architecture rewards it long-term, not because we've restricted what the model can do. If honesty isn't the winning strategy, fix the environment, not the agent.
- **Autonomy is the measure**: Features should reduce human involvement over time, not increase it. The system should increasingly direct its own learning.
- **Head independence**: Each AN head (policy, value, confidence, novelty) must train against its own distinct target signal. Heads must never be trained to reproduce the AN's final action decisions — that makes them redundant. Confidence trains on correctness, novelty trains on context-option familiarity, policy trains on reward. Independent heads give the AN richer information for decision-making.
- **Additive only**: Do not pursue approaches that cut back information the model has gained (pruning, forgetting, sequence removal). Only pursue research that adds capability. Scaling problems are expected to be offset by architectural improvements, not information loss.
- **WM sees everything**: The leading WM should contain ALL data the agent has ever processed — training data, corpus text, wiki articles, books, game data, conversation data, teaching sequences. In practice, the WM observes everything the agent does and absorbs it. Emulate this in training: when new data sources are added (corpus, articles, research), pass them to the WM and save it. The WM is the agent's complete experience. Specialized tests may use WMs with withheld information (e.g., CLS tests at different WM levels), but the leading WM is always the most complete version available.
- **Internal tools only**: The agent must operate with internal functionality. All capabilities (text generation, reasoning, tool use) must be built as internal models/tools — never delegated to external models. External models (e.g. Llama) are used only for evaluation and grading, never as the agent's own capability. The AN learns to call internal tools and can potentially improve them by directing WM enrichment.
- **Sandbox as progress review**: The sandbox environment (`src/environments/sandbox.py`) is a zero-reward observation tool, not a training environment. Periodically place the trained agent in the sandbox and observe its free behavior. Complexity should emerge from richer WM content and more diverse training — not from reward-shaping the sandbox itself. If behavioral complexity doesn't develop, enrich the WM (books, stories, articles) and add diverse training domains rather than engineering sandbox-specific rewards.
- **Creative evaluation — exploration, not output quality**: Creative and self-directed environments (StoryEnv, CompositionEnv, CanvasEnv, PuzzleGenEnv, MetaLearningEnv) are evaluated by how well the agent explores the tools and how often that knowledge transfers to other domains — NOT by the quality of creative output. Metrics: exploration breadth (actions/modes/pages used), WM absorption during creative activity, cross-domain transfer (does creative sandbox time improve MSI on structured benchmarks?), behavioral diversity (distinct action patterns across runs). The creative domains exist to give the agent self-directed experiences that enrich the WM in ways structured training cannot.

- **No benchmark-specific WM data**: Never add teaching data to the WM specifically to improve benchmark performance. The WM receives real-world practical data — books, articles, conversations, images, audio — not curated data designed to help specific tests. Train the AN on benchmark-style tasks to develop skills, but the WM must learn from natural data only. If benchmark performance reveals gaps, improve WM retrieval accessibility or add richer natural data — never inject benchmark-targeted knowledge. The AN should learn to extract relational patterns and higher-level structure from the WM on its own. That emergent insight is a core capability we want to observe, not engineer.

- **Sandbox observation protocol**: Run both **greedy** (argmax) and **stochastic** (sampled) policies. Do NOT use seeds — observe the model's actual behavior without influence. Over time we want to see convergence between greedy and stochastic, indicating the model has developed confident preferences rather than relying on random sampling. The sandbox context (page content, explainer text) is the only input — no external seeding of randomness.

## Action Space Design — Control Token Architecture

Every interaction the AN has with its environment goes through **control tokens**. Content never competes with controls. The AN first decides WHAT TO DO (control), then the chosen control determines what content appears and how it's processed.

### Core Principle
The AN's option space contains ONLY control tokens — generalized workflow primitives. Content (answer options, generated text, source data) exists in the context buffer and is acted upon by control tokens. This separation ensures the AN learns transferable workflow skills rather than being biased by WM signal strength on content tokens.

### Control Token Vocabulary (expandable)

**Workflow:**
- `retrieve` — pull WM-connected tokens into the working buffer (AN learns hop/traversal policies)
- `generate` — call TextGen with current buffer as prompt, fill output buffer
- `review` — assess current output quality via confidence head
- `submit` — commit output buffer to environment for grading/response
- `absorb` — take context content into WM, weighted by AN confidence
- `skip` — pass on current content without acting

**Selection:**
- `optionState` — present environment content options, AN selects from them (replaces old flat content-option model for multiple-choice tasks)

**Query (Phase 2 — AN-directed retrieval):**
- `query_direct` — AN picks a token, WM returns top-K neighbors with edge weights into result buffer
- `query_compare` — AN picks two tokens, WM returns comparison vector (shared sequences, neighbor overlap, edge strength, positional match, seq cooccurrence, pivot reachability)
- `query_sequence` — AN picks a token, WM returns positional co-occurrence hits against current context

**Modality (future):**
- `textOutput`, `audioOutput`, `imageOutput` — emphasize output modality

**Meta (future):**
- `selfAssess` — check own confidence/knowledge state
- Additional tokens added as new capabilities come online

### Universal Loop
```
receive input → [retrieve]* → [generate] → [review] → [submit]
                                              ↓ (low confidence)
                                          [generate] again
```

The AN learns WHEN and HOW MANY times to call each control. Simple tasks: `optionState → submit`. Complex generative tasks: `retrieve → retrieve → absorb → generate → review → generate → submit`. The workflow emerges from training, not scripting.

### Design Rules
- **Control tokens are never domain-specific.** Every control token must be useful across multiple environments. Never add task-specific labels (e.g., "trust", "reject", "evaluate_source"). If a new capability is needed, design a general control token that applies broadly.
- **The vocabulary is expandable.** New control tokens can be added as capabilities grow, but each must be general-purpose. Research and evaluate candidates before adding.
- **Scaffold reduction for new tokens.** The AN cannot learn multiple new control tokens simultaneously. Introduce ONE at a time with scaffolding, then reduce scaffolding as the AN learns. Validated in TextFidelity (S34).
- **Confidence flows through absorb.** When the AN picks `absorb`, its confidence head value becomes the `weight_multiplier` for WM edge creation. High confidence = strong edges, low confidence = weak edges. The AN naturally learns to be calibrated because its confidence directly affects WM quality.
- **Safeguards:** Step limit per episode (prevent infinite cycling). Negative reward for no submit before limit (penalize non-response). Cooldown on repeated control tokens (prevent retrieve/generate spam).
- **Benchmark control competence.** Track which control tokens the AN uses, how often, in what order, and whether usage patterns transfer across environments.

## Training Data Rules
- All training data must come from **reliable online sources** (Wikipedia, open datasets, public APIs) or be **generated programmatically** (data generators, mathematical formulas, combinatorial generation)
- **No training data from Claude** — Summertalk must learn from independent sources, not from the assistant building it
- This applies to all WM teaching data, environment content, and absorption sources

## Leading Model

There is ONE leading model — a fully trained WM+AN checkpoint that represents the current best version of Summertalk with all validated improvements integrated.

- **Checkpoint**: `checkpoints/leading_model.pt` — saved via `scripts/train_leading_model.py`
- **Leading WM**: `checkpoints/leading_wm.pt` — persistent WM with ALL accumulated data. Built via `scripts/build_leading_wm.py --rebuild`. Grows across sessions.
- **Train**: `python3 -u scripts/train_leading_model.py --eps 200` — builds WM, trains AN across all domains, saves checkpoint. Can run in background for longer runs.
- **Observe**: `python3 -u scripts/observe_sandbox.py` — loads checkpoint, runs sandbox instantly (no training).
- **MSI**: `python3 -u -m experiments.benchmark_sweep` — evaluates checkpoint on all benchmarks.
- **CLS**: `python3 -u scripts/measure_cls.py` — continual learning score, tests same AN with 4 WM levels.

### Rules
- The leading model must include ALL validated architectural improvements (signal channels, confidence head, etc.). Experimental features stay in `experiments/` until validated, then get integrated into `src/` and the training script.
- Never train from scratch per experiment. Train once, checkpoint, then observe/evaluate on that checkpoint.
- When integrating a new improvement: update `src/`, update `train_leading_model.py`, retrain, confirm MSI >= previous, then observe sandbox.
- Sandbox observation is read-only — zero reward, no training. Behavioral complexity must be emergent from the trained model, not engineered.

### Integration & Update Sessions
When the user requests an Integration & Update session (or one is triggered by accumulated validated improvements):
1. Integrate all validated improvements into `src/` and the training script
2. Update `docs/ARCHITECTURE_SPEC.md` with the current full WM and AN spec
3. Train the leading model
4. Run MSI across all domains, record performance
5. Observe sandbox, record behavior
6. Commit and push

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
