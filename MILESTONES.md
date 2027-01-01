# Summertalk — Milestones

## Graph-only milestones · Session 126

The [v3 optimizer](docs/GRAPH_DESIGN.md#experimental-mlp) and [standalone comparison](README.md#quick-start) are available for testing. A completed optimizer update alone does not establish transfer.

**Next milestone — demonstrate transfer of a relationship across byte identities.** The [roadmap](ROADMAP.md) specifies the first comparison. All five milestones remain open. Use the [review checklist](docs/review_template.md) to record contrary examples as well as successes.

| Capability | Evidence that would support it | What could explain the same result? |
|---|---|---|
| Relational prediction | Correct selection on fresh symbols across positions and prompts | Copying the last byte or a frequent answer |
| Useful path retention | At matched exposure, paths that support future success survive sleep and remain useful | Frequent loops accumulating confirmations |
| Abstraction and analogy | A shared representation predicts a relation on unfamiliar pairs and responds to role reversal | Common wording or memorized sequences |
| Productive exploration | Chosen experience improves later held-out prediction over matched alternative exposure | Easy pages, repeated text or novelty from noise |
| Reusable procedures | Voluntary control sequences solve a changed task after sleep and reload | Forced submission, chance or review of a familiar question |

The eventual test combines all five in autonomous sandbox operation. Record exposure, matched comparisons and uncertainty across independent runs before claiming a capability. The live curriculum remains a way to observe development.

---

## Historical milestones · Encoded trainer and sandbox-only learning

**Status · Planned, Session 115.** Demonstrate that the agent can improve after initialization using only sandbox experience, sparse self-tests and consolidation. The [experiment plan](docs/SANDBOX_ONLY.md) defines the comparison and the [session log](SESSION_LOG.md) records the current mixed-run baseline.

| Gate | Evidence |
|---|---|
| Isolation | No regular TextProd updates or corpus replenishment after E0. Read-only probes and repeatable resume. |
| Improvement | Exact gains on fresh questions against a frozen start, replicated across seeds and confirmed on a reserved panel. |
| Retention | Gains survive Sleepstate and reload within a predeclared tolerance for lost skills. |
| Attribution | Compare graph-only, normal sandbox learning and sandbox learning with sparse byte updates at equal action budgets. |

The current sandbox retests do not establish independent learning. The longer-term milestones below remain research goals.

## Independent learning

Use the [capability map](docs/SANDBOX_LEARNING.md#capability-map) alongside milestones A–E. For each skill record the highest demonstrated stage, from guided practice through voluntary execution, recovery, free exploration, transfer and longer autonomy. Require observable outcomes on fresh situations and delayed retention. Service availability, tool calls and forced successes alone cannot advance a skill.

## Current evidence required

| Milestone | Evidence to record | Reopen when |
|---|---|---|
| A · Trust transition forecasts | Two consecutive comparable blocks with confidence above 70% and the majority baseline. Confidence and novelty each improve mean squared error over the same context without the action. Include uncertain or unchanged transitions in the count. | A feature, action set or target changes |
| B · Forecast reward per action | Check immediate error on all actions and nonterminal actions. Require submit correlation above 0.30 with successes and misses, and lower forward rate error than the trailing baseline across two blocks. Report explained variance and bias alongside wins. | The reward schedule or horizon changes |
| C · Sustain intrinsic learning | After A and B, check positive intrinsic feedback and growth above 0.5. Compare zero blend with a small controlled blend at equal action budgets. Require repeatable improvement in net reward per action without increasing empty outputs or sacrificing exact matches. | The gain disappears on a repeat or a new environment |
| D · Demonstrate transfer | Primary KPI every 25 epochs. Track accuracy change in percentage points across sessions. Retest 100 matched TextProd questions after one session of reward-head-driven learning and WM absorption. Repeat with new samples, report gains and losses, then confirm on independently held-out prompts. Use frozen-network tests separately to isolate memory gains. | Probes leak, exposure changes or gains reverse |
| E · Preserve capability at fixed capacity | Compare a bounded representation with the growing graph on the same action traces. Report memory, latency, retained rare facts, forecast errors and transfer. Set tolerances before the run. | An encoder, compression policy or memory budget changes |

The repeated-block checks are proposed engineering criteria. They do not authorize an automatic blend change. The [review rubric](docs/review_template.md) defines current measurements.

---

## Key Metrics

### CL Robustness (Primary)
**How minimal can AN training be while still getting competitive results from a growing WM?**

This is the defining metric of continual learning. The goal: a small, fixed AN that performs better over time purely because WM grows. Measure by:
- CLS score at fixed AN training budget (e.g., 50 eps) across increasing WM sizes
- Performance floor at empty WM (AN base competency)
- Performance ceiling at leading WM (4998+ nodes)
- Ratio: `(leading_score - empty_score) / leading_score` = WM dependency factor

Target trajectory: WM dependency should increase as WM grows, while absolute performance also increases. The AN is the lens; the WM is the knowledge.

### Creative Transfer (Secondary)
**Does experience in creative/exploratory domains transfer to structured domains?**

Don't evaluate creative output quality. Instead measure:
- **Exploration breadth**: How many tools/pages/modes does the agent use in sandbox?
- **Absorption from creative contexts**: Tokens absorbed during creative activity
- **Cross-domain transfer**: Does creative sandbox time improve MSI on structured benchmarks?
- **Behavioral diversity**: Number of distinct action patterns across seeds

The creative domains exist to give the agent opportunities for self-directed experience that enriches the WM in ways structured training cannot.

---

## Milestone 1: Baseline Consolidation

**Target: Session 38**

| Criterion | Metric | Current | Target |
|-----------|--------|---------|--------|
| Full training run | `--eps 200`, all 24 domains | Lite only (50 eps) | Complete |
| MSI + CLS on trained checkpoint | New baselines established | MSI 2.29 / CLS +57 | Measured |
| TextPred (now in training) | Above random | 26.5% (untrained) | >40% |
| TopicCont (now in training) | Above random | 22.2% (untrained) | >40% |
| Audio domains | Any measurable learning | ~19% (untrained) | >25% |
| CL Robustness baseline | CLS at 50 eps vs 200 eps | Not measured | Measured |
| All benchmarks verified | Scripts run without error | Untested post-S36 | Verified |
| Roadmap cleanup | Actionable items only | 543 lines | <200 lines |

**Priority items that advance this milestone:** P4 (insight scores), P5 (audio training), P6 (benchmarks)

---

## Milestone 2: Full Loop Proof

**Target: Session 42**

| Criterion | Metric | Current | Target |
|-----------|--------|---------|--------|
| Full decision cycle | observe→retrieve→prompt→review→accept→output | Partial (no review/edit) | End-to-end |
| Full-loop benchmark | WM+AN+TextGen pipeline test | None | Built + baselined |
| TextGen corpus | Token count | 171K | 300K+ |
| Calibration | Benchmark score | 49.3% | >60% |
| CL Robustness | CLS improvement at fixed 50-eps AN | Baseline from M1 | +5pp over M1 |
| StreamingQA | Prototype benchmark run | Built (S36) | Baselined |

**Priority items:** P1 (integration), P2 (confidence in loop), P3 (corpus growth)

---

## Milestone 3: Conversational Agent

**Target: Session 48**

| Criterion | Metric | Current | Target |
|-----------|--------|---------|--------|
| Human chat interface | Sandbox page, text I/O | Not built | Functional |
| AN controls conversation flow | submit, generate, absorb in live chat | Scaffolded only | Autonomous |
| Llama conversation quality | Grade (1-5) | 2/5 | 3.5+/5 |
| Transcript logging | All interactions saved | Not built | Operational |
| CL Robustness | WM growth from conversations improves QA | Not tested | Demonstrated |

**Priority items:** P3 (conversation), P7 (control tokens), P11 (sandbox)

---

## Milestone 4: Scale & Speed

**Target: Session 55**

| Criterion | Metric | Current | Target |
|-----------|--------|---------|--------|
| WM traversal optimized | 1000+ nodes in <5s/domain | 300+ nodes = 30s+ | <5s |
| Full training with leading WM | Not lite mode | Blocked by speed | <30 min |
| Automated regression suite | Runs after every commit | Manual | Automated |
| TextGen corpus | Token count | 171K (M1) | 500K+ |
| CL Robustness | Same AN, 10x larger WM = proportional gains | Not tested | Demonstrated |
| Minimal AN experiment | Train AN once (50 eps), grow WM 5x, retest | Not run | Result documented |

**Priority items:** P6 (tooling/scale), P1 (WM optimization)

---

## Milestone 5: Cross-Modal Integration & Creative Exploration

**Target: Session 62**

| Criterion | Metric | Current | Target |
|-----------|--------|---------|--------|
| Lullaby benchmark improvement | All 5 tests above baseline | ~19% (untrained) | Measurable gains |
| Cross-modal transfer | Audio WM helps text (or vice versa) | Not tested | Measured |
| Image domain revival | Beyond baseline | 69.2% MNIST | >75% |
| Creative sandbox exploration | Behavioral diversity metric | 3 modes (S31) | 5+ modes |
| Creative→structured transfer | Sandbox time improves MSI | Not tested | Measured |
| Self-directed curriculum | Agent chooses what to practice | Not built | Prototype |
| CL Robustness | Creative WM content helps structured tasks | Not tested | Demonstrated |

**Priority items:** P5 (multimodal), P11 (sandbox), P4 (insight)

---

## Creative Domains — Design Principles

Creative environments serve a specific purpose in the architecture: they provide **self-directed experiences that enrich the WM in ways structured training cannot**. The evaluation is never "is this output good?" but rather:

1. **Does the agent explore the tool?** Measure: time spent, actions taken, variety of outputs attempted
2. **Does the agent absorb from creative contexts?** Measure: WM nodes/edges grown during creative activity
3. **Does creative experience transfer?** Measure: MSI/CLS improvement after creative sandbox sessions vs after equivalent structured training

### Planned Creative Environments

- **StoryEnv**: Token-by-token narrative construction. WM tracks characters/events. Agent builds coherent sequences. Transfer metric: does story-writing improve TopicCont or TextPred?
- **CompositionEnv**: Audio pattern construction via AudioTool. Agent creates tonal sequences. Transfer metric: does composition improve AudioListen or AudioMorse?
- **CanvasEnv**: Abstract visual composition on a grid. Transfer metric: does visual composition improve image classification?
- **PuzzleGenEnv**: Agent creates problems for itself or others. Transfer metric: does problem creation improve problem solving?
- **MetaLearningEnv**: Agent chooses its own training curriculum. Transfer metric: does self-directed learning outperform fixed curriculum at same total episodes?

### Intrinsic Motivation Signals (Infrastructure Exists)

- **Novelty**: WM can measure token novelty (new nodes). Reward for encountering never-seen content.
- **Competence**: Confidence head tracks P(correct). Self-improvement over time as reward.
- **Curiosity**: Gap between predicted and actual outcomes. Large errors = interesting territory.
- **Coverage**: WM coverage signals already in compact state. Reward for expanding coverage in new areas.

These signals don't require external evaluation of creative output quality. They measure the agent's relationship with its own knowledge — exactly what continual learning should optimize.
