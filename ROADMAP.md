# Summertalk roadmap

## Current priorities · Session 126 · 1 January 2027

**Can the graph turn information it seeks into knowledge it can use elsewhere?** We expect a feedback loop. A control opens access to observations. The graph compresses them into relationships. Those relationships improve later predictions and guide the next choice of control. A predictable failed submission or an endless stream of surprising bytes can break this loop. Each link needs evidence.

[Current architecture](docs/ARCHITECTURE_SPEC.md) · [Milestones](MILESTONES.md) · [Review checklist](docs/review_template.md) · [Session log](SESSION_LOG.md)

### Current comparison · Fixed graph scoring and MLP v3

Compare fresh runs with the same pool seed, settings and action budget using the [MLP download](README.md#quick-start). Track frontier wins per 32 actions, correct predictions, compression, graph size and the share of decisions changed by exploration. Separate review passes from new progress. Inspect which controls survive changes in the target byte and prompt order before attributing transfer to a learned score. Keep sleep settings fixed for this comparison.

### First experiment · Same relationship, different bytes

Start with the simplest case of transfer. Can the agent submit the requested byte when the byte, its position and the wording change?

1. Compare a familiar instruction with fresh symbols in the same role. Balance target frequencies. Include cases where the last visible byte is a distractor and cases where the same symbol appears in a different role.
2. Change the wording and layout while holding the relationship fixed. Separate selecting the right byte, keeping the output to one byte and waiting until the prompt ends. Inspect a successful control sequence and a comparable failure.
3. Look for the same predictive links or compound activity across distinct examples. A useful candidate should follow the role when the symbols swap. Repetition of a literal string only establishes recall.
4. Test the same relation on an unfamiliar sandbox page. Later, try analogies such as applying a demonstrated ordering change to a new pair. Reverse the mapping on a matched example to expose shortcuts. Recheck after sleep and reload.

These are proposed observations. Use disposable copies for controlled comparisons. Keep probes, labels and evaluation records outside the policy. The owner starts and stops live runs from the dashboard.

### Five questions for every review

- **Generalization.** Does the behavior survive changes in byte identity, position and presentation?
- **Useful paths.** Do predictive connections that improve later performance persist over equally frequent loops?
- **Abstraction.** Do compounds link equivalent roles across otherwise different experiences and support analogy?
- **Learnable novelty.** Does exposure improve subsequent prediction more on unfamiliar structure than on shuffled content?
- **Procedure.** Does the graph independently reuse an effective sequence of controls in a new setting?

Record the evidence or the missing observation for each. [Review guidance](docs/review_template.md) distinguishes early indications from transfer.

### Formation after the exhaustive baseline

Measure compression before expecting curriculum progress. Compare retained size, reuse and additional next-byte accuracy from longer contexts across several sleep cycles. Check that gains survive new prompts. Next compare exhaustive formation against prioritizing combinations of useful nodes with room for unfamiliar combinations and timed relationships. Keep memory and observation budgets comparable. Do not gate progression on compression.

### Following experiments

**Account for the value of new information.** From the same checkpoint compare actively chosen exposure, replay of the same bytes and a frozen reference. Match exposure and action budgets where possible and report both. Compare later held-out predictions, voluntary task success and retention. Replay can demonstrate learning from exposure. To isolate the benefit of choosing what to read, also compare against a matched alternative selection of pages. Keep shuffled inputs as a check on attraction to noise.

**Explore local scoring only after a fixed-score baseline.** A collection of strongly connected nodes may benefit from a different exploration balance. Derive membership from active, reliable graph links so a node can participate in multiple contexts. First vary only the exploration fraction around the global setting. Favor exploitation where relationships are stable, exploration where predictions are improving and return toward the global setting with weak evidence. Compare against the same average global exploration budget. Check for loops, starvation of rare paths and bias toward high-degree nodes. This is a proposal. No region labels or new controller are required by the current design.

**Longer-term milestone.** In sandbox-only operation, can the agent acquire a relationship through its own actions, use it elsewhere and retain it after consolidation? Keep the graph fixed in capacity. Introduce more complex mechanisms only when a specific failure explains why the existing graph cannot represent or use the relationship.

---

## Historical priorities · Encoded trainer · Session 115 · 21 December 2026

Track next-byte accuracy and average composite score together. Keep sampled byte counts visible because sparse outcomes can move the first metric substantially.

**The next major milestone is a [sandbox-only run and controlled transfer test](docs/SANDBOX_ONLY.md).** The [E550 mixed-run review](SESSION_LOG.md) shows why. Ordinary practice improved while immediate sandbox retests lost exact answers overall. Only the owner starts or stops live training through Labyrinth.

1. **Verify the learning signal.** Replay identical observations from one checkpoint with a frozen reference, graph-only learning and full updates. Measure held-out byte predictions and exact answers before scaling the action budget. See the [exposure estimate](docs/SANDBOX_ONLY.md#first-isolate-the-learning-signal).
2. **Build the isolated run path.** Schedule sandbox learning and Sleepstate by action count without a TextProd training epoch. Preserve checkpoints, metrics and restart behavior. Verify that evaluation writes no training state.
3. **Establish a matched baseline.** Branch one seeded, pretrained E0. Keep graph limits, exposure opportunities and action budgets comparable. Test full learning against frozen, graph-only and prediction-round-only controls.
4. **Test transfer and retention.** Measure exact gains and losses on unseen prompts, after consolidation and again after reload. Separate the effect of exploration from direct exposure. Report multiple seeds and uncertainty.
5. **Decide from evidence.** Prioritize retention failures and reward calibration before adding controls or changing capacity. Measure retrieval from the Writing page separately from [bounded file creation](docs/SANDBOX_ONLY.md#does-the-agent-need-a-file-control).

The active desktop configuration uses 33,000 nodes and 1,200,000 directed edges including splits. The 15,000-node [E2270 reference](docs/reviews/2026-12-20-E2270-baseline.json) and [E4265 review](docs/reviews/2026-12-19-project-status.md) belong to earlier runs. Publish and verify the local trainer separately before attempting reproduction from a clean clone.

## Earlier plans and experiment history

The following Session 108 notes and older queues describe prior runs. Their epoch numbers and settings belong to those checkpoints.

**Historical baseline · 14 December 2026 · Session 108 · Sandbox transfer through E3450**

**Current guide** — Follow the [training-to-sandbox map](docs/SANDBOX_LEARNING.md). Teach foundational actions with TextProd, then test whether the agent chooses useful activities, repairs mistakes and retains new skills without labels. Keep matched TextProd transfer alongside voluntary outcomes in each environment.

**Next action** — The [E3450 review](SESSION_LOG.md#session-108--sandbox-transfer-through-e3450) found two local searches with results and no opens. Trace how titles reach the option slots and whether the agent can select a result after a search. Check actual page advances and delayed recall separately. Keep the [Session 107 protocol](docs/reviews/S107-training-pipeline.md) for comparisons.

**Decision** — Use basic examples, study material and sandbox practice across domains. The three E3290 trial branches all lost matched accuracy. Replicate across seeds with comparable value coverage before changing the live training mixture.

**Media review** — Starting at E3266, compare exact recognition and generation results by task. Check whether simple byte exercises lead to successful line and tone generation. See the [media curriculum](docs/ARCHITECTURE_SPEC.md#media-curriculum).

**Growth review** — Leave the dashboard ceiling off. Compare live nodes added and removed, edges, block duration and peak memory across ten [sleepstate](docs/ARCHITECTURE_SPEC.md#sleepstate-and-capacity) passes. Track corpus feed events separately. A plateau can also reflect repeated input.

**Training control** — Only the project owner starts and stops training through Labyrinth. During maintenance, observe status and use isolated tests. Leave the current run state unchanged.

**Storage review** — Compare peak resident memory, checkpoint size and free disk across ten blocks. Separate sandbox blocks and archive events. See [checkpoint space](docs/ARCHITECTURE_SPEC.md#checkpoint-space).


**Primary KPI · Sandbox transfer every 25 epochs.** Compare gains, losses and retention within each matched panel. Keep the cross-checkpoint summary separate. Record the change in available actions at E461 when comparing sessions.

**Next live check.** In Page Visits → Converse, verify a nonempty submit produces `ollama_ok` and an answer from local `llama3.1`. Distinguish empty visits, unavailable service and timed-out requests. Record the selected [web collection](docs/ARCHITECTURE_SPEC.md#webpage-source-bytes) alongside transfer results before comparing sessions. See [Session 97](SESSION_LOG.md#session-97--archived-articles-and-local-conversation).

**Sandbox review.** Starting with the first session using the new page rules, compare intentional saves, empty submissions and forced exits under Writing. Check prompt overlap before interpreting notes as independent composition. Compare Game results separately across the change in available options and scoring. See [Session 96](SESSION_LOG.md#session-96--sandbox-pages-and-saved-writing).

**Next decision · Media learning.** Track exact labels on 55 held-out clips and 140 held-out images. Compare the same prompts with matched, swapped and blank inputs. The frozen E1925 model scored zero in every condition. Check class exposure and inspect Sandbox → Page Visits for evidence of input use. Keep historical image scores separate. See [Session 95](SESSION_LOG.md#session-95--media-inputs-and-sandbox-visits).

The goal is a self-contained continual learner. Success means the model benefits measurably from experience, retains earlier capabilities and keeps learning within a memory budget. The fixed-network benchmark isolates memory gains. The online sandbox measures combined memory and weight changes. Immediate reward and long-term value are measured per action across task boundaries. Test questions provide an external check on that learning.

[Online sandbox trial](docs/reviews/E105-sandbox.md) · [Head review](docs/reviews/E100-S88.md) · [Session log](SESSION_LOG.md) · [Milestones](MILESTONES.md) · [Review rubric](docs/review_template.md) · [Control registry](docs/CONTROL_TOKENS.md)

**Previous lineage · E105 online trial** — 5/100 before and 3/100 after 320 actions and five updates. No gains and two losses. In the last 64 actions the generated reward averaged +0.0563 against −0.0077 measured feedback. Check for the same disagreement on current panels. Leave the experimental updates isolated.

## Resume in order

1. Check the latest session, loaded checkpoint, active domains, head targets and local changes. Identify which code the trainer actually loaded. A new process may pick up changes mid-run.
2. Run `python3 scripts/review_progress.py` from the repository root. The report reads history and logs without changing them. Compare the latest two complete ten-epoch windows. Use `--end 100` to repeat this review in the same lineage. If an exposure panel is pending, refresh after the matched retest completes.
3. Select one item from the queue below. Address invalid measurements, data loss or training faults first. Otherwise choose the unresolved dependency closest to the next milestone. Write the hypothesis, comparison, action budget, success criterion and stopping rule before implementation.
4. After the test, record the result, the decision it changes and one next action. Update the first paragraph and evidence link. Carry incomplete work forward with a reason and a revisit condition. Keep the trainer, model checkpoint, database checkpoint and project board independent.

## What E100 changed

| Signal | E81–90 | E91–100 | Decision |
|---|---:|---:|---|
| Confidence direction / majority | 62.98% / 58.39% | 61.76% / 58.16% | Beats majority, below the 70% readiness threshold |
| Novelty MAE | 0.03151 | 0.03966 | Check whether the error increase persists at comparable growth |
| Immediate reward MAE / submit correlation | 0.17316 / 0.092 | 0.19625 / 0.083 | Inspect nonterminal errors and forced endings first |
| Forward value MAE / trailing baseline | 0.03635 / 0.03152 | 0.02439 / 0.02464 | A narrow win in one block. Require replication |
| Observed net reward per action | −0.13942 | −0.13844 | Little movement. Track alongside output quality |
| Intrinsic reward / estimated growth contribution | 0.00302 / 0.00193 | 0.02984 / 0.02841 | Separate components before changing incentives |
| Correct / exact out of 1,600 | 62 / 1 | 46 / 1 | Better value estimates have yet to translate into better output |
| Forced / empty submissions | 641 / 295 | 782 / 373 | Check termination and draft selection. Counts can overlap |

E81–90 included 7,754 actions at growth ≤0.5 with estimated direction reward +0.00094 per action. All 14,150 actions in E91–100 were in epochs above 0.5, so persistence under low growth remains open.

Historical frozen protocol. At E100, both sandbox modes scored 2/32 before and after exposure, with no gains, losses or newly available target vocabulary. E50 was 1/32 before and after. The between-checkpoint change cannot be attributed to exposure.

Both transition heads reduce squared error versus the same context without action effects. Value explained variance remains negative. The current intrinsic calculation uses direction agreement and growth. Novelty prediction quality is a candidate for a controlled test. No increase in blend follows automatically from these readings.

## Critical queue

Prioritize the [ordered autonomy experiments](docs/SANDBOX_LEARNING.md#order-of-experiments) after urgent reliability issues. The numbered items below remain the supporting research backlog.

### Supporting research backlog

1. **Reporting · verified through E50.** Recover per-epoch control usage across restarts and compare the totals with the trainer log. The E1–50 audit reconciled 85,992 actions.
2. **State representation · replay complete, training pending.** Treat the bands as a compression baseline. Compare them with a simple layer that packs active nodes and directed links into the fixed network inputs. Preserve individual values where they fit. Record any selection, pooling and overflow explicitly.
3. Test ordered links between compounds and their constituents.
4. Directional navigation passed the three-token check. Compare retrieval on held-out indexed sequences against existing queries.
5. Add a sandbox test of acquisition and retention alongside general transfer.
6. Test persistent, interactive sandbox environments.
7. Generate relational tasks with unfamiliar combinations.
8. Measure structural compression and edge reuse.
9. Test held-out image classification on five tasks. Check whether reversed arrows are distinguishable and whether predictions change with the image. Treat the five levels as design estimates until measured.

### State representation experiment

The present interface accepts 472 context values and 474 per candidate. Keep the control identity and activation rank channels. Apply the same representation to the policy and content scorer, with a common state for all heads. Varying the number of network inputs is a separate experiment.

The TextProd replay covered 355 decisions. Extend it to dense sandbox states. Measure the fraction of nodes, directed edges, parallel links and threshold crossings preserved, memory and median and p95 preparation time. Include pairs with identical nodes but different paths. A format that erases the distinguishing link fails that test. Measure active-node counts across full episodes before choosing a slot budget.

Equal widths alone do not preserve the meanings learned by existing weights. For predictive comparisons train matched copies with equal action budgets. Compare next-state error, answer precision and retention before any migration. Keep the existing bands as a baseline until a candidate preserves the tested distinctions and demonstrates a measurable cost or accuracy benefit.

## Recurring research checks

**TextGen and ImageGen · deferred tool development.** Revisit during milestone reviews or when a visual test exposes a specific missing operation. The long-term goal is a model-operated image editor with precise instructions, selection masks, drawing primitives, transforms, layers, compositing and reversible edits. Consider compact byte instructions alongside text commands. Start each extension with a deterministic input/output test and measure whether it reduces actions or improves accuracy. Preserve the simple eight-byte renderer as a baseline. Keep TextGen training manual. No tool changes in Session 92.


| Order | Work and first test | Evidence that determines what happens next |
|---|---|---|
| 1 · Active · P1/P4 | Separate prediction quality from growth. For two complete blocks of the byte run, compare direction reward after subtracting the per-epoch growth bonus. Split by growth above or below 0.5 and report action counts. | If a group is absent, extend observation. If the residual fades, inspect ties, direction imbalance and calibration before testing a new reward term. Preserve the same WM activation inputs. |
| 2 · P1 | Explain immediate reward error. Compare predictions with observed step costs on ordinary actions, explicit submits and forced outcomes. Compare against a constant cost and a trailing reward predictor. | Check whether rising forced endings explain the change. Compare equal action budgets and keep outcome labels out of model inputs. Track net/action, exact output, empty rate and extra characters. |
| 3 · P4 | Verify forward value over two more blocks. Compare the 64/256-action forecast with the trailing 256-action rate on identical mature samples. Inspect bias, explained variance and trend sign. | Replicate the MAE win. If variance stays negative, test whether predictions follow changes beyond a constant offset. Overlapping windows are dependent. |
| 4 · P2/P11 | Test reward from novelty prediction accuracy offline. Compare the current formula with a version that rewards accurate change magnitude. Include repeated low-change actions and productive exploration. | Reject a score that favors inactivity, extra output or growth alone. After A and B, propose a small reversible blend experiment against a zero-blend control. |
| Recurring · P11 | Measure primary sandbox transfer every 25 epochs. Score 100 random active TextProd questions. Run one sandbox session where the reward head drives online updates and the WM can absorb. Retest the identical questions. See the [protocol](docs/review_template.md#matched-sandbox-comparison). | Report gains, losses, retention, vocabulary coverage and repeated paired deltas. A zero-opportunity panel cannot establish failure to learn. |
| 5 · P4/P5 | Test the seven option slots. Log occupied slots, origin, repeated drafts, overflow, selected position and forced endings. Compare enabled and disabled conditions at equal cost. | Determine whether storing alternatives improves precision or only extends episodes. Check encoder-provided choices and model drafts through the same interface. |

### Tool pilot and world-model design

The [Python editor](docs/python_editor.md) and training control share a restricted evaluator. Review activation readback and the [coding pilot](docs/textprod_coding_sources.md) after the next trainer reload. Keep the primary transfer comparison in place.

**Design constraint for P6.** All learned detail belongs in one adaptive world-model structure. Preserve node thresholds, multiple links between nodes and independently gated activation in both directions. Bound memory and per-action propagation work. Share the same world-model representation across heads. Bands are one candidate encoding. Encoder granularity and compression remain open experiments.

**Active byte experiment.** The [session log](SESSION_LOG.md) records a fresh hybrid checkpoint with the node ceiling Off. The first consolidation promoted 807 chunks before E11. Compare input bytes per symbol, gross node creation per million input bytes, removal, memory and action time. Use E25 as the first paired result for this lineage. Preserve token readback while comparing the byte representation with the earlier baseline.

Replay matched traces with overlapping subsequences. Compare forward completion, reverse recall, comparisons and sensitivity to earlier context before and after compression. Record fired links, threshold crossings, rare-path retention, memory, p95 action time and paired sandbox transfer. Test compression on a copy before changing the live model.

## Capability map

The original eleven areas remain a coverage checklist. The [archived roadmap](docs/archive/ROADMAP_S81-S87.md) preserves prior tasks, experiments and the Session 81 score snapshot. Its training assumptions are historical. Use the queue above to select current work.

| Area | Next capability or experiment | Revisit when |
|---|---|---|
| P1 · Training | Reward, value, throughput and stable checkpoint continuation | Every block and process change |
| P2 · Self-directed learning | Trace absorption through retrieval, retention and sleep, including rare facts | Paired probes have genuine learning opportunities |
| P3 · Text generation | Separate retrieval, selection and generation quality. TextGen training stays explicit | A controlled comparison needs generation |
| P4 · Model insight | Test shared activation bands and action effects by removing one signal at a time | Forecast error stalls |
| P5 · Encoders | Pilot [Python expression output prediction](docs/textprod_coding_sources.md). Translate text, audio and visual input into shared activations and optional choices | Slot behavior is validated |
| P6 · Scale and automation | Profile action latency, memory, nodes and edges. Replay identical traces through a fixed-capacity prototype and the growing graph | Establish a baseline now, then compare retention and transfer before migration |
| P7 · Multi-agent | Compare individual and shared experience on the same tasks | Single-agent transfer repeats |
| P8 · Benchmarks | Refresh MSI and CLS with a fixed AN, matched exposure and documented task formats | After material architecture changes. Last historical paired benchmark was Session 46 |
| P9 · Cooperation | Measure trust and information quality under changed incentives | Multi-agent comparison is reproducible |
| P10 · Research | Link each external idea to a specific failed test and one falsifiable prediction | A measured limitation needs alternatives |
| P11 · Sandbox | Expand interactions and feedback after establishing the paired evaluation | Every 25 epochs |

## Recurring maintenance

| Trigger | Existing automation | Review and write-back |
|---|---|---|
| Each model archive | The desktop archive routine links the dashboard entry to the verified model and checks for older local duplicates | Review storage with `python3 -m scripts.checkpoint_storage`. Keep the archive folders with their links. Preserve distinct runs and independent database backups. |
| Each completed block | Trainer records history. The review command generates a Markdown report on demand | Compare against the preceding block, flag regressions and check five-block control counts. Update the decision if evidence changes |
| Every 25 epochs | Trainer runs the before, learning and retest sequence on a copy | Confirm 100 matching IDs, updates, gains, losses and retention. Separate these results from dashboard snapshots |
| Every session | Dashboard tracks progress. Its task board is browser-local | Reconcile active cards with this queue. Put decisions and evidence in the session log. Sync changed docs to GitHub and verify content hashes |
| Model, reward, data or control change | Target tags and independent checkpoints exist | Record effective epoch, configuration and rollback point. Update rubric, registry, architecture notes and tests where affected. Mark incompatible windows |
| Every five sessions, next S93, or major change | Manual review | Check all eleven areas, blocked dependencies, test coverage, stale docs and automation failures. Promote one item and explain why |

### Automation backlog

1. Record a run ID, code revision, enabled controls, data checkpoint and reward formula in each block and paired result. Use those keys to reject mixed comparisons.
2. Run the read-only review after block completion and the sandbox retest. Save one versioned report per run and block. Repeating it should produce no duplicate entries.
3. Add checks for broken document links, stale KPI definitions and roadmap items without evidence or a next test. Surface failures in the dashboard. Leave trainer control and reward changes manual.

### Handoff format

Record the session, run and epoch range, change under test, baseline, result, uncertainty, decision, owner and next review trigger. Use the [session log](SESSION_LOG.md) for completed work, [milestones](MILESTONES.md) for acceptance criteria, [deferred ideas](docs/deferred_ideas.md) for unprioritized concepts and this file for the next decision. A failed test still closes a question when its result and follow-up are recorded.
