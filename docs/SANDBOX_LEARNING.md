# From guided practice to independent learning

[Roadmap](../ROADMAP.md) · [First five applied sessions](reviews/E3275-autonomy.md) · [Current implementation](ARCHITECTURE_SPEC.md#sandbox-transfer)

**Research question.** Given a measured budget of actions, can Summertalk choose a useful activity, learn from its consequences, and later do something it could not do before? The strongest test is an improvement on a fresh situation after a stretch of sandbox experience with no intervening answer labels. A second test asks whether that improvement survives ordinary training and sleep.

[Session 107 implementation and results](reviews/S107-training-pipeline.md) cover the first experiments. The shared progression is basic examples, access to reference material, then independent practice. The automatic schedule and live learning settings remain unchanged.

## Next major milestone · Sandbox-only learning

[Read the experimental protocol](SANDBOX_ONLY.md). The first test removes regular question training after initialization, matches action budgets and measures exact transfer and retention. The current sessions still occur inside TextProd training. Across the first 22 applied sessions of the [Session 113 run](../SESSION_LOG.md), exact performance fell by 2.91 percentage points on immediate retests. Longer-term benefit is unproven.

During automatic sessions, page exposure can teach the graph without an absorb action. Reading navigation activates the next passage and feeds its bytes when the shutter is enabled. Explicit absorb controls operate on the draft. [Sparse self-tests](ARCHITECTURE_SPEC.md#sparse-next-byte-self-tests) occasionally use the next byte as an observable label. A session can complete with zero tests. There is no dedicated bonus for reading, saving a note or producing more nodes.

## The learning path

~~~mermaid
flowchart TD
    A[TextProd teaches basic concepts and controls] --> B[Frozen check on new combinations]
    B --> C[Practice in a chosen environment]
    C --> D[Free choice from home]
    D --> E[Act and observe the consequence]
    E --> F[Update graph, forecasts, policy and value]
    F --> D
    F --> G[Frozen test on fresh situations]
    G --> H[Delayed test after more experience and sleep]
    G -. Evidence for developers .-> I[Locate the first failing skill]
    H -. Evidence for developers .-> I
    I --> A
~~~

The return to TextProd is a development decision. The agent never receives the test score, evaluator's rubric or correct solution through this path.

| Stage | What the environment supplies | What the agent must supply | Evidence to move on |
|---|---|---|---|
| 1. Foundations | Short worked examples and varied questions | Read, recall, sequence, compare, compose and submit | Solve unseen combinations above copy and simple guessing controls |
| 2. Independent execution | A goal and an available tool, with examples removed | Select the tool, construct input and interpret the result | Successful completion without a forced action or copied solution |
| 3. Recovery | A changed input, failed attempt or incomplete result | Inspect feedback, change strategy and retry | Higher recovery than repeating the original action |
| 4. Free exploration | Home, available destinations and ordinary environmental responses | Choose where to go, stay, switch or return, and produce an outcome | Voluntary useful outcomes per action rise across comparable sessions |
| 5. Transfer | Fresh situations with the same underlying skill | Reuse knowledge across pages and after delays | Improvement over a frozen sibling persists on unseen cases |
| 6. Longer autonomy | Extended stretches without TextProd updates | Sustain a range of skills while managing limited time and memory | Repeatable progress across domains without loss of earlier abilities or runaway resource use |

Track the stages separately for each skill. Strong reading can coexist with weak editing. Keep every available environment open during free exploration. Use assigned starts only in labeled diagnostic trials. Stop adding variants to a training family when fresh combinations work and removing hints no longer materially hurts. If the skill fails, locate the first broken step before expanding the database.

## What learns on each action

**Current implementation.** The shared world model supplies active nodes, directed relationships and candidate controls through the compact reader. The policy samples an action. Confidence forecasts change in familiarity and novelty forecasts the magnitude of activation change. The reward head predicts immediate feedback for each candidate. Value estimates the future reward collection rate per action.

After execution, the graph receives the consequence. The two transition forecasts are checked against measured changes. The executed action's reward forecast is calibrated against observed step feedback plus intrinsic feedback from confidence and graph growth. Novelty skill is currently logged as a comparison signal. It does not directly earn a bonus. The policy uses predicted reward relative to value. Value learns from the mean of forward 64-action and 256-action rates of generated reward. A high predicted reward can therefore reinforce a mistaken forecast. Check predictions against outcomes independently.

Every 25 epochs the trainer tests 100 matched questions, starts with 320 sampled sandbox actions and updates every 64 actions plus any final partial batch, then retests the same questions. Complete, valid automatic sessions transfer graph and action-network state regardless of score. TextGen and the separate content scorer stay fixed. Sandbox optimizer moments and unfinished value targets are local to that session. Ordinary training maintains its own value history. See [the implementation contract](ARCHITECTURE_SPEC.md#sandbox-transfer).

### Earned sandbox time

The local automated trainer accepts one voluntary submission of exactly `more time` per session. It checks the draft before dispatch. Forced submissions, page text and tool replies cannot trigger it by themselves. The phrase is undisclosed in the environment. Manual runs and evaluation probes do not earn time.

A hit immediately adds four actions at 320–399, three at 400–479, two at 480–559 or one at 560–639, stopping at 640 for that increment. From 640 to 799 the chance of one more action is (800 − budget) / 320. At 800 the hit still counts and adds nothing. The automated loop checks a one-hour timeout between actions.

Completed, applied sessions carry their budget and counts into the checkpoint. The dashboard shows lifetime hits, sessions since the last hit, budget, total earned and the session increment. A hit may occur without an extension. Earlier logs without the field are unmeasured. The completion check uses the extended budget and rounds the expected update count up to include a partial batch.

Compare matched gains and losses at equal action counts. A single occurrence establishes only that the phrase was submitted. Look for repeated use after an extension and later gains on independent tasks.

**Design direction.** Keep observations and head predictions shared. Let normal consequences such as a changed game board, a Python error or a retrieved passage enter activation. Keep task scores, answer keys, domain labels used by evaluators and benchmark changes outside the learning objective. Keep learned information in the graph and network. A page index, notebook or tool belongs to the environment. Test recall with those tools closed as well as performance with them open.

Audit every adaptive component by comparing parameter changes, graph changes and durable reloads. Distinguish a parameter receiving a gradient from a beneficial change in behavior. Test any expansion to additional components separately. Preserve explicit-only TextGen training.

## Capability map

The practice column proposes a minimum repertoire. The middle column describes the desired free activity. Several interactions still need implementation. The evidence column is for observation and frozen testing only.

| Capability | Guided practice | Independent activity | Evidence and control |
|---|---|---|---|
| Navigation and planning | Route by name, compare options, leave and return | Choose a destination, pursue an activity and resume it later | Named routes that lead to a useful result per 100 actions. Separate scheduled arrivals and accidental loops |
| Reading and memory | Advance a passage, find a detail, connect two passages | Read beyond the preview, absorb selectively and apply a fact elsewhere | Unique passages reached, delayed correct use of newly exposed facts versus matched unexposed facts |
| Wikipedia and web | Form a query, choose among ambiguous titles, follow a link | Find an unfamiliar article, refine a failed search and use evidence in a note or game | Voluntary query → relevant page → unseen passage → supported later use. Count unique page revisions and failed lookups separately |
| Games and adaptation | Learn legal moves and immediate consequences | Play several turns, recover from setbacks and improve strategies | Voluntary accuracy above chance by game today. Later compare score, wins and survival on matched seeds against frozen and random policies |
| Writing and editing | Compose a phrase, save, retrieve and revise | Initiate a note, summarize a new source, improve it on a return visit | Voluntary saves, original words per 100 actions, repetition, source support and blind preference for revised text. Exclude prompt copies |
| Python and tool use | Read complete runnable examples, predict, complete, execute and repair | Write code, inspect errors, edit and obtain meaningful output | Valid runs per attempt, nontrivial outputs per visit, error-to-success transitions and fresh input tests. Separate literal echoes and empty runs |
| Conversation and cooperation | Ask, interpret a reply and clarify | Sustain a topic, resolve ambiguity and use a reply in another activity | Relevant follow-ups and verified downstream use. Track Ollama failures separately. Repeat with a fixed responder for comparability |
| Vision, audio and creation | Recognize patterns, render, inspect and modify | Recreate or transform a stimulus and refine the result | Improvement after revision on unseen targets, sensitivity to swapped or blank inputs, voluntary reuse across tasks |
| Quantitative reasoning and decisions | Count, compare, estimate and predict consequences | Use limited resources in a game, plan a sequence or verify a calculation | Goal completion, avoidable losses and recovery after conditions change |
| Cross-domain functioning | Chain two familiar controls with fewer prompts | Research a topic, calculate a result and produce a supported explanation | Entire chain completed and retained on a fresh topic. Record the first failed link and action cost |

Expand coverage later to spatial navigation, time management, uncertainty, collaboration and safe decisions in simulated environments. A score on this suite supports claims about the behaviors tested. It cannot establish unrestricted real-world competence.

## First end-to-end example — research and writing

1. Start from home. Record whether the agent intentionally routes to a research page. Current Web rotates supplied pages. Wikipedia and Web support local lookup and explicit public search.
2. Reuse the text draft and submit for a query. Present bounded title choices in option slots. Selecting a title opens the page through the web encoder. Begin with a reproducible set of Wikipedia revisions. Later add bounded read-only retrieval through the host. Record misses, disambiguation and service failures.
3. Allow paging, following a link and reformulating a query. Record the revision, passage offsets and which content actually entered activation. Separate content previously seen in corpus feed from content new to the model. Mark uncertain provenance as unknown.
4. Observe whether the agent independently switches to Writing and records a supported statement in its own words. Preserve an evaluation copy of the source and output. A saved string alone establishes only that the tool worked.
5. Test a paraphrased question on a disposable copy with the source, draft and notes closed. Compare with the same checkpoint before exposure and a matched unexposed topic. Retest after the next sandbox interval and after a confirmed sleep pass. Track any intervening exposures.
6. Repeat with a fresh topic and a different downstream use. Distinguish a prompted research assignment from a chain the model initiated itself.

## What counts as progress

Use three separate views. Show counts and denominators, a five-session rolling view for monitoring and non-overlapping windows for decisions. Show missing evidence explicitly.

1. **Opportunity and agency.** Report visits, available controls, voluntary starts, named routes, forced endings, substitutions and exits. A scheduled page rotation is exposure. Count a named route only when the explicit destination was selected. Skipping can be useful.
2. **Capability and efficiency.** For each domain report voluntary successes divided by eligible voluntary attempts, successes per 100 total sandbox actions and successes per eligible visit. Also show retries, recovery and action cost. A high success rate on a disappearing activity is a warning. Zero attempts means unmeasured skill.
3. **Learning and retention.** Keep matched TextProd change as the primary general-transfer KPI. Pair it with within-domain frozen pre/post change, gains and losses, delayed retention, and performance against a frozen sibling. Report coverage by domain rather than collapsing unlike units into one score.

Use blinded, shuffled review for open-ended work with a short rubric for relevance, originality, coherence and factual support. Save the source and artifact IDs, version the rubric and double-score a sample. Count valid submissions separately from quality. Do not infer intention from a single string.

### Comparison protocol

- Start sibling copies at the same checkpoint with the same action budget, content availability and environment seeds. Hold evaluation inputs fixed within each pair. Rotate unseen panels between comparisons. Reset transient state before each probe and discard probe changes.
- Compare full adaptation with a frozen graph and frozen weights while preserving transient activation and tool access. Use graph-only and network-only variants if the full learner improves. Match exposure by replaying the same observations for a separate diagnostic. Free policies can select different experiences.
- For a proposed structural change, compare the current learner and candidate on the same starting checkpoints. Report the paired difference in pre/post changes. Group uncertainty by checkpoint or session, since actions within a session are correlated. Report sample size, raw differences and intervals. Inspect repeated non-overlapping windows across seeds before promoting a change.
- Monitor reward prediction error against measured net feedback, forecast error against simple baselines, value error on mature windows, generated versus measured reward rates, graph growth, memory and latency. Rising predicted value alongside falling external performance is a calibration failure to investigate.
- Keep incomplete sessions in reliability counts. Separate applied updates, durable saves and isolated trials. Stratify changes in curriculum, available actions, content and service uptime. Never accept or reject individual sandbox updates using benchmark scores.

### Order of experiments

| Order | Question | Smallest useful change | Decision |
|---|---|---|---|
| 1 | Can we distinguish choice from automatic behavior? | Add a read-only report over existing visit traces. Record route intent, visit IDs, game type, opportunity counts and artifact references where missing | Reconcile totals with sampled traces before interpreting trends |
| 2 | Do all domains offer basic examples, references and free practice? | Audit access to each stage. Python uses runnable examples, searchable reading material and the existing editor | Resolve gaps in access before expanding a curriculum |
| 3 | Does value have adequate time to learn? | On copies compare four fresh 320-action learners with one continuous 1,280-action learner. Keep reset boundaries, update cadence, optimizer handling and total actions equal. Change only the pending value history | Compare mature-sample coverage, calibration on common windows and delayed behavior. Reject a change that improves only sample count |
| 4 | Can the agent acquire and retain new information? | Follow voluntary Wikipedia → Writing chains and compare the initial passage check with a later paraphrase test | Separate exposure, acquisition, retrieval and retention failures |
| 5 | Does performance improve through interaction? | Add persistent game state, note revision and repeatable dialogue, one environment at a time | Require improvement on new instances at equal budgets before expanding each activity |
| 6 | Can guided training recede? | In isolated branches compare the current mixture with longer sandbox stretches and fewer labeled steps at equal total action budgets | Expand autonomy only when fresh-task performance and retention repeat without material regression in other domains |

For the value experiment, 320 actions yield 65 mature targets with a 256-action horizon. Four separate sessions yield 260. A continuous history yields 1,025. Use contiguous sandbox-only experience for this test. Connecting separated sessions across intervening supervised updates would change the meaning of the target. The present coverage difference is a hypothesis about learning, not evidence of a causal fault.

At each review, record the failure, proposed mechanism, single change, matched comparison, result and next decision. Update the [roadmap](../ROADMAP.md) and [session log](../SESSION_LOG.md) together. Live start and stop decisions stay with the project owner.
