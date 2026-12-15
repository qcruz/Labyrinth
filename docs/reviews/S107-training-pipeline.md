# Session 107 · How Summertalk moves from practice to independent study

14 December 2026 · [Roadmap](../../ROADMAP.md) · [Capability map](../SANDBOX_LEARNING.md) · [Architecture](../ARCHITECTURE_SPEC.md) · [Controls](../CONTROL_TOKENS.md)

## Decision

Use the same progression for each domain. Teach basic concepts and controls with short examples. Give the agent access to books, articles and tools where it can discover more. Then observe what it initiates, changes, retains and reuses during free activity. Add a teaching example when a particular foundation is missing. Leave the choice of what to investigate to the agent.

The desktop update changes training material, interactions and measurement. The automatic schedule, action cost, reward formula, head inputs, network dimensions, live value horizon and checkpoint policy stay in place. The comparison experiments used a copy of E3290. Their weights were discarded. No trainer start, stop, checkpoint reset, database reset or TextGen retraining was performed.

## What happens in a training cycle

1. **Basic practice.** TextProd refreshes from the local sources on database load. Stable IDs preserve old attempts and retirements. An example activates a prompt in the world model. The agent builds an answer through the available controls. The environment supplies the supervised outcome. Existing media tasks can require an actual render. The corpus feed also has a small allocation for coding sequences.
2. **Entry test.** Every 25 epochs the automatic process samples 100 active questions. Frozen evaluation records the initial answers on disposable state. The comparison uses the same questions in the same order after the sandbox.
3. **Free activity.** A working copy receives 320 sampled actions. Home lists destinations. The model can follow the rotation, leave early or put a destination in the draft and select `skip`. A scheduled arrival is exposure. An explicit route followed by useful activity provides stronger evidence of agency.
4. **Learning from consequences.** The graph receives observations and tool results. Confidence forecasts familiarity change and novelty estimates the magnitude of activation change. Both are checked after execution. The reward head learns to estimate immediate net feedback from step consequences and the existing intrinsic calculation. Its prediction for the executed action supplies the policy and value learning signal. The policy uses predicted reward relative to value. The value target averages the forward 64-action and 256-action reward rates. Updates occur every 64 actions. Novelty skill remains a diagnostic. Game scores, word counts, search hits and benchmark accuracy do not earn new bonuses.
5. **Exit test and persistence.** The trainer retests the matched panel and logs gains, losses and retention. A complete valid automatic session transfers graph and action-network changes even when transfer is negative. The following checkpoint save makes those changes durable. The content scorer and TextGen remain fixed during the sandbox. Its temporary optimizer state and unfinished value history are discarded.
6. **Delayed review.** If a qualifying passage was opened, the evaluator can check a missing word before exposure, after the session and at the following sandbox boundary. The extra probes run on disposable state. Neither their answers nor score changes select which updates survive.

## How the same pipeline works in practice

| Area | Foundation | Independent study and action | Evidence to review |
|---|---|---|---|
| Python | 48 runnable examples and 132 function-call prediction questions | Search Library for Python, open a chapter, experiment in the restricted editor | Successful runs, non-echo outputs and recovery after changing a failed draft |
| Reading and research | Context completion, word relations and simple facts | Browse an excerpt, look up a topic, open a result, read further and use the information elsewhere | Search attempts, selected sources, actual passage advances, recall and later use |
| Writing | Word sequences, short answers and longer phrases | Read a source, save a note, return and revise it | Voluntary saves, words, changed revisions and human review of coherence and factual support |
| Games and planning | Arithmetic, comparisons, patterns and choices | Read a strategy chapter, choose a move, return to a changed board | Voluntary successes, forced scores separately and complete match outcomes |
| Conversation | Reading, composition and comparison | Ask a local model, inspect a response and follow up on a later visit | Replies, follow-ups, service failures and useful downstream application |
| Images and sound | Recognition and generation exercises | Inspect a Gallery frame or Listening example, read the guide, render a variation | Recorded renders and later independent tests against unseen targets |

### Python scope

The source grew from 156 to 180 questions. The 24 additions cover assignment, indexing, sums, comparisons, conditional branches and remainders. All 48 original runnable examples were executed through the existing restricted interpreter and checked against their answers. The 132 MBPP-derived rows remain descriptions and function calls with expected outputs. They contain no downloaded solution programs. All 156 prior rows were preserved and the 32-row holdout was unchanged.

Python uses the same foundation–reference–practice structure as other domains. There is no special code generation curriculum, extra reward, automatic correction loop or Python-specific head. The model can still choose to revise its own draft after an error.

### Reference material and public search

The new local field guide has 12 short chapters, including five Python chapters with worked examples. The Library also uses available books, articles and existing corpus excerpts. The desktop corpus contained 283 Wikipedia passages covering 249 distinct topic strings at review time. These passages may already have been encountered in training.

| Agent action | Result |
|---|---|
| Write `library`, then `skip` | Route directly to the reading room |
| Submit `Python` or `browse` | Search local material or sample available titles |
| Write `wikipedia` or `web`, then `skip` | Enter the encyclopedia or web interface |
| Submit `search orbital motion` on one of those pages | Request public results from English Wikipedia or DuckDuckGo, with local fallback |
| Submit a returned title or submit an empty draft with choices present | Open the matching title or let the shared scorer select a result |
| Use `query_forward` or `query_backward` | Move through the document in 15-token windows |
| Use `webState` or `webNext` when a web frame is present | Inspect the bounded byte stream |
| Write `writing`, then `skip` | Leave the source without submitting the current draft |

Only the explicit `search ` prefix on Web or Wikipedia can initiate an external search. The provider receives the filtered query. Opening an online result contacts the selected site or Wikipedia. Titles fill up to seven shared slots including up to five online results. Direct model-supplied URLs are unsupported. Queries are limited to seven words and 64 characters. The filter reduces accidental disclosure but cannot identify every sensitive phrase. Treat public search as outbound traffic.

The session allows four network calls including opens, with up to two seconds per call and eight seconds total. The reader accepts public HTTPS results, checks resolved addresses, pins the connection, verifies TLS and follows no redirects. It reads at most 192 KiB per response and exposes at most 600 words from a result. Scripts are never executed. Search results remain untrusted observations. The local report records failures. An unavailable search provider can leave only local results. Local archived HTML and the optional initialization feed remain independent of live search.

**Verification limit.** External DNS was unavailable in the implementation workspace. Provider parsing, slot selection, page opening, time limits and offline fallback were tested with controlled responses. A successful live search and result open still need confirmation in the desktop trace. A missing network result is not evidence of a failed learning strategy.

### Continuity within the sandbox

- Four-in-a-row retains its board between game visits. A voluntary legal move changes the board and the opponent plays a random legal reply. The game continues on a later visit until a win, draw or loss. Forced choices do not move the board. Other games retain their existing single-problem format.
- Writing starts blank. Submitting `edit` reopens the latest note from the current session if one exists. Saving creates a linked revision and preserves the original. A changed draft proves editing took place. It says nothing about improvement in quality.
- Converse retains a bounded exchange history across visits to support follow-up questions. Existing local Ollama service and time limits remain. Gallery draws from the training image split. Listening continues to use training audio.
- The board, current edit link, conversation and result list reset at a new sandbox session. Saved notes remain external artifacts. The graph and network carry learned experience across successful automatic sessions.

## Measuring independent progress

Labyrinth's **Sandbox → Independent activity** section compares recent and preceding groups of up to five applied sessions from the latest ten snapshots. The selected session remains visible separately. Page Visits adds route, game, match, lookup, network, result list, document, note and revision information. Reopen the dashboard applet if the existing server predates the new endpoint. This does not require a model reset.

Use `python3 -m scripts.sandbox_progress` for the read-only report or append `--end 3275` to reproduce the [baseline](E3275-autonomy.md) while those local snapshots are retained. The report reproduced 1,600 actions, 63 forced submits, 22 voluntary submits, 15 skips, 11 absorptions and two correct game choices, both forced. Older records lack some new fields. Treat missing opportunities as unmeasured. Report actions and visits alongside counts. A successful tool call, a nonempty note or a plausible reply does not establish task competence.

For up to four qualifying result openings, the reading check withholds a word from the first 15 tokens and scores exact next-word prediction with the source closed. It also samples comparison prefixes from local Wikipedia material. At the next consecutive sandbox boundary, the previous applied snapshot supplies the same prompt identities for a delayed check. Missing or incompatible snapshots yield no delayed evidence. The comparisons are exploratory. A passage can have prior training exposure, and ordinary learning occurs between sessions. This measures text recall. Claims about comprehension require paraphrased questions and demonstrated use in a fresh context.

## E3290 isolated experiment

The three branches began at the same copied checkpoint and seed 106. Each used 1,280 total actions, four blocks and the same 100-question panel. Starting accuracy was 21%. Public search and Ollama calls were disabled. Each branch used temporary files. No live weights, counters or notes were updated by the trials.

| Branch | Guided + free actions per block | Mature sandbox targets | Before → after | Gains / losses | Forced sandbox submits |
|---|---|---:|---:|---:|---:|
| Reset value history | 0 + 320 | 260 | 21 → 17 | 0 / 4 | 57 |
| Continuous value history | 0 + 320 | 1,025 | 21 → 12 | 2 / 11 | 57 |
| Mixed practice | 64 + 256 | 4 | 21 → 8 | 0 / 13 | 46 |

With a 256-action horizon, only 65 starting positions mature in 320 actions. Keeping the queue across contiguous free blocks produced 65, 320, 320 and 320 targets. The mean absolute value error on windows contained entirely within each block was 0.0590 with resets and 0.0515 with continuity. Overall error across all continuous targets was 0.0613. The extra targets did not improve matched transfer in this run.

The mixed branch used 64 supervised TextProd actions drawn outside the matched panel before each 256-action sandbox segment. Each guided batch updated policy and prediction heads without a mature guided value target. The sandbox queue reset after guided activity, leaving only one complete sandbox target per block. This differs from the regular 25-epoch schedule and changes both practice and target coverage. It cannot establish that less supervised training is preferable. Compare forced rates using the different sandbox action counts.

**Decision.** Keep the live action budget, training mixture and value history unchanged. All three branches regressed. The comparison used one seed, one panel and an intermediate implementation before final search-slot and Gallery changes. Treat it as preliminary. The developer tool is `python3 -m scripts.autonomy_trial PATH_TO_TRUSTED_CHECKPOINT_COPY --seed 106`. The panel depends on the active database at sampling time. The trial logged panel hash `ebed91a3ac5b19a07b6f9d2d3d023cfef4d33155fb907fea6e046b48661699c3`.

## Verification and next review

The final isolated suite passed 151 tests. A JavaScript harness parsed dashboard scripts and rendered the historical comparison and per-page table. The deployed files matched the tested copies. The E3300 session preceded deployment and cannot validate these changes. After E3305 was saved, the automatic E3306–3315 block began and the desktop TextProd database contained all 48 original Python examples. The next scheduled sandbox boundary is E3325.

A scripted check on the E3290 copy used the final implementation to find a local Wikipedia excerpt, open it, advance to the next 15-token passage, route to Writing, save a temporary note and complete a frozen recall probe. The script selected those actions. Independent behavior remains to be measured.

1. Confirm the next eligible session includes the new pages. Inspect a local lookup and a real online query separately. Distinguish a service failure from an empty query and a search the model never initiated.
2. Review five complete applied sessions together. Look for voluntary starts, advancing through a document, meaningful revisions, repeated game decisions and delayed use of acquired knowledge.
3. Repeat matched comparisons across seeds and checkpoints. Hold value target coverage comparable when changing the share of guided practice. Check previous skills and resource costs before changing live defaults.
4. If progress stalls, identify the earliest failing step across domains. Check whether the model can form a draft, select the correct action, perceive a consequence, revise and retain. Change one mechanism at a time.

## Implementation references

- Curriculum and references — `scripts/prepare_python_corpus.py`, `data/coding/pilot.json`, `src/tools/study_library.py`.
- Environment and search — `src/environments/sandbox.py`, `src/environments/sandbox_games.py`, `src/environments/study.py`, `src/tools/public_search.py`.
- Evaluation and trials — `scripts/train_incremental.py`, `scripts/passage_recall.py`, `scripts/autonomy_trial.py`, `scripts/sandbox_progress.py`.
- Labyrinth and verification — `dashboard/serve.py`, `dashboard/index.html`, `scripts/test_autonomy.py`.

The implementation is on the desktop. The GitHub publication covers documentation. Model checkpoints, private activity logs, questions and trial data remain local.
