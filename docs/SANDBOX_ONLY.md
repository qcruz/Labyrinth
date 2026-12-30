# Sandbox-only learning experiment

**Historical encoded trainer proposal · Session 115 · Protocol updated 21 December 2026**

Can Summertalk improve on unseen questions and retain earlier skills when its only new learning experience comes from the sandbox?

The [current trainer](ARCHITECTURE_SPEC.md#sandbox-transfer) interleaves sandbox sessions with labeled TextProd practice. The manual sandbox is an isolated observation tool. Neither runs this experiment today. [Session 113](../SESSION_LOG.md) records the mixed-run baseline.

## What counts as sandbox-only

1. **Initialize once.** Use a fresh encoded checkpoint with the saved feed configuration and library pre-training. Freeze that exact E0 artifact before branching. Record its hash, actual source counts, graph limits, example count, model version and random seeds. Rebuilding twice would draw different corpus samples.
2. **Close the training inputs.** After E0, disable TextProd training, example collection and replay, question rotation, external corpus replenishment and manual feeds. Allow the agent to encounter material through sandbox actions. Retain normal environmental consequences, including game feedback. This tests learning without intervening TextProd labels. The initial model has already seen examples.
3. **Run by action count.** Extract the automatic learning session from the epoch trigger. Preserve exploration, graph exposure, sparse byte tests, sandbox policy updates and Sleepstate. Start with 320 actions per session, updates every 64 actions, and a one-hour timeout. Record voluntary and forced actions separately. Match total executed actions across branches if earned time changes session length. Schedule Sleepstate at equal cumulative action counts and log pre/post state.
4. **Persist only complete learning sessions.** Save graph, policy, self-test state, earned time and cumulative actions together. Verify restart and timeout behavior. Isolate notes, tool outputs and other writable state by branch. A discarded model copy does not automatically roll back files.
5. **Evaluate separately.** Prepare a fixed, versioned panel before the run. Exclude known overlaps with starting examples and source material. Reserve a second unseen panel for confirmation. Run probes on disposable copies with tools closed, self-tests off and learning disabled. Never expose labels, scores or probe history to the learner or use them to accept updates. Report any later overlap with sandbox material separately.

## First isolate the learning signal

The first three automatic sessions of the Session 115 run exposed 15,763 eligible bytes in 960 actions. Six self-tests ran and none earned points. Exact counts on the matched panels were unchanged at 6, 6 and 3 out of 100 respectively. At that exposure rate, 32,000 actions would yield about 64 self-tests in expectation at the configured 1/8,192 rate. At the mixed run’s E75 success rate of 2/91, that is roughly 1.4 hits. This is a planning estimate. Both exposure and success rates may differ in a standalone run.

First replay a fixed set of observations on disposable copies. Use matched random seeds and identical sample positions across branches. Keep a separate evaluation panel of byte prefixes and TextProd questions. Verify that a lone space can be activated, written and submitted, then distinguish failures to generate the target, preserve it in the buffer or select it at submission. The earlier E820 diagnostic found zero correct predictions on 234 space targets. Compare against a fixed byte-frequency predictor fitted outside the evaluation panel.

## Minimum comparison

| Branch | What changes after E0 | Question answered |
|---|---|---|
| Frozen reference | Nothing | What could the starting model already do? |
| Graph only | Observations and graph consolidation, networks frozen | How much can memory alone explain? |
| Self-test learning | Graph plus prediction-round updates, with credit to the enclosing sandbox action disabled | Do prediction updates improve performance on new inputs? |
| Full sandbox | All of the above plus credit to the sandbox action that produced the observation | Does learning what to explore improve transfer? |

Start with frozen, graph-only and full copies of a single E0. Add the self-test learning branch to separate the two policy updates. Disabling tests also removes the source of sandbox action credit under the sparse rule. A no-test run therefore cannot isolate those two updates. For autonomous runs use identical source snapshots, tool availability and matched seeds. Log actual pages and bytes encountered because policies can diverge.

**Proposed pilot.** Evaluate at 0, 3,200, 16,000 and 32,000 actions. Repeat across at least three seeds. Track confirmed hits and eligible exposures as well as action counts. Keep the live sampling rate unchanged. Extend the exposure budget when outcomes are too sparse to interpret.

## How to decide

- **Primary outcome.** Compare exact accuracy on the same unseen questions against E0 and the matched branch. Report per-seed change in percentage points, newly correct, lost and retained answers, paired uncertainty and performance on the reserved panel.
- **Durability.** Recheck after consolidation, a reload and further sandbox experience. Use a separate panel of previously solved items to measure forgetting. Set an acceptable retention loss before launching.
- **Mechanism.** Report eligible bytes, predictions, correct bytes, expected hit rate and Brier score by source where available. Compare with a fixed byte-frequency predictor. Track whether the target ever appeared in the draft on misses. The control policy has no direct distribution over all 256 bytes. Track head correlations, forced submissions, successful lookups, graph growth, pruning, elapsed time and peak memory.
- **Evidence threshold.** Call the milestone met only if gains recur on the reserved panel across seeds and survive the delayed check within the retention tolerance. Attribute gains specifically to byte tests only if the full branch outperforms the matched graph-only branch. Report mixed or uncertain results as such. More nodes, writes or correct byte guesses alone do not establish transfer.

## Does the agent need a file control?

Live automatic sessions have two optional controls. They are disabled in trials, manual observations and question training. The existing Writing journal and inline Python editor remain separate. Compare guided capability checks with spontaneous use. Record the control and file_status in visit I/O. File actions earn no special bonus.

1. On Writing or Python, assemble the exact draft `amber orbit ledger 47 py print(6*7)` and select `createFile`. Replace `py` with `txt`, `md`, `csv` or `json` for inert text. A single space separates the extension from the nonempty body. Extensions label UTF-8 text without validating its format.
2. On Python, assemble exactly `silver comet execute 83` and select `runFile`. Only the current session’s own Python file is eligible. The worker evaluates verified text using the existing restricted subset with a one-second timeout. No arbitrary filenames, imports, shell, file access or automatic execution. The phrases are selection challenges and can appear in draft logs. They are not credentials.

Each session can create once and run once. All checkpoints share a ten-minute creation cooldown and a one-hour execution cooldown. A reserved attempt spends its slot even on rejection or timeout. A private manifest records both timestamps outside the artifact folder. A missing or inconsistent inventory blocks use. Check the store manually after interrupted writes.

The host assigns random filenames inside `~/Library/Application Support/Labyrinth/FileStore/SandboxFiles/`. Limits are 32 files, 128 KiB total and 4 KiB per file. Python has a 1 KiB and 32-line limit. Session startup and file actions remove verified files aged seven days or more. Unrecognized entries block cleanup. There is no cross-session open or listing action.

[Roadmap](../ROADMAP.md) · [Sandbox mechanics](SANDBOX_LEARNING.md) · [Architecture](ARCHITECTURE_SPEC.md)
