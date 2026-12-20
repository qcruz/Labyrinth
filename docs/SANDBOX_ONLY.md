# Sandbox-only learning experiment

**Next major milestone · Session 113 · Proposed protocol, 20 December 2026**

Can Summertalk improve on unseen questions and retain earlier skills when its only new learning experience comes from the sandbox?

The [current trainer](ARCHITECTURE_SPEC.md#sandbox-transfer) interleaves sandbox sessions with labeled TextProd practice. The manual sandbox is an isolated observation tool. Neither runs this experiment today. [Session 113](../SESSION_LOG.md) records the mixed-run baseline.

## What counts as sandbox-only

1. **Initialize once.** Use a fresh direct checkpoint with the saved feed configuration and library pre-training. Freeze that exact E0 artifact before branching. Record its hash, actual source counts, graph limits, example count, model version and random seeds. Rebuilding twice would draw different corpus samples.
2. **Close the training inputs.** After E0, disable TextProd training, example collection and replay, question rotation, external corpus replenishment and manual feeds. Allow the agent to encounter material through sandbox actions. Retain normal environmental consequences, including game feedback. This tests learning without intervening TextProd labels. The initial model has already seen examples.
3. **Run by action count.** Extract the automatic learning session from the epoch trigger. Preserve exploration, graph exposure, sparse byte tests, sandbox policy updates and Sleepstate. Start with 320 actions per session, updates every 64 actions, and a one-hour timeout. Record voluntary and forced actions separately. Match total executed actions across branches if earned time changes session length. Schedule Sleepstate at equal cumulative action counts and log pre/post state.
4. **Persist only complete learning sessions.** Save graph, policy, self-test state, earned time and cumulative actions together. Verify restart and timeout behavior. Isolate notes, tool outputs and other writable state by branch. A discarded model copy does not automatically roll back files.
5. **Evaluate separately.** Prepare a fixed, versioned panel before the run. Exclude known overlaps with starting examples and source material. Reserve a second unseen panel for confirmation. Run probes on disposable copies with tools closed, self-tests off and learning disabled. Never expose labels, scores or probe history to the learner or use them to accept updates. Report any later overlap with sandbox material separately.

## Minimum comparison

| Branch | What changes after E0 | Question answered |
|---|---|---|
| Frozen reference | Nothing | What could the starting model already do? |
| Graph only | Observations and graph consolidation, networks frozen | How much can memory alone explain? |
| Sandbox without byte tests | Graph plus ordinary sandbox policy and head updates | Does sandbox learning help beyond graph exposure? |
| Full sandbox | Same as above plus sparse next-byte feedback | What do micro-updates add? |

Start with the full and no-byte-test branches from the same E0, plus the frozen reference. Add the graph-only branch to isolate memory effects. Use identical source snapshots, tool availability and matched seeds. Log the actual pages and bytes encountered because policies can diverge. A separate replay of identical observations can isolate the weight update from the choice of material.

**Proposed pilot.** Evaluate at 0, 3,200, 16,000 and 32,000 actions. Repeat across at least three seeds before interpreting direction. Extend the budget if too few self-tests occur. The mixed run through E550 recorded just 16 sandbox tests in 7,040 actions. Keep the sparse rate unchanged during the comparison.

## How to decide

- **Primary outcome.** Compare exact accuracy on the same unseen questions against E0 and the matched branch. Report per-seed change in percentage points, newly correct, lost and retained answers, paired uncertainty and performance on the reserved panel.
- **Durability.** Recheck after consolidation, a reload and further sandbox experience. Use a separate panel of previously solved items to measure forgetting. Set an acceptable retention loss before launching.
- **Mechanism.** Report eligible bytes, predictions, correct bytes, expected hit rate and Brier score by source where available. Compare with a fixed byte-frequency predictor. Add next-byte log loss to measure changes even on misses. Track head correlations, forced submissions, successful lookups, graph growth, pruning, elapsed time and peak memory.
- **Evidence threshold.** Call the milestone met only if gains recur on the reserved panel across seeds and survive the delayed check within the retention tolerance. Attribute gains specifically to byte tests only if the full branch outperforms the matched no-test branch. Report mixed or uncertain results as such. More nodes, writes or correct byte guesses alone do not establish transfer.

## Does the agent need a file control?

Live automatic sessions have two optional controls. They are disabled in trials, manual observations and question training. The existing Writing journal and inline Python editor remain separate. Compare guided capability checks with spontaneous use. Record the control and file_status in visit I/O. File actions earn no special bonus.

1. On Writing or Python, assemble the exact draft `amber orbit ledger 47 py print(6*7)` and select `createFile`. Replace `py` with `txt`, `md`, `csv` or `json` for inert text. A single space separates the extension from the nonempty body. Extensions label UTF-8 text without validating its format.
2. On Python, assemble exactly `silver comet execute 83` and select `runFile`. Only the current session’s own Python file is eligible. The worker evaluates verified text using the existing restricted subset with a one-second timeout. No arbitrary filenames, imports, shell, file access or automatic execution. The phrases are selection challenges and can appear in draft logs. They are not credentials.

Each session can create once and run once. All checkpoints share a ten-minute creation cooldown and a one-hour execution cooldown. A reserved attempt spends its slot even on rejection or timeout. A private manifest records both timestamps outside the artifact folder. A missing or inconsistent inventory blocks use. Check the store manually after interrupted writes.

The host assigns random filenames inside `~/Library/Application Support/Labyrinth/FileStore/SandboxFiles/`. Limits are 32 files, 128 KiB total and 4 KiB per file. Python has a 1 KiB and 32-line limit. Session startup and file actions remove verified files aged seven days or more. Unrecognized entries block cleanup. There is no cross-session open or listing action.

[Roadmap](../ROADMAP.md) · [Sandbox mechanics](SANDBOX_LEARNING.md) · [Architecture](ARCHITECTURE_SPEC.md)
