# Python editor for the learning sandbox

**Planned. Execution remains disabled.** Start after the [coding corpus pilot](textprod_coding_sources.md) demonstrates that the agent can interpret short Python expressions and preserve punctuation and indentation. Keep the 100-question TextProd evaluation separate from editor feedback.

The system is self-contained. The only additional process is a temporary local code runner created for one submission. It performs no reasoning, generation or editing, calls no external services and exits after returning the result. The agent decides what to write, when to submit and how to respond to the result.

## Interaction

1. Offer an editor page alongside reading, games and writing. The model can choose it during normal exploration. Use a dedicated source buffer that preserves spaces, newlines, indentation and case. Control history stays out of the source.
2. Reuse the existing text controls for writing and revision. When the model explicitly chooses `submit` on this page, freeze the exact draft and request a single run. Never run a draft when the round cap forces a submit, the page times out or the agent navigates away.
3. Return a bounded observation with a status and either output or a concise line-specific error. Activate it through the normal world-model input path. The output is data, never a control or another execution request. Keep the source available for revision. Clear the option slots on submit and keep the editor open until the model leaves or the visit ends.
4. Let the model read the result, revise and resubmit. Each submission consumes a normal action and the execution budget. Clear the draft when leaving the page. No state, files or variables persist between executions.

For example, submitting `print(6 * 7)` returns `ok` and `42`. A division by zero returns a short error and the line number. A timeout returns `timeout`, consumes one attempt and leaves the original draft editable.

## Proposed starting limits

| Resource | Initial limit |
|---|---|
| Source | Python only, 1,024 UTF-8 bytes and 32 lines |
| Syntax | 256 syntax nodes, maximum depth 16 |
| Computation | 10,000 interpreted operations, 256 loop iterations across the entire submission |
| Wall time | **1 second hard stop** from worker launch through parsing, execution and output collection |
| Memory | 64 MiB worker limit, subject to validation on the target platform |
| Values | 256-bit integers, 256 items per collection and 1,024 bytes per string |
| Output | 1,024 bytes across output and diagnostics. Stop on overflow |
| Visit | Up to four submissions within the ordinary sandbox action budget |

These are proposed limits to test. Choose tighter limits when practical. A worker unable to enforce them must report unavailable.

## Execution boundary

- Run the parser and a restricted Python interpreter in a fresh, isolated worker. Interpret an explicit allowlist of syntax and operations. Begin with bounded literals, local assignments, arithmetic, comparisons, indexing, simple conditionals, bounded `for` loops and direct calls to approved functions such as `print`, `len`, `sum` and `range`. Validate sizes before allocating results, including multiplication and exponentiation. Unknown syntax is rejected.
- Prohibit imports, arbitrary calls, attribute access, introspection, dynamic evaluation, recursion, unbounded loops and access to files, processes, network, credentials, clocks and environment variables. Never pass generated source to the host interpreter for unrestricted execution. A separate process alone does not enforce isolation.
- The parent owns an independent monotonic deadline. On timeout or output overflow, terminate the whole worker group, reclaim resources and discard partial state. Limit CPU and memory independently of the timer. The trainer and dashboard never execute the source. Keep model files, database paths and parent handles outside the worker.
- Parse only after checking input length. Use bounded messages in both directions. Return no host paths, tracebacks, source from other sessions or hidden evaluation answers. Never retry automatically after a failure.

Implementation references include Python's [syntax tree documentation](https://docs.python.org/3/library/ast.html), [process timeout behavior](https://docs.python.org/3/library/subprocess.html#subprocess.Popen.communicate) and [resource limits](https://docs.python.org/3/library/resource.html). Verify the isolation mechanism on the actual host before enabling the page.

## Acceptance tests and learning signals

- Verify correct output, indentation, error feedback and a successful edit after a failed attempt. Verify that only explicit submit can request a run.
- Test denied operations, excessive input, deep nesting, repeated loops, allocation limits, output floods, a deliberately hung worker, crashes and unavailable isolation. Confirm prompt cleanup, bounded time and no surviving workers or modifications to training files.
- Log attempts, status, elapsed time, output size, corrections after errors and successful novel results. Preserve the general per-action reward and prediction loop. Avoid a special bonus for submitting code or printing more text.
- Compare the primary sandbox transfer KPI across repeated sessions, including retention and losses. Track a separate coding panel to distinguish learning Python from general transfer. Enable automatically only after the execution tests pass and the pilot is reviewed.
