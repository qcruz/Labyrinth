# Sandbox exploration through E3125

## Evidence

The current run has 124 recorded comparisons in 125 scheduled slots. E1950 is absent from the current history. A previous session note mentions a writing trace at that epoch. The reason for the gap is unresolved. Each recorded comparison has 100 questions, 320 actions, five updates, no timeout, a matching dashboard entry and an indexed snapshot. The dashboard also holds results from other runs.

The automatic runner copies the graph and policy, evaluates one randomly sampled panel of active TextProd questions, learns on the copy, and replays the same ordered panel with frozen weights. Changes to the copied model and graph end with the trial. Sandbox transfer therefore measures short-term adaptation. It cannot establish that the next training block retains the improvement.

## Environment behavior

Across 22 sessions from E2600 through E3125, 7,040 actions reached all nine page types. Of 445 page visits, 271 reached a forced submission. The general skip handler records an action without advancing the page. Python has a separate skip path. Page rotation determines most of the exploration sequence.

- **Memory** — The three absorb variants share three attempts per session. Code and action order imply 113 of 171 requests hit that limit. The counter increments before validating content. The summary recorded only 36 absorptions. Exposure through the byte shutter also changes the graph independently of explicit absorption.
- **Reading and library** — Three distinct reading contexts and four library contexts appeared. Reading presents 15 article tokens and the library previews 15 excerpt tokens. Sequence navigation follows graph associations. There is no explicit next-passage control for either page.
- **Web and listening** — Each had 44 visits. The web traces covered local pages 0 and 1, with 12 web replay or advance actions. Listening had three audio replay or slice actions. Initial frame activation is automatic, so these counts measure follow-up exploration.
- **Games** — Ten of 49 submissions were correct. The round limit forced 31 submissions. Correctness goes to the log. The agent receives no explicit result observation from the game handler.
- **Writing** — Thirteen saves, five empty submits and 27 forced exits. The pad saves only a deliberate nonempty submit.
- **Python and conversation** — Python pages recorded 14 execution errors, one empty request and no successful execution. Two errors inspected from the last five sessions were syntax errors. Conversation recorded ten successful local replies and three timeouts.

## Learning signals

| Window | Before | After | Change | Change over swapped answers |
|---|---:|---:|---:|---:|
| All 124 recorded sessions | 10.28% | 10.91% | +0.63 pp | Incomplete coverage |
| Last 22 | 13.09% | 12.45% | −0.64 pp | −0.23 pp |
| Last 5 | 17.8% | 14.4% | −3.4 pp | −2.91 pp |

The last five gained six answers and lost 23. No exact matches were logged across the last 22 panels before or after. Over those 7,040 actions the immediate reward forecast had mean absolute error 0.166 against measured net reward. A constant zero forecast scored 0.0105. The target is concentrated near zero, so compare error on meaningful transitions separately before changing the objective.

## Recommended order of experiments

1. Count successful absorptions per visit and report empty, capped and successful attempts separately. Compare against the current session-wide budget on matched trials.
2. Let the agent leave any page voluntarily and advance within a source. Vary starting content across sessions. Track page coverage, voluntary transitions, distinct content and repeat reads.
3. Return observable consequences such as a game result or successful save through world-model activation. Keep the general reward pathway. Compare reward calibration and paired transfer before introducing persistent sandbox updates.
