# Sandbox baseline at E3275

[Learning plan](../SANDBOX_LEARNING.md) · [Review rubric](../review_template.md)

The first five applied sessions covered 1,600 actions and 25 update batches. The trainer logged checkpoint saves at E3175, E3205, E3225, E3255 and E3275. Each row compares the same 100 questions before and after that session. Panels vary across sessions. The E3275 sampling pool includes the new media curriculum.

| Epoch | Before | After | Gained | Lost | Forced submits | Skips | Absorptions | Net reward MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3175 | 16 | 15 | 2 | 3 | 10 | 7 | 3 | 0.210 |
| 3200 | 19 | 13 | 2 | 8 | 12 | 2 | 2 | 0.138 |
| 3225 | 13 | 14 | 3 | 2 | 12 | 4 | 0 | 0.139 |
| 3250 | 26 | 26 | 2 | 2 | 14 | 2 | 1 | 0.136 |
| 3275 | 22 | 22 | 0 | 0 | 15 | 0 | 5 | 0.128 |

**Mean transfer was −1.2 percentage points**, with nine gains and fifteen losses across 500 paired question attempts. E3200 accounts for the entire net loss. Five sessions are too few to establish a trend. Reward error declined between endpoints while forced submissions increased. Check whether the agent is predicting an increasingly narrow range of behavior.

## What the agent did

- **Agency.** Of 100 recorded submit or skip actions, 63 were forced submits, 22 were voluntary submits and 15 were skips. A submit can keep the same visit open. These counts describe actions rather than distinct visits.
- **Games.** Two of ten submissions were correct. Both correct choices were forced. Voluntary attempts scored zero of two. Historical totals alone would overstate independent success.
- **Writing.** Three voluntary notes were saved. Six forced submissions hit a limit. Quality and subsequent use were not evaluated.
- **Python.** Five voluntary editor executions returned errors. Ten forced submissions did not execute code. There were no separate runPython calls in these sessions.
- **Reading.** Reading had two backward requests and no forward requests. Library had two forward and three backward requests. Web had one webNext action. Navigation requests alone cannot establish that new material was understood. Wikipedia search was unavailable.
- **Conversation.** Three Ollama requests returned successfully and one timed out. Response delivery provides no direct measure of dialogue quality.
- **Media.** Eleven image renders and seven sound renders occurred. No independent quality measure was available for these free actions.
- **Learning.** Eleven absorptions were recorded. Each session produced 65 mature value targets. Neither count measures retained knowledge.

## How to reproduce

Use the local index under `data/sandbox_snapshots` and select epochs 3175 through 3275 at 25-epoch intervals. Verify `summary.comparison.applied`, 320 actions, five updates and a complete retest. Read paired counts from the comparison and check saves in `logs/auto_train.log`. Group steps by page and executed control. Split submissions using `io.forced`, inspect `io.game_result`, `io.note` and `tool_status`, and retain requests that failed. Use session and round together to reconstruct visits. Compare totals with the summary. Never count missing fields in older traces as failures.

**Next decision.** Establish a repeatable breakdown of voluntary behavior before changing rewards or expanding the training pool. Start with Python recovery and the distinction between forced and voluntary game outcomes.
