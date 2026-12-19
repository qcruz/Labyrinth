# Continual learning loop

Historical baseline from December 18. The [reflection experiment](2026-12-19-internal-replay.md) followed this baseline. See [starting examples](../experience-pretraining.md) for the current approach.

## Baseline

Epochs 5030–5129 in the training history had 13 exact, 1,689 partial and 14,298 missed answers. Target detection reached 10.64% while exact accuracy was 0.081%. In the last ten completed sandbox comparisons, target hits rose by 16 in total over 1,000 paired questions. Eight sessions improved, one tied and one declined. Each session draws its own panel, so long-term retention remains unknown.

## Default cycle

1. Auto-train starts a ten-epoch process with the last checkpoint. Every five cycles it requests 30 new GenTrain passages. TextProd refreshes from available local sources on load. The other feeds depend on their upstream producers. During database maintenance, a sample of retired questions can return while curated exclusions stay retired. Retry age starts over and lifetime results remain.
2. Sleep runs before training, consolidating and pruning the graph under the configured node and directed-edge budgets. These are ceilings. The compact policy input packs a subset of the graph at each decision.
3. Once at least 50 new training epochs have accumulated since the last reflection, sleep rebuilds examples from the current graph on a disposable copy. Set reflection_enabled to false in dashboard/config.json to skip this step. Checkpoints hold up to 32 shortest observed safe routes across distinct prompts and 64 source-labelled ranking questions. Prompt copies, generated media and forced action demonstrations are excluded. Ranking labels can come from questions the agent missed. Offline library weights remain separate.
4. For each network, require six usable training prompts and two held-out prompts, split by prompt hash. Recheck that action routes still give exact answers. Try one SGD step at 0.001 with gradient norm capped at 0.5. Keep it only when held-out loss decreases and top-choice hits hold or improve. This small check measures replay quality, with no independent guarantee of transfer. PPO optimizer history continues unchanged.
5. Draw 10% fresh, 20% uniformly by source, 50% in the current tier and 20% from the full pool. Empty buckets fall back to the full pool. Weight nonfresh draws toward fewer attempts. Existing tiers rank historical target hits. Advance after two consecutive ten-epoch windows with at least 100 eligible current-tier attempts each and at least 20% voluntary exact answers. Exclude media and prompt copies. Tiers end at ten.
6. TextProd uses 3.5 for exact answers. For partial hits use 3 × (target characters / output characters)^α, ignoring whitespace. Misses earn −1 and empty misses −1.5. Retain excess character and action costs. At epoch boundaries α starts at 0.5, reaches 1 after 16,000 new answers and stops at 2 after 48,000. The schedule starts on adoption of this checkpoint format. Dashboard history preserves the original broad hit count.
7. Every 25 epochs, the sandbox uses learned reward relative to predicted rate and changes in the value forecast. The predictor learns from intrinsic observations. Paired answer labels are evaluation only. Completed sessions persist even with a negative transfer score. Save and repeat.

## Next experiment

Fork the same starting checkpoint with reflection enabled and disabled. Match training budgets and evaluate on frozen unseen prompts stratified by source, with prompt-copy cases separate. Measure exact accuracy, extra characters, source coverage, reward per action and the number of accepted updates. For sandbox attribution add a no-sandbox control and retest immediately and 25 epochs later, before further sandbox updates. Keep panel answers out of the reward loop. Compare graph sizes only after establishing the learning baseline.

## Isolated verification

A one-epoch TextProd run from a copy of E5125 recorded 1 exact, 18 partial and 141 misses. It saved 64 ranking recipes. Manually invoking reflection on that copy produced 40 usable ranking prompts. Held-out loss moved from 10.6581 to 10.6512 and the scoring update passed. No policy routes qualified. This checks the mechanism only. The original checkpoint was untouched.
