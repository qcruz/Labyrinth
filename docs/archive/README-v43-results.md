# Historical Labyrinth results

## Historical results

These figures describe earlier runs. See the [session log](../../SESSION_LOG.md) for later experiments and changes to head targets.

### Incremental Training v43 (S77, 20 domains, epoch 315)

Activation-based band fingerprint WM encoding. Split scoring: policy AN (PPO) + scoring AN (CE with replay buffer). Auto-escalation. Sleepstate with consolidation + decomposition + recomposition + forgetting. Persistent WM: ~8.7K nodes, ~47K edges in checkpoint (balloons to ~25K nodes during training due to corpus replenishment).

**PI: 55.8** | 11 at D4+ | 16/20 above random

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|
| Kinship | D8 | 23% | 20% | +3 | 3 | Just escalated |
| GapDetect | D8 | 24% | 20% | +4 | 18 | Marginal |
| ConfCal | D9 | 0% | 20% | -20 | 19 | Dead — over-escalated |
| ReadComp | D9 | 0% | 20% | -20 | 20 | Dead — over-escalated |
| FactsQA | D5 | 24% | 20% | +4 | 23 | Marginal |
| Sequence | D5 | 26% | 20% | +6 | 23 | OK |
| GenTrain | D5 | 21% | 20% | +1 | 12 | Marginal |
| Logic | D5 | 22% | 20% | +2 | 15 | Marginal |
| WordRel | D5 | 23% | 20% | +3 | 33 | Marginal |
| Category | D4 | 22% | 20% | +2 | 36 | Marginal |
| EpiRecall | D4 | 28% | 20% | +8 | 27 | OK |
| Comedy | D3 | 27% | 25% | +2 | 7 | OK |
| Equiv | D3 | 26% | 25% | +1 | 32 | Marginal |
| Fidelity | D3 | 0% | 25% | -25 | 40 | Dead |
| Memory | D3 | 25% | 25% | +0 | 40 | Stalled |
| Analogy | D2 | 29% | 33% | -4 | 43 | Below random |
| SignalRec | D2 | 35% | 33% | +2 | 43 | OK |
| TokenMath | D2 | 37% | 33% | +4 | 35 | OK |
| AdvMath | D1 | 50% | 50% | +0 | 47 | At random |
| WikiComp | D1 | 54% | 50% | +4 | 46 | OK |

**Active controls (14):** optionState, submit, decompose, review, evaluate, absorb, retrieve, generate, focus, suppress, boost, dampen, prune, scatter

### Earlier experiment findings

- **Continual learning**: CLS +63.7pp (S44). 5/7 domains show STRONG CL benefit.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer
- **Zero dilution**: No degradation reported in the tested domains
- **Confidence calibration**: 100% — knows when the WM lacks coverage
- **Gap detection**: 91%+ — identifies which questions it can answer
- **MLP merge transfer**: Weight-averaged scoring MLPs give +5-17pp on fresh training
- **Model-to-model conversation**: Full generate→select→submit pipeline with live Llama dialogue
- **Cooperative behavior**: Tournament dominance at 81.5%, reciprocity emerges at 1000 eps

---

## Environments (67+ total)

See the [environment catalog](../ENVIRONMENTS.md) for domain descriptions.

### Incremental training snapshot (v43, 20 domains)

| Domain | Env Class | Level in v43 |
|--------|-----------|---------------|
| FactsQA | FactsQAEnv | D5 |
| Category | CategoryMembershipEnv | D4 |
| Sequence | SequenceCompletionEnv | D5 |
| TokenMath | TokenMathEnv | D2 |
| Equiv | EquivalenceProofEnv | D3 |
| Kinship | KinshipReasoningEnv | D8 |
| GapDetect | GapDetectionEnv | D8 |
| Memory | MemoryTestEnv | D3 |
| Fidelity | TextFidelityEnv | D3 |
| AdvMath | AdvancedMathEnv | D1 |
| Logic | LogicPuzzleEnv | D5 |
| WikiComp | WikiCompletionEnv | D1 |
| WordRel | WordRelationsEnv | D5 |
| ReadComp | ReadingComprehensionEnv | D9 |
| ConfCal | ConfidenceCalibrationEnv | D9 |
| EpiRecall | EpisodicRecallEnv | D4 |
| SignalRec | SignalRecognitionEnv | D2 |
| Comedy | ComedyRelationEnv | D3 |
| GenTrain | GeneralTrainEnv | D5 |
| Analogy | AnalogyEnv | D2 |

---
