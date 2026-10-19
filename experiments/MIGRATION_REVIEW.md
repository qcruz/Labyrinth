# ControlEnv Migration Review — WM Scale Analysis

**Date:** 2026-10-18
**Context:** All environments migrated to ControlEnv (control tokens only). Post-migration benchmarks show MSI=1.0 (floor) and CLS=-56.3pp. This doc tracks fine-grained scale analysis to identify root causes.

## Problem Statement

After migrating all environments to ControlEnv (AN uses only control tokens, content via optionState), benchmark accuracy collapsed:
- MSI dropped from 4.41 to 1.0
- CLS dropped from +63.7pp to -56.3pp
- Most domains at 0.2% accuracy (random)
- Some domains score 100% at empty WM but 0% with any WM data

The AN was trained on a 242-node WM but evaluated on a 45K-node WM. This analysis tests whether the problem is:
1. **Train/eval mismatch** — AN can learn at scale if trained at scale
2. **Architectural issue** — retrieve→optionState workflow breaks at scale
3. **Signal distribution shift** — WM compact state changes qualitatively at scale

## Methodology

- 8 WM scale points: Empty (0), Partial (~180), Full (~346), Vocab+ (~500), 1K, 5K, 15K, Leading (~45K)
- Fresh AN trained at each scale point (50 eps)
- Eval: 20 eps greedy
- One benchmark at a time — analyze before moving to next

## Results

### 1. FactsQA

| Scale | Nodes | Accuracy | Avg Reward | Avg Steps | Controls |
|-------|-------|----------|------------|-----------|----------|
| Empty | 0 | 0.0% | -128.08 | 400.0 | retrieve:8000 |
| Partial | 180 | 0.0% | -125.91 | 400.0 | retrieve:8000 |
| Full | 340 | 0.0% | -126.06 | 400.0 | retrieve:8000 |
| Vocab+ | 432 | 0.0% | -125.67 | 400.0 | retrieve:8000 |
| 1K | 1005 | 0.0% | -125.11 | 400.0 | retrieve:8000 |
| 5K | 5004 | 0.0% | -100.46 | 400.0 | retrieve:8000 |
| 15K | 15004 | 0.0% | -77.21 | 400.0 | retrieve:8000 |
| Leading | 45808 | 0.0% | -71.01 | 400.0 | retrieve:8000 |

**Finding: The AN never learns to call `optionState`.** At every scale, it spams `retrieve` 8000 times (400 steps × 20 eval eps), hits the step limit, and gets timeout penalty. It never transitions to content selection.

**Root cause:** This is NOT a WM scale problem. The AN has only 2 options (`retrieve` and `optionState`), and with 50 episodes of training it never learns that `optionState` is the path to reward. The `retrieve` action gives small positive rewards (+0.1 per retrieved token), creating a local optimum that the AN exploits instead of exploring `optionState`.

**Interesting:** Reward improves slightly with larger WMs (-128 → -71) because `retrieve` returns more tokens at larger scale, giving slightly more +0.1 bonuses per call. But this actually reinforces the retrieve trap.

**Diagnosis — Iterative investigation:**

**Issue 1: Retrieve positive reward trap (FIXED)**
- All `_do_retrieve()` overrides (base + 12 subclasses) returned `0.1 * len(new_tokens)` — up to +0.5 per call
- Fixed: all now return `-0.1` always (retrieve has a small cost)

**Issue 2: WM context biasing control selection (FIXED)**
- When WM has data, `_build_embedding_parts()` produces non-zero context tensor
- This biased the untrained AN toward whichever control token its random weights preferred
- Fixed: `get_context_tokens()` returns `[]` and `get_problem_tokens()` returns `[]` for control-only steps. Training/eval loops zero the context tensor when `should_zero_context()` is True.

**Issue 3: Fundamental — identical zero inputs for both actions (OPEN)**
- After fixes 1+2, both control tokens have IDENTICAL inputs: zero context + zero option signal
- With zero input, AN policy = purely from bias terms in the transformer layers
- PPO struggles to learn from reward alone when both actions produce the same forward pass
- The two-step nature of optionState (enter → pick content) dilutes reward attribution
- Different AN init seeds produce different outcomes (some learn, some don't)
- This is not a WM scale issue — it's a fundamental control token learning problem

**Key observation:** At ALL WM sizes, the initial 1-episode behavior shows mixed retrieve/optionState usage. The problem is that PPO training CONVERGES to one or the other, and which one wins depends on the random seed.

**Possible solutions to investigate:**
1. **Forced curriculum**: First N episodes always follow retrieve→optionState→content. AN learns from supervised signal, then explores.
2. **Make control tokens distinguishable**: Give each control token a unique learned embedding instead of zero signal — the AN can then learn "optionState embedding → better reward."
3. **Simplify for MC envs**: For environments that only need optionState, remove retrieve from the action space entirely. Retrieve is meaningful for generative tasks but adds complexity for simple MC.
4. **Two-phase step**: Instead of separate control→content steps, make optionState a single compound action that immediately presents content.

### 2. TokenMath

*(pending)*

### 3. Category

*(pending)*

### 4. Sequence

*(pending)*

### 5. Calibration

*(pending)*

### 6. GapDetect

*(pending)*

### 7. TextPred

*(pending)*

### 8. TopicCont

*(pending)*

## Cross-Benchmark Analysis

*(after all benchmarks complete)*

## Recommendations

*(after analysis)*
