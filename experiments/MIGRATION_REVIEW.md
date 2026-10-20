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

**Variant Comparison Results (3 seeds × 100 train × 20 eval, Full WM 340 nodes):**

| Variant | Seed 42 | Seed 123 | Seed 999 | Avg | Time |
|---|---|---|---|---|---|
| Baseline | 0.0% | 0.0% | 0.0% | 0.0% | 80.6s |
| V1: Ctrl Embeds | 0.0% | 0.0% | 0.0% | 0.0% | 79.9s |
| V3: Curriculum (30 eps) | 19.7% | 0.0% | 20.4% | 13.4% | 78.2s |
| V4: Compound optionState | 20.2% | 18.9% | 20.5% | 19.9% | 35.6s |

**Analysis:**
- **V1 (embeddings) failed** — one-hot embeddings in the option signal don't break the retrieve trap. The AN still converges to retrieve because the reward gradient is clearer (small negative vs. delayed optionState reward).
- **V3 (curriculum) partially works** — 2/3 seeds learn, 1 seed reverts to retrieve after curriculum ends. The forced episodes create good training signal but don't guarantee the learned policy persists.
- **V4 (compound) is the clear winner** — consistent ~20% across all seeds, 2x faster training. Eliminates the control token learning problem entirely for MC envs by auto-entering optionState.
- **~20% = random on 5-way MC** — the AN reaches content selection but doesn't yet learn to pick correctly. Expected: 100 eps is insufficient for content discrimination, AND context is zeroed (no retrieve → no WM signal on content options).

**Recommended approach:** Implement V4 (compound optionState) for all MC environments. The control step adds no value for MC tasks — retrieve→optionState is a fixed workflow that should be automated. The AN's actual learning challenge is content selection, not control token ordering.

**V4+ (Compound + Auto-Retrieve) — the definitive fix:**

| Variant | Seed 42 | Seed 123 | Seed 999 | Avg | Time |
|---|---|---|---|---|---|
| V4: Compound (no retrieve) | 20.2% | 18.9% | 20.5% | 19.9% | 36.6s |
| **V4+: Compound + Auto-Retrieve** | **89.9%** | **91.0%** | **90.0%** | **90.3%** | 50.8s |

V4 without retrieve = 20% (random on 5-way). The AN reaches content but can't distinguish options because `should_zero_context()` returns True when `_has_retrieved` is False. With auto-retrieve, the WM pulls relevant neighbors into working buffer, context is non-zero, and the AN gets meaningful 12-channel signals per content option. 90% accuracy, consistent across all seeds.

**Conclusion:** For MC environments, the workflow should be: **auto-retrieve → auto-optionState → AN picks content**. The control token step is eliminated. The AN's only learning challenge is content discrimination using WM signal — which is the actual point of continual learning.

**Implementation plan:**
1. Add `compound_mode` flag to ControlEnv base class
2. MC envs (FactsQA, Category, Sequence, etc.) enable compound mode by default
3. Generative envs (TextFidelity, TextProd, etc.) keep full control token workflow
4. The training loop auto-executes retrieve→optionState, AN only sees content steps
5. This eliminates the control token learning blocker for MC while preserving the full control architecture for generative tasks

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
