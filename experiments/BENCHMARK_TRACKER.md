# Benchmark Tracker

Uniform reporting format: AN + TextGen tested against 3 WM levels per benchmark.
- **Empty WM**: 0 nodes — measures AN capability without knowledge
- **Training WM**: ~350 nodes — the WM used during AN training
- **Leading WM**: 45K+ nodes — full accumulated knowledge

Each entry shows per-benchmark accuracy at all 3 levels, plus overall scores.

---

## Run 001 — 2026-10-17 20:17

**Config**: 200 eps/domain, 30 domains, 40 rounds interleaved
**Training WM**: 242 nodes, 2938 edges (built from teaching data)
**Leading WM**: 45,808 nodes, 2,845,084 edges
**Training time**: 15.5 min | **Benchmark time**: 11.4 min

### Per-Benchmark Accuracy

| Benchmark    | Empty WM | Training WM | Leading WM | Delta (Leading - Empty) |
|--------------|----------|-------------|------------|------------------------|
| FactsQA      |   16.0%  |    100.0%   |    86.0%   |        +70.0%          |
| TokenMath    |    8.0%  |    100.0%   |    98.0%   |        +90.0%          |
| Category     |   16.0%  |    100.0%   |    98.0%   |        +82.0%          |
| Sequence     |   18.0%  |    100.0%   |   100.0%   |        +82.0%          |
| Calibration  |   20.0%  |     48.0%   |    58.0%   |        +38.0%          |
| GapDetect    |   20.0%  |      0.0%   |    54.0%   |        +34.0%          |
| TextPred     |   16.0%  |     28.0%   |    54.0%   |        +38.0%          |

### Summary Scores

| Metric            | Value  |
|-------------------|--------|
| MSI               |  1.81  |
| CLS               | +62.0 pp |
| Mean Empty        | 16.3%  |
| Mean Training WM  | 68.0%  |
| Mean Leading WM   | 78.3%  |
| CL Benefit        | 7/7 domains |

### Analysis

**Strengths:**
- Continual learning signal is strong: 7/7 domains benefit from WM growth
- Core knowledge domains (Math, Facts, Category, Sequence) hit 98-100% with training WM
- Training WM outperforms leading WM on some domains (Facts 100% vs 86%, Math 100% vs 98%) — the large WM introduces noise from its 45K nodes that dilutes retrieval for simple queries

**Weaknesses:**
- MC envs (FactsQA/Category/Sequence) show 45-50% on MSI sweep vs 86-100% on CLS. The MSI benchmark loads the leading WM and runs eval_benchmark differently — the AN struggles with optionState when WM retrieval returns too many neighbors from the large graph
- Calibration regressed from 98.3% to 49-58%. Needs investigation — was not migrated to optionState, so this may be a side effect of interleaved training with new domains
- GapDetect dropped from 69.4% to 44-54%. Similar regression pattern
- AN has zero base competency (all at random with empty WM) — entirely WM-dependent

**Action items:**
- Investigate Calibration/GapDetect regression — compare training curriculum changes
- Address MC env accuracy gap between training WM and leading WM (retrieval noise)
- Consider curriculum weighting for underperforming domains

---
