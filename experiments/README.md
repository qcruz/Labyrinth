# Experiments

## Standard Evaluation Suite

Run these after every training run or significant change:

| Script | What it measures | Runtime |
|--------|-----------------|---------|
| `benchmark_sweep.py` | MSI across all domains (checkpoint eval) | ~8 min |
| `../scripts/measure_cls.py` | CLS — continual learning score (5 WM levels) | ~10 min |
| `lullaby_benchmark.py` | Audio domain baseline (5 audio tests) | ~2 min |
| `streaming_qa_benchmark.py` | StreamingQA — temporal knowledge adaptation | ~5 min |
| `full_loop_benchmark.py` | Full WM+AN+TextGen pipeline (gen vs option) | ~1 min |

```bash
# Quick evaluation
python3 -u -m experiments.benchmark_sweep
python3 -u scripts/measure_cls.py
```

## Benchmark Scripts

These measure specific capabilities and are reusable across sessions:

- `benchmark_sweep.py` — MSI + regression check, JSON logging to `sweep_history.json`
- `creativity_benchmark.py` — Compositional novelty (transitive inference)
- `coherence_benchmark.py` — Text coherence scoring
- `insight_benchmark.py` — Model self-knowledge (calibration, gap detection, etc.)
- `lullaby_benchmark.py` — Audio learning across 5 test types
- `streaming_qa_benchmark.py` — Temporal QA with sequential period absorption
- `image_classification_test.py` — MNIST image classification
- `new_tasks_benchmark.py` — Multi-domain new task evaluation

## Validated Experiments (One-offs, kept for reference)

- `absorption_test.py` — WM absorption fidelity
- `agent_distillation_test.py` — Agent-to-agent knowledge transfer (100% efficiency)
- `co_evolution_test.py` — AN-WM co-evolution (+18.1% targeted vs random)
- `confidence_gate_test.py` — Confidence gating (≥0.7 matches oracle)
- `confidence_extrapolation_test.py` — Write-back on harder domains (+20-29%)
- `cross_domain.py` — Unified WM transfer (+14.4% average)
- `knowledge_exchange_test.py` — Cooperative exchange (+83.4%)
- `trust_tournament_test.py` — Cooperation dominates (81.5%)
- `self_play_test.py` — Self-play dynamics (reputation essential)
- `shuffled_wm_test.py` — AN uses triangulation, not positions
- `scale_merge_test.py` — 20x WM scale merge, zero dilution
- `fidelity_test.py` — Llama absorption fidelity (99% at 3x)
- `wm_an_coupling_test.py` — AN is entirely WM-dependent (19.7% at empty)

## Training & Observation

- `../scripts/train_leading_model.py` — Main training script (all domains interleaved)
- `../scripts/observe_sandbox.py` — Load checkpoint, observe sandbox behavior
- `../scripts/build_leading_wm.py` — Build/rebuild leading WM
- `../scripts/measure_cls.py` — Continual learning score

## History Files

- `sweep_history.json` — MSI benchmark history
- `cls_history.json` — CLS score history
- `fidelity_results.json` — TextFidelity test results
