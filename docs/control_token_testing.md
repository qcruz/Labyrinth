# Control Token Testing Framework

## Design Principle

Every control token is an identifiable transformation on node activation and/or edge data. This makes it possible to track what transformations are used, unused, or missing from the agent's repertoire.

## Transformation Categories

| Category | Transform | Active Controls | Shelved |
|----------|-----------|----------------|---------|
| **Removal** | Zero/reduce specific node activations | suppress, dampen, gate, isolate | focus, prune |
| **Enrichment** | Activate new nodes via edge traversal | decompose, rephrase, probe, spread | retrieve, boost, amplify |
| **Re-weighting** | Rescale activations based on edge/topology | converge, equilibrate, contrast | sharpen, normalize |
| **Propagation** | Spread activation to neighbors | spread | retrieve, boost, sweep |
| **Query** | Read WM state into buffer/activation | query_direct, query_compare, query_sequence, query_edge | query_rank |
| **Buffer I/O** | Move data between buffer and activation | writeTop, writeText, appendText, clearText, readActivation, readFiltered | writePivot, writeSequence, sampleBuffer |
| **WM Write** | Modify WM graph structure | absorb | absorbSelective, absorbWeak |
| **Generation** | Call TextGen | generate | generateConstrained |
| **Workflow** | Control flow | submit, optionState | skip, rewind |
| **Combo** | Multi-step operations | refine, probe, contrast | amplify, sweep |

## A/B Testing Protocol

### How to Test New Controls

1. **Implement** the control in `control_env.py` with `_do_<name>()` method
2. **Add to ENABLED_CONTROLS** in `train_incremental.py`, removing an equal number of low performers
3. **Run for 100 epochs minimum** to get stable usage data
4. **Measure:**
   - Usage % (all-time proportional)
   - Whether it appears in successful rounds (used before correct submits)
   - Whether accuracy changes after introduction
   - Head alignment changes (esp. confidence and reward separation)

### How to Compare Controls

For A/B testing, swap controls in matched pairs:
- Replace one low-performer with one new control
- Run 200 epochs
- Compare: did the new control get more usage? Did accuracy improve?
- If new control < 0.5% after 200 epochs, shelve it
- If new control > 1.0% after 200 epochs, keep it

### Current A/B Tests

#### S86: equilibrate + spread (replacing absorbSelective + sampleBuffer)

**Hypothesis:** The AN benefits from edge-informed activation transforms more than from absorption variants and random exploration.

**equilibrate** — Rescale each activated node by its mean edge weight to other activated nodes. Strongly connected nodes in the active set get boosted, weakly connected get reduced. Category: Re-weighting.

**spread** — 1-hop propagation from top-5 strongest activations only, weighted by edge strength. Targeted expansion from peaks, unlike the shelved indiscriminate `retrieve`. Category: Propagation.

**Controls removed:** absorbSelective (0.2%), sampleBuffer (0.2%)

**Controls retained (low but kept for observation):** absorbWeak (0.3%), query_rank (0.3%), writePivot (0.3%), writeSequence (0.3%), generateConstrained (0.3%), rewind (0.3%)

**Tracking:** Compare all-time % of equilibrate and spread against the replaced controls after 200 epochs. Success = either exceeds 1.0%.

## Shelved Controls History

| Control | Shelved | All-Time % | Reason |
|---------|---------|-----------|--------|
| skip | S83 | — | No-op, never useful |
| focus | S83 | — | Replaced by isolate |
| sharpen | S83 | — | Replaced by gate |
| normalize | S83 | — | No distinct signal |
| scatter | S83 | — | Random noise, no value |
| retrieve | S84 | 2.7% | Indiscriminate spreading, replaced by probe/spread |
| amplify | S84 | 0.4% | gate+boost combo, neither component popular |
| sweep | S84 | 0.7% | retrieve+suppress combo, retrieve abandoned |
| prune | S84 | 0.2% | Edge deletion — violates additive-only principle |
| boost | S84 | 0.3% | Indiscriminate spreading, replaced by spread |
| absorbSelective | S86 | 0.2% | Absorb variant, never differentiated from absorb |
| sampleBuffer | S86 | 0.2% | Random exploration, no targeted value |

## Future Candidates

Controls to consider when gaps are identified:

- **Invert** — Activate well-connected but currently-inactive nodes. Explores "what the AN hasn't looked at yet." Category: Enrichment.
- **Rank-compress** — Replace activation values with rank order (uniform spacing). Removes magnitude bias. Category: Re-weighting.
- **compareOptions** — Run scoring head on content options, write top-scored to buffer. Bridges evaluate-then-decide. Category: Query.
- **anchor** — Lock specific activated nodes so they survive decay/suppress. Category: Removal (inverse).
