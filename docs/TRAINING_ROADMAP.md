# Training Roadmap — Difficulty Progression

Historical difficulty plan from Session 77. Use the [project roadmap](../ROADMAP.md) for the current experiment and priorities.

Last updated: S77 (2026-11-22)

---

## Skill Dependency Map

Difficulty levels introduce new cognitive demands that force the AN to use its tools differently.

### Tier 1 — Foundation (D1-D5)
- **Skills**: optionState → submit workflow, WM signal discrimination
- **What the AN learns**: Pick the right answer from WM-scored options
- **Format**: Structured/formatted questions allowed
- **All 20 active domains** operate at D1-D5

### Tier 2 — Natural Language (D6-D8)
- **Skills**: Handle varied phrasing, disambiguate without structural cues
- **New demand**: Questions in natural language, no formatted relation tokens
- **Domains reaching this tier**: Kinship D8, GapDetect D8

### Tier 3 — Generative (D9)
- **Skills**: generate produces content, review evaluates it
- **New demand**: Output must be *produced* via TextGen, not just *selected*
- **Domains reaching this tier**: ConfCal D9, ReadComp D9 (both dead — escalated too fast)

### Tier 4 — Precise Generation (D10)
- **Skills**: Exact TextGen match required
- **No domain has reached this tier successfully**

---

## Current Training State (Epoch 315, v43)

### Domain Levels

| Domain | Level | RunAvg | Trend | Key Issue |
|--------|-------|--------|-------|-----------|
| WikiComp | D1 | 54% | OK | Needs corpus data in WM |
| AdvMath | D1 | 50% | Flat | At random baseline |
| TokenMath | D2 | 37% | OK | Above random |
| SignalRec | D2 | 35% | OK | Pure AN task (no WM) |
| Analogy | D2 | 29% | Bad | Below random — scoring bias? |
| Comedy | D3 | 27% | OK | At D3 cap |
| Equiv | D3 | 26% | Flat | Identity D1 added |
| Memory | D3 | 25% | Stalled | At random for D3 |
| Fidelity | D3 | 0% | Dead | Needs de-escalation |
| Category | D4 | 22% | Marginal | Echo-match D1, taxonomy reinforcement |
| EpiRecall | D4 | 28% | OK | Above random |
| FactsQA | D5 | 24% | Marginal | Above random but thin |
| Sequence | D5 | 26% | OK | Simplified D1 (single next token) |
| GenTrain | D5 | 21% | Marginal | Barely above random |
| Logic | D5 | 22% | Marginal | |
| WordRel | D5 | 23% | Marginal | |
| Kinship | D8 | 23% | ? | Just escalated (3 eps) |
| GapDetect | D8 | 24% | Marginal | |
| ConfCal | D9 | 0% | Dead | Needs de-escalation to D1 |
| ReadComp | D9 | 0% | Dead | Needs de-escalation to D1 |

### Domains Needing Intervention
1. **ConfCal D9, ReadComp D9**: Dead at 0%. De-escalate to D1 on next checkpoint rebuild.
2. **Fidelity D3**: Dead at 0%. De-escalate to D1.
3. **Memory D3**: Stalled at random. May need D1 simplification or WM structure investigation.
4. **Analogy D2**: Below random. Scoring AN may have bias.
5. **AdvMath D1**: At exactly random (50% with 2 options). No learning signal.

---

## Difficulty Escalation Design

### Simplified D1 Levels (Added S77)

| Domain | Old D1 | New D1 | Purpose |
|--------|--------|--------|---------|
| Sequence | 3-token sequence completion | Single next token (A→B, 1→2) | Minimal pattern for WM signal |
| Equiv | Direct equivalence (10=7+3) | Identity match (5=?→5, distractor ≥5 away) | Echo-match baseline |
| Category | Same-domain distractors | Echo-match (apple fruit ?→apple, distant distractors) | Answer literally in context |

### Full Difficulty Progression

| Domain | D1 | D2 | D3 | D4+ |
|--------|----|----|----|----|
| **FactsQA** | Simple facts | Multi-hop | Inference, 3-hop | NL (D6+), TextGen (D9+) |
| **Category** | Echo-match | Same-domain basic | All membership types | All questions |
| **Sequence** | Single next token | Pair next token | Triple sequence | Arithmetic steps, cross-domain |
| **TokenMath** | Add ≤10 | +sub ≤20 | +mul ≤30 | Complex expressions |
| **Equiv** | Identity (5=?→5) | Simple arith (1-10) | Direct equivalence | One-hop, T/F, cross-op |
| **Memory** | WM-known ordering | Random sequence recall | All ordered domains | Longer sequences (D4-5), NL (D6-8), Hardest NL (D9-10) |

### Escalation Rules
- Running avg ≥ random + 10pp for 3+ episodes → escalate
- **Issue (S77)**: Threshold too permissive — domains escalate then can't perform. Consider requiring 5+ episodes or adding de-escalation.
- New domains always start at D1
- Difficulty levels are cumulative mixes: D2 = 50% D1 + 50% D2 questions
- Option counts: D1=2, D2=3, D3=4, D4+=5

---

## Control Token Usage Patterns

### Observed (Epoch 315)

Top controls by frequency across all domains:
1. `optionState` (~900-1500/epoch) — dominant, as expected
2. `submit` (~400-480/epoch) — core workflow
3. `absorb` (~150-430/epoch) — heavily used
4. `generate` (~10-130/epoch) — moderate
5. `retrieve` (~5-60/epoch) — light use
6. `suppress` (~5-280/epoch) — variable
7. `dampen` (~20-100/epoch) — noise?
8. `evaluate` (~5-60/epoch) — light
9. `boost` (~2-56/epoch) — noise?
10. `focus` (~2-55/epoch) — noise?
11. `decompose` (~1-9/epoch) — minimal
12. `review` (~1-50/epoch) — minimal
13. `prune` (~1-15/epoch) — noise
14. `scatter` (~1-30/epoch) — noise

**Key observation**: boost, dampen, prune, scatter are used but show no correlation with accuracy improvement. They consume steps without clear benefit. Candidates for removal.

### Ideal Workflow by Task Type

| Task | Ideal Pattern | Currently Observed |
|------|--------------|-------------------|
| Simple MC | optionState → submit | Yes — core workflow works |
| Hard MC | retrieve → optionState → evaluate → submit | Partial — retrieve light |
| Generative | retrieve → generate → review → submit | Minimal — generate underused |
| Learning | absorb → (continue task) | Yes — absorb heavily used |

---

## Training Configuration

- **Rotation**: 3 random domains per epoch from pool of 20
- **Controls**: 14 active (see ARCHITECTURE_SPEC.md)
- **TextGen**: Loaded from leading_model.pt, available to ALL domains
- **Checkpoint**: `incremental_v43_ctx_only.pt`, saved every 5 epochs
- **Current epoch**: 315
- **WM**: Persistent, ~8.7K nodes/47K edges in checkpoint. Balloons to ~25K during training.
- **Sleepstate**: Between 10-epoch blocks. Consolidation + decomposition + recomposition + forgetting.
- **Corpus replenishment**: 200 random sequences every 15 epochs (**primary WM bloat source**)
