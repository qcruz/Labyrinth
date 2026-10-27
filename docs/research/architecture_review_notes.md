# Architecture Review Notes

Source: Discussion with ChatGPT, saved for review 2026-10-27.

## Core Architecture (7-step cycle)

1. **Working context** — current input, retrieved info, intermediate results, task objective
2. **Specialized transformer heads** — each evaluates context + candidate actions (context relevance, confidence, novelty, others)
3. **Action network (AN)** — combines head scores + current state into control decision
4. **Control-token execution** — retrieve, enrich, trim, decompose, recombine, generate options, rank, submit, etc.
5. **Result and learning record** — record action, resulting context, outcome, evaluation signals
6. **World-model update** — integrate new knowledge, relationships, action history, evidence
7. **Reset working context and repeat** — start next cycle with updated WM and task state

Key question: what exactly gets cleared at step 7?

## Head × Action Score Matrix

Heads produce per-action scores:

| Candidate action | Context relevance | Confidence | Novelty |
|---|---|---|---|
| Enrich context | 0.70 | 0.55 | 0.90 |
| Trim context | 0.65 | 0.85 | 0.15 |
| Generate query | 0.75 | 0.60 | 0.95 |
| Submit result | 0.80 | 0.90 | 0.10 |

AN policy: π_AN(a | s, S(s)) — probability of action depends on state AND head evaluations.

Important: AN should also get current state / shared embedding, not just scores. Two contexts can produce similar head scores but need different actions.

AN can learn to override individual head preferences when broader task state justifies it.

## Three Types of State

### A. Working context (temporary)
- Retrieved facts, candidate answers, intermediate decompositions, current evidence
- Can be cleared or rebuilt each cycle

### B. Persistent world model (permanent)
- Accumulated knowledge, entity/relationship records, confidence, provenance, gaps, learned structures
- Persists across cycles

### C. Task and execution state (per-task)
- Original objective, current subgoal, actions already attempted, remaining budget, completion status
- Persists until task ends

Critical: context reset, NOT complete state reset. Each cycle reconstructs working context from persistent WM + active task state + recent results.

Fourth thing to maintain separately: **training record** (how decisions performed) vs **world model** (what system learned about environment). Different purposes, shouldn't be conflated.

## Learning Signal

Transition record: (s_t, S_t, a_t, r_t, s_{t+1})
- s_t = state before action
- S_t = head scores
- a_t = selected control token
- r_t = reward / outcome
- s_{t+1} = state after execution

Heads have their own targets:
- Confidence: are predictions reliable?
- Novelty: does state/action reveal new information?
- Context relevance: is information relevant to task?

Important: do NOT train heads to reproduce AN's final decisions. That makes them redundant. They should provide independent, useful information.

## Three Failure Modes

| Failure mode | Cause | Response |
|---|---|---|
| Endless exploration | Novelty keeps favoring new info when task is complete | Include task progress, acquisition cost, learned stopping |
| Repeated operations | Context clearing removes action history | Preserve execution history and unresolved-action state |
| Misleading head scores | One head's scale dominates others | Train heads against distinct targets, evaluate usefulness to AN |

Fourth: WM can accumulate incorrect info. New info should be validated and linked to source.

## Four Interfaces to Formalize

1. **WM → context**: What information is retrieved for current cycle?
2. **Context + candidates → heads**: What does each head evaluate?
3. **Head scores + state → AN**: How are evaluations converted to control decision?
4. **Action + result → learning system**: How are knowledge updates and training signals recorded?

## Open Question: Head Architecture

Are heads transformer modules with attention over context/WM, or small scoring networks on shared transformer representations?

- Former: each head has capacity to learn its own context interpretation
- Latter: cheaper, easier to isolate experimentally

Current Labyrinth implementation: heads are small scoring networks (Linear→ReLU→Linear→Sigmoid) on shared transformer option token outputs. This is the "latter" approach.
