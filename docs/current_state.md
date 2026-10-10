# Labyrinth — Current State

Last updated: 2026-10-10

## What Is This?

Labyrinth is a continual learning system built from scratch in Python. It pairs two components: a **World Model** that stores knowledge, and an **Action Network** that learns to use that knowledge to make decisions. The key idea is that knowledge and reasoning are architecturally separated — the World Model grows without limit and never forgets, while the Action Network learns how to read and act on whatever knowledge exists.

## How Does the World Model Work?

The World Model is a token co-occurrence graph. It has no neural network weights and no backpropagation — it's a pure data structure. When you feed it a sequence of tokens (like `["France", "has_capital", "Paris"]`), it creates nodes for each token and edges between tokens that appear near each other. Over time, the graph accumulates a web of associations.

The breakthrough mechanism is **triangulation**. When the Action Network faces a question like "What is the capital of France?", the World Model finds all stored sequences containing "France" and "has_capital", checks which answer candidates appear in those same sequences at the right positions, and returns relevance scores. The correct answer lights up; the wrong ones don't.

This works because of a **positional sequence inverted index** — the World Model remembers not just which tokens appeared together, but where in the sequence each token was. This lets it match structural patterns, not just co-occurrence.

The current state tensor is 89 dimensions and includes blended relevance scores, match confidence, edge affinity between context and options, and context coverage metrics.

## What Can It Do?

The system currently handles four domains, all feeding into a single unified World Model:

**Math (95.3%)** — Addition and subtraction. The World Model is taught examples like `7 + 3 = 10`, and the Action Network learns to pick the right answer from five choices. It generalizes to unseen number combinations at 96.5% accuracy — better than its performance on the numbers it trained on.

**Facts (81.1%)** — Relational knowledge (capitals, continents, elements, taxonomy). Given "France has_capital ?", it picks Paris. Multi-hop reasoning works too: given "What country is Paris in?", it can discover the France-Paris link as a pivot and use it.

**Text (49.5%)** — Fill-in-the-blank prediction from real Wikipedia text. Given a sentence with a word removed, it picks the correct word from five options.

**Image Classification (47.4%)** — MNIST digit recognition. Images are tokenized into a 3x3 grid of stroke-density patches, producing sequences like `[r0c0:2, r0c1:0, ..., r2c2:3, digit:7]`. The World Model learns which patch patterns correspond to which digits. Currently tested on 5-digit classification (digits 0-4).

## What Just Happened?

The cross-domain unified World Model experiment confirmed the most important architectural property: **domains don't interfere with each other**. A single World Model trained on all four domains simultaneously performs equal to or better than separate single-domain models on every task. Math accuracy actually jumped from 63% to 95% in the unified model — the extra structure from other domains helps, not hurts.

The graph sizes are additive (374 unified nodes vs ~396 total across singles), meaning tokens from different domains occupy their own neighborhoods without collision. Cross-modal transfer was also observed: image classification improved by 13% when the World Model was expanded with data from all domains, not just images.

## What Has Been Proven?

- **Generalization over memorization**: The system scores higher on novel, never-seen-before inputs than on its training data. This is the opposite of overfitting.
- **Knowledge expansion without retraining**: You can add new knowledge to the World Model and the Action Network immediately benefits — without retraining. This is the core continual learning property.
- **Triangulation, not shortcuts**: A shuffled World Model test proved the Action Network reads triangulation scores, not memorized positions or embeddings. When relevance scores are zeroed out, accuracy collapses to random (20%).
- **Multi-hop reasoning**: The system discovers intermediate concepts (pivots) from its own knowledge graph and chains them. Facts QA improved by 20% with multi-hop.
- **Cross-domain coexistence**: Four domains in one World Model with zero interference and strong positive transfer.
- **Co-evolution**: A feedback loop where the Action Network's failures drive targeted World Model expansion outperforms random data by 18%.

## Architecture Overview

```
Tokens in (any domain)
        |
        v
  +-----------+
  | World     |  Pure data structure. No backprop.
  | Model     |  Nodes = tokens, Edges = co-occurrence
  | (Token    |  Sequence index = positional inverted index
  |  Graph)   |  Grows without limit, never forgets
  +-----------+
        |
        | 89d compact state tensor
        | (relevance, confidence, affinity, coverage)
        v
  +-----------+
  | Action    |  Small MLP (actor-critic)
  | Network   |  Trained via PPO
  |           |  Reads WM state, outputs decisions
  +-----------+
        |
        v
  Action (pick answer, move, classify)
```

## The Core Challenge: Model Insight

The project's identity is developing **model insight** — the Action Network's meta-knowledge of its own World Model. "In-sight" literally: can the AN see into its own knowledge store?

Three insight benchmarks have been established (all currently at random baseline):
- **Context Recall**: Can the AN retrieve information it just observed? (18%)
- **Topic Continuation**: Can it maintain topical coherence? (23%)
- **Confidence Calibration**: Does it know when it doesn't know? (21%)

The long-term goal is self-directed WM editing: the AN generates internal sequences to deepen its own WM in areas it finds useful, then uses that enriched knowledge to answer better. This is an internal chain of thought — not prompted, but self-motivated.

## Format Generalization (Recent Breakthrough)

The World Model's triangulation was position-locked — it could only retrieve knowledge when the query matched the exact positional structure of the teaching data. Two innovations broke through this:

**Suffix matching**: When full positional match fails, `_positional_intersect()` tries progressively shorter suffixes of the context, each remapped to start at position 0. For an analogy query like "France has_capital Paris :: Germany has_capital ?", the suffix "Germany has_capital" matches at positions 0,1 — exactly how the fact was taught. The WM now produces perfect signal (correct answer uniquely highest) for format-mismatched queries in 100% of test cases.

**Multi-format teaching**: The same knowledge is taught in multiple positional layouts. Days aren't just taught as `[Monday, followed_by, Tuesday]` — they're also taught as raw ordered sequences `[Monday, Tuesday]`, `[Monday, Tuesday, Wednesday]`, `[Monday, Tuesday, Wednesday, Thursday]`. This gives the suffix matcher diverse access paths: a query like "Monday, Tuesday, Wednesday, ?" can match the 4-token window and find Thursday at the expected position.

Results: Sequence completion jumped from 20% to **80.7%** (+61.2%). Analogy went from 20% to **57.7%** with extended training. Category membership reached **100%**. No regression on any existing domain.

## What's Next?

1. **Model insight** — Get the insight benchmarks above random. Build training data for context recall and confidence calibration. Develop gap detection and directed learning environments.
2. **AN → WM write** — Extend the action space so the AN can write sequences to the WM (additive only). Self-directed attention and internal reasoning.
3. **Format generalization** — Improve retrieval processing so the AN can access knowledge regardless of query format. Transformer head, learned query reformulation.
4. **Conversational ability** — Build incrementally through sub-skill benchmarks. When insight + recall + topic tracking reach 60%+, prototype interactive chat.

## Tech Stack

- Python 3.11+, PyTorch, NumPy, Pygame, Matplotlib
- No external RL libraries — everything built from scratch
- ~20 source files, 12 environments, 5 data generators

## Numbers at a Glance

| Metric | Value |
|---|---|
| World Model nodes (unified) | 374 |
| World Model edges (unified) | 7,400 |
| State tensor dimensions | 99 (6 signal channels per option) |
| Domains validated | 4 (math, facts, text, image) |
| Total environments | 12 |
| Best single-domain accuracy | 95.3% (math, unified WM) |
| Average unified accuracy | 65.2% |
| OOD generalization | 96.5% |
| Novel composition accuracy | 100% |
| Cross-domain transfer | +14.4% average vs baselines |
| Insight benchmark average | 20.8% (floor — all at random) |
