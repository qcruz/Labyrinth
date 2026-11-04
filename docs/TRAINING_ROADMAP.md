# Training Roadmap — Difficulty Progression

Last updated: S56 (2026-11-03)

---

## Skill Dependency Map

Difficulty levels aren't just harder questions — they introduce new cognitive demands that force the AN to use its tools differently.

### Tier 1 — Foundation (D1)
- **Skills**: optionState → submit workflow, WM signal discrimination
- **What the AN learns**: Pick the right answer from WM-scored options
- **Domains**: FactsQA, Category, Sequence, TokenMath, Equiv, Kinship, Memory, GapDetect

### Tier 2 — Context Manipulation (D2)
- **Skills**: retrieve enriches context, decompose breaks problems, absorb stores info selectively
- **New demand**: Answers require information NOT in the initial context — must be retrieved or decomposed
- **Domains**: Multi-hop FactsQA, transitive Equiv, multi-hop Kinship, multi-step TokenMath

### Tier 3 — Generation + Evaluation (D3)
- **Skills**: generate produces content, review evaluates it, multi-generate → compare → select
- **New demand**: Output must be *produced*, not just *selected*
- **Domains**: LlamaConvo, TextProd, FactsGen, MathGen, word problems

### Tier 4 — Transfer + Self-Direction (D4+)
- **Skills**: Absorb info in one domain that improves another, initiate own topics/goals
- **New demand**: Cross-domain transfer, autonomous learning
- **Domains**: LlamaConvo D3-D5, goal-oriented SelfNoise

### Cross-Domain Reinforcement

| Skill | Trained By | Reinforced By | Transfers To |
|-------|-----------|---------------|-------------|
| WM retrieval | FactsQA, Category | Kinship, Equiv | All domains |
| Multi-hop reasoning | Kinship D2, Equiv D2 | FactsQA D2 | LlamaConvo (topic depth) |
| Selective absorption | LlamaConvo D2 | CoopAcq, SourceEval | WM quality everywhere |
| Generate + select | LlamaConvo D1 | TextProd, FactsGen | Any generative task |
| Self-evaluation | TextReview, GapDetect | LlamaConvo D3 | Confidence calibration |
| Context building | retrieve in all | decompose in hard | LlamaConvo (prompt engineering) |

---

## LlamaConversation

| Level | Exchanges | Absorb | Seed | Reward Signal | Goal |
|-------|-----------|--------|------|---------------|------|
| **D1** | 3 | auto | hello | content submitted + length bonus + different-content bonus | Learn generate → select → submit mechanics |
| **D2** | 5 | AN-controlled | hello | WM growth (0.1/node + 0.01/edge) + base 0.3 | Learn to absorb useful info from Llama |
| D3 | 7 | AN-controlled | hello | WM growth + mini-benchmark delta after convo | Learn to absorb info that improves OTHER domains |
| D4 | 10 | AN-controlled | empty | All D3 + model must initiate topic from nothing | Full autonomous conversation |
| D5 | unlimited | AN-controlled | empty | Sustained WM growth rate over time | Long-form knowledge acquisition |

### Status
- **D1**: Implemented and training (S56). 100% accuracy. Model generates full responses via TextGen, selects from multiple options via MLP scoring, submits to Llama. 3 exchanges per episode.
- **D2**: Implemented and training (S56). 80-100% accuracy. AN must decide when to absorb. Reward tracks WM node/edge growth per exchange. Composite accuracy: submit AND (generated OR absorbed).
- **D3-D5**: Designed, not yet implemented.

### Key Mechanics
- `generate` calls TextGen with `"format a response from this context:" + context`, produces complete response string
- Multiple `generate` calls accumulate response options (multi-gen selects trending up: 3→6 per epoch)
- `optionState` selects one full response from available options via MLP scoring (spread: -0.8 to +1.3)
- `submit` sends selected response to Llama, Llama replies naturally (no grading prompts)
- `absorb` (D2+) AN-controlled, writes Llama content to WM. Auto-observe disabled in D2+ so growth only from absorb.
- `retrieve` pulls less-common WM nodes into context (random sample, sorted by edge count ascending — outliers first)

### Key Observations (S56)
- TextGen produces science-heavy fragments regardless of topic (corpus-limited)
- MLP discriminates between generated responses (not flat scoring)
- Generate trending up over training (21→36 per epoch)
- Retrieve trending up (8→23 per epoch)
- WM grows 150-500 nodes per epoch during D2 conversation

---

## Standard Domains

### Current Training (all at D1 except SelfNoise D3)
- FactsQA, Category, Sequence, TokenMath, Equiv, Kinship, GapDetect, Memory, SelfNoise

### Difficulty Escalation Plan

| Domain | D1 (Foundation) | D2 (Context Manipulation) | D3 (Generation/Transfer) |
|--------|-----------------|--------------------------|-------------------------|
| **FactsQA** | Simple facts: "Paris is capital of ?" → France | Multi-hop: "Capital of country bordering Spain to north ?" → Paris | Inference from partial info, 3-hop chains |
| **Category** | Single membership: "Which is a fruit?" | Multi-category: "Which is both a fruit AND tropical?" | Hierarchical: "Which belongs to the broadest category?" |
| **Sequence** | Simple patterns: days, months, numbers | Longer sequences, skip patterns | Pattern composition: interleaved sequences |
| **TokenMath** | Basic ops: "3 + 5 = ?" | Multi-step: "3 + 5 - 2 = ?" (requires decompose) | Word problems: "A store has 12 apples, sells 5..." (requires generate to parse) |
| **Equiv** | Direct equivalence: "10 = 7 + 3" | Transitive chains: "if A=B and B=C then A=C" | Cross-domain: "half a dozen = 6 = 2×3" |
| **Kinship** | Direct relations: "Alice's mother is ?" | Multi-hop: "Alice's mother's brother is ?" | Inverse + compositional: "Who is Alice to Bob?" |
| **GapDetect** | Single gap: pick 1 answerable question | Multiple gaps: rank questions by answerability | Contextual: answerability changes based on prior absorbs |
| **Memory** | Short recall: 3-item sequence ordering | Longer sequences: 5-7 items, temporal queries | Interference resistance: recall despite distractors |
| **SelfNoise** | Free exploration (D1-D3 already exist) | Directed exploration: find specific WM regions | Goal-oriented: maximize novel WM node discovery |

### What Each Difficulty Level Demands

**D1 → D2 transition** requires:
- `retrieve` before answering (context too sparse without it)
- `decompose` for multi-step problems
- `absorb` for retaining useful information across exchanges

**D2 → D3 transition** requires:
- `generate` for producing answers (not just selecting)
- `review` for evaluating generated quality
- Cross-domain knowledge (facts help with reasoning, conversation helps with facts)

### Escalation Rules
- New domains always start at D1
- Escalate to D2 only after reviewing D1 results and user confirmation
- D2 = 50% D1 + 50% D2 questions (cumulative mix)
- D3 = 33% each level
- D2 readiness threshold: sustained >40% at D1 (not just peak)

---

## Control Token Usage by Domain Tier

| Control | Tier 1 (D1) | Tier 2 (D2) | Tier 3 (D3) | Notes |
|---------|-------------|-------------|-------------|-------|
| optionState | Primary | Primary | Secondary | Always needed for MC selection |
| submit | Primary | Primary | Primary | Always needed |
| retrieve | Optional | Essential | Essential | D2 requires context enrichment |
| decompose | Optional | Useful | Essential | Multi-step problems need decomposition |
| review | Rare | Useful | Essential | D3 generation needs quality check |
| evaluate | Optional | Useful | Useful | Narrows answer field |
| absorb | Available | Essential | Essential | D2+ requires selective learning |
| generate | Unused in MC | Unused in MC | Essential | Only matters for generative tasks |

### Potential Future Control Tokens
- **`compare`** — Present two options side-by-side, pick better one (tournament-style selection from many generates)
- **`edit`** — Modify current output buffer (swap/insert/delete tokens — refine generated text)
- **`focus`** — Narrow context to specific subset before generate/retrieve

---

## Training Configuration

- **Interleaved rotation**: 3 random domains per epoch from full pool of 11
- **All 8 controls active**: optionState, submit, decompose, review, evaluate, absorb, retrieve, generate
- **TextGen**: Loaded from leading_model.pt, available to ALL domains
- **Checkpoint**: `incremental_v17.pt`, saved after each batch, resumable
- **Current epoch**: 227
- **WM**: Enriched base (~393 nodes), grows to 1700+ during conversation training
