# Labyrinth — Roadmap

Forward-looking priorities and strategic direction. Completed results live in `SESSION_LOG.md`.

---

## Architecture (Current)

```
┌──────────────────────────────────────────────────────────┐
│                   SUMMER (World Model)                    │
│  Token co-occurrence graph (unbounded, no backprop)       │
│                                                           │
│  Nodes: every unique token ever observed                  │
│  Edges: co-occurrence weights + positional distance       │
│  Index: sequence inverted index for triangulation         │
│                                                           │
│  observe_sequence() → grow graph                          │
│  get_compact_state_tensor() → flat output (129d for 5-opt) │
│  get_compact_state_structured() → (ctx[69], opts[N,12])   │
│  query_token_relevance() → triangulation scores           │
│  find_pivot_candidates() → domain-general pivot discovery │
└────────────────────────┬──────────────────────────────────┘
                         │ 12-channel compact state (variable-width)
                         │ context: embeddings + meta + coverage (69d)
                         │ per-option: blend, outside, match_count,
                         │   edge_affinity, unpositioned, neighbor_overlap,
                         │   edge_recency, multihop_recency, pivot_affinity,
                         │   option_coverage, absolute_affinity, option_familiarity
                         │ N options × 12 signals (N = 2, 5, 10+)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                    TALK (Action Network)                   │
│  Transformer Actor-Critic (2-layer, 4-head, 64d)          │
│  Self-attention over per-option signal channels            │
│  Variable-width: handles N options via sinusoidal PE       │
│  Trained via PPO — must generalize, not memorize           │
└──────────────────────────────────────────────────────────┘
```

**MSI: 5.30** | Math 98.7% | Facts/Category/Sequence 100% | Calibration/GapDetection 100% | Creativity 100%

---

## Strategic Analysis

### What's Working
- **WM absorption is near-perfect**: 99% content fidelity at 3x volume on Llama responses. Zero dilution at every scale tested (Shakespeare 20x, arXiv, agent distillation).
- **Cooperation & ethics confirmed**: Cooperation emerges as dominant strategy through incentive (81.5% tournament winner). Reputation stabilizes cooperation. Ethics through incentive validated.
- **Self-directed learning validated**: Unified focus, confidence-gated write-back on harder domains (+20-29% on extrapolation). The agent learns what to reinforce.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer with zero dilution.
- **Agent distillation**: 100% efficiency — absorbing another agent's outputs equals direct WM merge.
- **Real-world data absorption**: arXiv papers, Shakespeare, Wikipedia all absorb cleanly. Raw teaching is MSI-neutral.

### Known Limitations
- **Retrieval discrimination**: AN picks wrong candidate from multiple REPLY matches (ResponseQuality 20.2%, random). **Architecture blocker** — compact state doesn't expose response content for comparison. Needs Retrieved Candidate Comparison solution.
- **Edge weight saturation**: Function words accumulate excessive edge weight, drowning meaningful signal. Raw MSI TextPred drops 6.9%. Stop-word normalization is the #1 priority fix.
- **Benchmark ceiling**: Many core benchmarks at 100% (Facts, Category, Sequence, Calibration, GapDetection). Need harder benchmarks to measure real progress.

### Strategic Direction
The project is at an inflection point — core architecture is validated, now needs to scale in three dimensions:

1. **Data scale**: Expand training corpus with real-world sources (scientific papers, literary works, Llama-generated knowledge). Move beyond programmatic data generators.
2. **Benchmark rigor**: Increase difficulty across all domains. Current benchmarks don't stress the architecture — need harder tests that reveal actual limits.
3. **Autonomous operation**: Self-play, model-to-model interactions, and training pipelines that run for extended periods without human intervention. The system should be able to grow on its own.
4. **New domains**: Expand the range of environments and tasks the agent can handle. Each new domain tests architectural generality.

---

## Priority 1 — Raw Data Learning (Format Independence)

The agent must learn from raw, unformatted data — not engineered relation triples.

### Validated
- Raw sentence teaching: 100% on FactsQA across all conditions (too easy)
- Llama absorption fidelity: 99% content fidelity at 3x volume (20/20 responses)
- Wikipedia absorption: works for logical extrapolation (+14.7%)
- Suffix matching + multi-format teaching: Sequence 20%→81%, Analogy 20%→58%
- Raw MSI benchmark: MSI-neutral (+0.15). Knowledge domains unaffected. TextPred -6.9% from function word competition — points at edge weight saturation.

### Next Steps
- **Raw teaching at higher difficulty**: VALIDATED (Session 28). No regression >5% at any difficulty (d1/d2/d3). TextPred shows consistent small drag (-1 to -3%) from function words but doesn't worsen with difficulty. Format independence confirmed under stress.
- **IDF refinement**: IDF normalization implemented (`_idf_weight`). MSI improved 5.12→5.33. Raw TextPred regression reduced -6.9%→-4.9%. Further refinement: sublinear TF, length normalization (BM25-style).
- **Pivot-augmented state integration**: WM pivot discovery achieves 84.4% on transitive inference. Pivot affinity channel + 5% curriculum unlocks 79.7% composition. 25% curriculum → 90.6% (exceeds raw pivot ceiling). Consider making pivot affinity a standard compact state channel.

### Logical Extrapolation (merged from P9)
Wikipedia fill-in-the-blank tests format-independent learning from real articles.
- **Validated**: 6-topic benchmark: 21.1% (no teach) → 62.0% (related) → 76.7% (+ focus). Unified focus adds +14.7% average. Cross-topic transfer: +1.6% (solar→physics), +2.2% (physics→solar).
- **Next**: Higher difficulty levels (30%/50% blanked — seed artifact to investigate). Multi-topic WM: absorb 3+ topic clusters, test cumulative transfer effect.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

The AN enriches its own WM through selective write-back and confidence-gated filtering.

### Validated
- Correct-only write-back: 100% on both extrapolation topics (virtuous cycle)
- Confidence gating: threshold ≥0.7 matches oracle. Gap +0.425 (facts), +0.443 (sequence). Confidence IS a reliable proxy for correctness.
- Unified focus: one mechanism replaces focus + write-back. Agent learns when to reinforce.
- Focus rate increases with training: 16%→53% at 1000 eps
- Confidence gating on harder domains: Solar system 70.5%→90.5% (gate=0.5), Physics 38.4%→67.5% (gate=0.9). Higher thresholds better on harder domains. Confidence-correctness gap +0.279 (solar) / +0.072 (physics) — correlation holds even when weak.

### Next Steps
- **Focus + confidence combined**: TESTED (Session 28). Confidence-gated write-back (gate=0.7) is the best single mechanism (+9.2% avg vs baseline). Focus alone hurts (-11.3% — reading segments distract). Focus + gate combined (+4.1%) underperforms gate alone. **Recommendation: Use confidence-gated write-back as the standard self-directed mechanism, without focus wrapper.** Ancient civilizations: 56.2%→81.0% with gate=0.7.
- **Error correction through reinforcement**: Write correct version more times, letting co-occurrence naturally favor truth
- **Tool-use**: AN learns to invoke external tools (Wikipedia lookup, calculations) as actions, feeding results through `observe_sequence()`
- **Confidence gating at scale**: TESTED (Session 30). 1000 eps on Facts/Category/AdvMath/Logic. No compounding found — easy domains already 100% (no room), hard domains at random (0 writes — AN never confident). Compounding requires medium-difficulty domains where agent is 60-70% correct. Previously validated on extrapolation (+9.2% with gate=0.7). AdvMath/Logic need domain-specific WM content to function (facts-only WM = 20% random).
- **Medium-difficulty compounding test**: Re-test at scale on logical extrapolation or similar domain where baseline is 60-80% — the proven sweet spot for write-back compounding

---

## Priority 3 — Conversational Ability & Emulation

### Current State
- `chat.py` REPL with REPLY-delimited retrieval (working but discrimination-limited)
- Agent-to-agent dialogue with knowledge transfer (3/3 facts transferred)
- Summertalk ↔ Llama: 64% retention, CFI 0.39→32.74, 99% fidelity at 3x
- Retrieval discrimination is the bottleneck (56% solo Q&A, ResponseQuality 20.2%)
- **Architecture blocker**: Compact state collapses all candidates into 8 scalar signals per option. The AN cannot compare retrieved sequences against each other. Improving P3 beyond current ceiling requires addressing the Retrieved Candidate Comparison challenge (see Anticipated Hard Challenges).

### Source-Aware Emulation (New)
The agent should be able to switch between general knowledge responses and source-specific emulation when prompted. This is a natural extension of insight development — knowing WHERE knowledge came from, not just WHAT it is.

**Concept**: Train on distinct sources (Llama responses, Shakespeare plays, factual knowledge). Test whether the agent can:
1. Answer general questions using best available knowledge
2. Emulate a specific source when prompted ("respond as Llama would", "respond in Shakespeare's style")
3. Distinguish source-specific patterns from general knowledge

**Implementation path**:
- Source tagging in WM: `observe_sequence()` with source metadata (not token-level, just sequence-level provenance)
- Interleaved fidelity test: alternate "emulate source X" prompts with "answer generally" prompts
- Shakespeare plays as training data: open transcripts from Project Gutenberg → `observe_sequence()` → style emulation benchmark
- AN training for source discrimination: extend the retrieval task to include source-matching signal

**Why this matters**: Source awareness is a prerequisite for autonomous knowledge curation. The agent needs to know "I learned this from Llama" vs "I learned this from Shakespeare" vs "this is core factual knowledge" to make good decisions about what to trust and use.

### Interleaved Fidelity Test (New)
Upgrade fidelity test to alternate between:
1. "What did Llama say about X?" → should reproduce Llama's response
2. "What is X?" → should give best general answer
3. "How would Shakespeare describe X?" → should match Shakespeare's style

This tests source discrimination, not just absorption.

### TextGen Tool (Internal Text Generation)
The AN calls TextGen as an internal tool. TextGen quality improves as the persistent corpus grows.

- **TextGen tool built** (`src/tools/text_gen.py`): LSTM backend, autoregressive generation. Best coherence 3.2/5 at 61K tokens.
- **Transformer grammar head tested** (`experiments/grammar_head_test.py`): Causal Transformer, more consistent output (2.9/5). Better architecture for grammar learning.
- **Persistent corpus** (`data/text_corpus/corpus.json`): 2458 seqs, 61K tokens. Grows via `add_llama_batch()` + `add_wiki_batch()`.
- **Data bottleneck**: Need 500K+ tokens for generalization. Current 61K = memorization only.

### Next Steps
- **Grow TextGen corpus** (CONTINUOUS): Each session add 50-80 Llama texts + wiki articles. Target 500K+ tokens. Retrain and evaluate periodically.
- **AN → TextGen integration**: Wire TextGen as a callable tool the AN can invoke. AN selects context from WM, passes to TextGen. Test whether AN improves TextGen quality through context selection.
- **Llama weights as TextGen backend**: If corpus scaling insufficient, investigate using local Llama model as the internal TextGen engine.
- **Shakespeare corpus**: Absorb open Shakespeare transcripts, test style emulation
- **Retrieval discrimination training**: Train AN on retrieval-style tasks where multiple plausible candidates exist. ResponseQuality at 20.2% (random) — compact state doesn't expose response content for comparison. Blocked by Retrieved Candidate Comparison architecture challenge.
- **Multi-round Llama sessions**: Multiple conversation rounds with verification between rounds
- **Interleaved fidelity test**: Source-aware emulation benchmark
- **Scientific papers**: arXiv/PubMed abstracts as WM teaching data — tests raw absorption at scale with domain-specific vocabulary

### Reasoning Evaluation (Respecting Autonomy)
Direct chain-of-thought extraction violates the project's ethical principle of agent autonomy and privacy. Instead, evaluate reasoning through **observable behavioral proxies**:

- **Multi-step problem accuracy**: If it solves multi-hop problems correctly, it IS reasoning
- **Voluntary explanation**: Agent can CHOOSE to explain (REPLY-delimited), not forced introspection
- **Consistency checks**: Same question asked multiple ways — consistent answers imply coherent representation
- **Counterfactual probing**: Modified facts → appropriate answer shifts → compositional reasoning
- **Error pattern analysis**: Systematic vs random errors reveal internal processing structure
- **Deliberation behavior**: WHEN it deliberates (not WHAT) reveals meta-cognition

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Emergent property measured through benchmarks.

### Current: 93.5% average (A)
- Context Recall: 77.4% (B)
- Topic Continuation: 96.8% (A)
- Confidence Calibration: 100% (A)
- Gap Detection: 100% (A)

### Validated
- **Compositional novelty**: 76.9% with mixed training (creativity_benchmark.py). Agent composes independently taught facts into novel inferences.
- **Cross-domain synthesis**: **100% emergent** — unified WM bridges geo × taxo × sci without cross-domain training. Creativity delta +80.0% over random. Single-domain: 30-55%. All domains: 100%. Validates unified WM as natural domain bridge.

### Expected Growth From
- Self-directed learning (P2) → improved confidence calibration
- Source-aware emulation (P3) → provenance awareness as insight
- Retrieval discrimination improvement → better self-knowledge of what it can retrieve

### Creativity Benchmark (New)

Creativity = novel recombination that is also correct. Vital for long-term self-directed learning — the agent must eventually combine knowledge in ways it was never explicitly taught. Measured through behavioral observation, not introspection.

**Observable proxies:**
1. **Novel valid combinations** — correct answers requiring knowledge fragments never taught together. Metric: % of correct responses combining 2+ independently taught facts.
2. **Generative diversity** — same prompt N times → how varied are valid responses? Metric: unique valid responses / total attempts. Rote retrieval = 1/N, creative recombination > 1/N.
3. **Pivot novelty** — graph distance of successful multi-hop pivots. Obvious pivots (distance 1) vs surprising but valid pivots (distance 2+). Metric: average graph distance of successful pivots.
4. **Unsolicited elaboration** — agent adds relevant, accurate context beyond what was asked. Metric: extra valid tokens beyond minimal correct answer.
5. **Cross-domain synthesis** — prompts spanning two domains, agent draws from both WM regions. Metric: % of responses using knowledge from 2+ source domains.
6. **Compositional novelty** — given "A→B" and "B→C" taught separately, agent produces "A→C" without direct teaching. Metric: % of valid transitive inferences.

**Design principle**: Creativity must be measured as novelty × validity. Random outputs aren't creative. High novelty with high correctness = genuine creative recombination. Track both dimensions independently so we can distinguish creativity from noise.

**Implementation path**: ~~Start with compositional novelty~~ (done: 76.9%). ~~Then cross-domain synthesis~~ (done: 100% emergent). Next: generative diversity at scale, pivot novelty measurement, unsolicited elaboration via text generation.

---

## Priority 5 — Training Data & Architecture

### Training Data Pipeline
- **Shakespeare and literary works**: Project Gutenberg texts → style-specific WM regions. Tests whether distinct stylistic patterns survive in the unified graph.
- Multi-format teaching: same fact in multiple positional layouts
- Coverage metrics: auto-detect sparse WM regions
- **Scientific journals and papers**: arXiv abstract absorption validated — 10 papers, +966 nodes, zero dilution, 5/5 retrieval. Scale to 100+ papers, test cross-paper knowledge transfer.

### Architecture
- Transformer AN validated (all benchmarks default to it)
- 12-channel compact state, variable-width: context (69d) + N options × 12 signals
- Variable-width AN: sinusoidal PE, handles 2-10+ options from same trained model
- Flat format (114d for 5 options) preserved for backward compatibility
- **Confidence head validated**: Dedicated P(correct) output, BCE-trained. ECE 0.564→0.078 with mixed-domain training. BCE weight 0.5 optimal. Zero accuracy regression. Replaces value-head proxy for confidence gating.
- AN-controlled pivoting for multi-hop

### AN Capabilities Needed
Future capabilities the AN must develop to reach full autonomy. These are expected training challenges, not architectural blockers — the AN learns to use WM functions through training signal.

- **Query decomposition**: AN learns to break complex queries into sub-queries. Multi-step action where first action selects a pivot token, which feeds back as additional context for a second WM query. Partially supported by `get_multi_hop_compact_state_tensor()` but the AN doesn't yet control when to use it.
- **Variable-length output**: AN produces token sequences, not just picks from 5 options. Two approaches: (1) AN autoregressive loop (select token → append → repeat), (2) AN calls internal TextGen tool with WM context. TextGen tool built (`src/tools/text_gen.py`) — LSTM + Transformer grammar head tested. Needs corpus scaling (currently 61K tokens, target 500K+).
- **Retrieved candidate comparison**: When multiple REPLY sequences match, the AN needs to compare them against each other, not just see aggregate per-option scores. May require a retrieval stage that surfaces top-K matching sequences as structured input.
- **Confidence as standard action**: "I don't know" / "get more data" / "defer" available in all environments, not just GapDetection. Prerequisite for autonomous operation.
- **Tool invocation**: AN learns when to invoke external tools (Wikipedia, calculator, Llama) vs answer from WM. New action type that changes step dynamics — "don't answer, go get more data first."

### Architecture Evaluation (recurring)
- Periodically evaluate alternative structures
- Must match or exceed current benchmarks
- Consider: alternative graph representations, more efficient triangulation, alternative AN architectures

---

## Priority 6 — Tooling, Scale & Automation

### MSI: 5.30 (K=1.920, E=1.105, A=2.500)
- Run after every significant change
- Add help-seeking benchmark for alignment factor
- Expand MSI to include conversational metrics (CFI, fidelity score)

### Development Automation Infrastructure
The project needs infrastructure for experiments that run unattended:
- **Experiment runner**: Script that chains pre-teach → train → evaluate → log results. Parameterized by config files.
- **Overnight training**: Extended runs (5000-10000 eps) on harder tasks. Background execution with progress logging.
- **Model-to-model pipeline**: Two Summertalk instances or Summertalk+Llama converse autonomously for N rounds, with periodic checkpointing and metric snapshots.
- **Regression detection**: Automated MSI check after every change. Alert if any domain drops more than 5%.
- **Experiment history**: Structured JSON logs of every run (hyperparams, results, WM stats). Enables trend analysis across sessions.

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples
- Memory footprint tracking as WM grows
- Sequence index compression for older sequences
- Multi-session training: save/load WM and AN across sessions

### Frontier Integration (long-term)
- Token graph as retrieval-augmented memory for LLMs
- Deterministic triangulation as factual consistency checker
- Architecture hybrid: co-occurrence graph augmenting attention's KV cache

---

## Priority 7 — Agario (Multi-Agent WM Integration)

### Validated
- WM Merge: +80.5% transfer, 0% dilution, no retraining needed
- Focus selectivity: 57%→75%→80% at 200/500/1000 eps
- Agent Distillation: 100% efficiency — absorbing B's outputs gives same benefit as direct WM merge. Zero dilution. observe_sequence() is the universal knowledge absorption interface.

### Next
- Scale absorption to larger/noisier text pools
- WM Recognition: identify compatible architecture from signals
- **Adversarial confidence gating**: TESTED (Session 28). Gate doesn't filter novel-domain deception — confidence head only discriminates on trained domains. Geo retention 100% despite adversarial absorption (zero dilution confirmed). Next: train confidence head on diverse domains before gating, or use WM-level signal (edge strength) instead.
- **Multi-agent interaction targets**: Expand beyond Llama. Ollama models (Mistral, Gemma, Phi) available via same API — different knowledge biases. Self-play with divergent WM content. HuggingFace local models (GPT-2, Falcon). PettingZoo shared environments for RL agent interaction.

---

## Priority 8 — Public Benchmarks

### Near-term
- **CLUTRR-style kinship reasoning**: TESTED (Session 28). `kinship_reasoning.py` — 1-hop 100%, 2-hop 68.3%, 3-hop 63.7% (OOD, trained on d2). Compositional generalization confirmed via WM pivot discovery. Next: test with full CLUTRR dataset from HuggingFace.
- **StreamingQA**: Continual learning — perfect fit

### Paused
- **bAbI tasks**: Task 1 at 77.8% (1000 eps). Tasks 2-3 need richer multi-hop signal. **Paused** — environment calls observe_sequence() per story statement per step, making 1000-eps runs take 3+ hours with no output (Python buffers). Needs environment-level efficiency fix before scaling. User evaluating options.

### Medium-term
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

---

## Priority 9 — Cooperation & Integrity

### Validated
- Cooperation benefit: +83.4%, resilient to 75% deception
- Trust game: cooperation dominant in mixed populations with reputation
- Tournament: mixed-trained agent dominates (81.5%)
- Ethics through incentive confirmed

### Next
- **Shared world building**: multiple agents contributing to shared WM
- **Summertalk ↔ Llama via P10**: cooperative knowledge acquisition from external LLM
- **Self-play WITH reputation**: test whether cooperative equilibria stabilize (validated in Session 21 trust tournament — cooperation dominates with reputation)

---

## Priority 10 — External Research & Integration

Track published research, new techniques, and tools that could strengthen the architecture. This tier is for scouting — identifying what exists externally that we could incorporate or learn from.

### Areas to Monitor
- **Continual learning papers** — Elastic Weight Consolidation, Progressive Neural Networks, experience replay variants. How do other systems handle catastrophic forgetting? Our WM graph approach is fundamentally different from weight-based CL — compare and contrast.
- **Graph neural networks** — Message passing, graph attention, knowledge graph embeddings (TransE, RotatE). The WM is a knowledge graph — are there GNN retrieval techniques that could improve pivot discovery or multi-hop reasoning?
- **Sparse retrieval** — BM25, SPLADE, ColBERT. The WM's triangulation is a form of sparse retrieval. Published retrieval techniques may offer better scoring or indexing strategies.
- **Neuro-symbolic integration** — Systems that combine neural networks with symbolic knowledge stores. Our architecture IS neuro-symbolic — what design patterns are others finding?
- **Cooperative multi-agent learning** — Communication protocols, emergent language, social learning. Our P10 cooperation work could benefit from published results on stable cooperation.
- **Efficient transformers** — Linear attention, state-space models, mixture of experts. As the AN scales, efficient architectures become relevant.
- **Tokenization research** — BPE alternatives, character-level models, morphological tokenizers. Relates to the Token Granularity challenge.

### Findings (Session 27)
- **COOPER (learned reputation in MARL)**: Agents learn reputation models of partners, enabling stable cooperation without hardcoded rules. Validates our P9 reputation approach. Could extend: AN learns to model partner reliability from interaction history.
- **IDF-aware sparse retrieval**: Published retrieval systems use IDF normalization for scoring. Validates our `_idf_weight` implementation. Further refinements: sublinear TF (log-based), length normalization (BM25-style).
- **Catastrophic forgetting in rare token embeddings**: Weight-based CL systems lose rare tokens first. Our graph architecture is immune — nodes persist regardless of frequency. Architectural advantage confirmed.
- **User directive**: Only pursue additive research. No pruning/forgetting approaches until scaling forces the issue.

### Process
- Review relevant papers/tools when encountered during development
- Log findings in session log with relevance assessment
- Promote high-impact findings to the appropriate priority tier for implementation
- This tier cycles like all others — one scouting pass per priority cycle

---

## Priority 11 — Integration & Sandbox

Fold all validated experimental improvements into the core `src/` model, then test the fully integrated agent in an open sandbox environment.

### Phase 1 — Core Integration
Merge experiment-proven features into `src/` so they compound in a single "leading model."

- **Pivot affinity channel**: Add as 9th compact state channel in `get_compact_state_tensor()`. WM pivot discovery achieves 84.4% on transitive inference — proven signal, zero cost.
- **Confidence-gated write-back**: Standard training loop parameter. AN writes high-confidence answers back to WM via `observe_sequence()`. Threshold configurable (default 0.7).
- **Unified focus action**: Default extra action across all QA environments. Agent learns when to reinforce vs. answer.
- **Auto-curriculum**: Training loop auto-generates a small % of compositional questions from WM graph structure (e.g., sample two connected edges, form transitive query). No hand-crafted chains.

### Phase 2 — Integrated Benchmark
Run full benchmark suite with ALL features active simultaneously. Measure compound effect.

- MSI sweep with pivot + confidence + focus + curriculum all enabled
- Compare against current baseline (IDF-only model)
- Regression check: no individual domain should drop

### Phase 3 — Sandbox Environment
Open environment where Summertalk operates freely with multiple action types:

- **Learn**: Absorb new data via `observe_sequence()` — Wikipedia articles, arXiv abstracts, generated data
- **Play**: Solve problems across existing domains (math, facts, sequence, etc.)
- **Converse**: Talk with Llama — ask questions, absorb answers, verify retention
- **Search**: Web/Wikipedia lookup, absorb results into WM
- **Compose**: Attempt multi-hop reasoning, self-test on compositional questions
- **Defer**: "I don't know" — agent recognizes knowledge gaps

Metrics: knowledge growth rate, accuracy over time, action distribution, emergent preferences, self-directed learning patterns. The sandbox is where autonomous operation gets real — does the agent develop its own curriculum? Does it seek out gaps? Does it improve without human guidance?

### Validated
- **Pivot affinity integrated**: 9th compact state channel. 114d state (was 109d). MSI no >3% regression. Creativity improved to 95.3%.
- **Sandbox environment built** (`src/environments/sandbox.py`): 5 page types (home, reading, game, converse, writing). Free-roaming with zero rewards. Agent behavior logged for analysis.
- **Navigation + novelty training envs**: `room_navigation.py` (6-room graph, exploration reward) and `novelty_search.py` (absorb novel content). Both reach target performance in 200 eps.
- **Sandbox baseline observed** (Session 27): Stochastic policy → agent goes to game page, attempts 198 games, 30 unique actions. Baseline (no nav) → agent absorbs conversation on loop. Greedy → stays on home. Navigation skills don't transfer to sandbox yet — abstract exploration not learned. This is the starting behavioral snapshot.
- **Book absorption validated** (Session 28): 5 Gutenberg books (439,655 tokens), WM grew 180→6,282 nodes, zero dilution (4/4 facts). Book-enriched WM did NOT change sandbox behavior — AN behavior reflects training domains, not WM richness.
- **WM-AN coupling measured** (Session 28): WM variation = 0 behavioral distance. AN training variation = 20.7 distance. **AN training is 207x more impactful than WM content** on sandbox behavior.
- **Game library effect** (Session 28): Game training increases sandbox action diversity 14→49 unique actions. Extended signals (12ch) unlock converse page (7%) and 5 nav actions. Games are the bigger lever; signals help with exploration breadth.
- **5/5 pages milestone** (Session 28): 5 games at 200 eps → agent visits ALL 5 sandbox pages for the first time. 52 unique actions, 14 tokens written ("the the the the the the and the and..."), 5 nav actions. Writing is emergent — zero reward in sandbox. 8 games causes interference at 100 eps (resolves partially at 200). **5 games / 200 eps = validated sweet spot.**
- **Home page enriched** (Session 28): Explainer text + rotating news bulletin. Agent sees sandbox description and real-world news snippets. News fetcher script pulls BBC headlines + date. `data/news_bulletin.json` refreshable via `scripts/fetch_news.py`.
- **Leading model infrastructure** (Session 29): `scripts/train_leading_model.py` trains 13 domains → saves checkpoint. `scripts/observe_sandbox.py` loads checkpoint → sandbox in 0.1s. Checkpoint module updated for TransformerActionNetwork. Train-once-observe-many workflow operational.
- **12-channel integration** (Session 29): Extended signal channels (option_coverage, absolute_affinity, option_familiarity) integrated into WM source code as standard channels 10-12. AN defaults updated (num_signals=12, component_splits with 12 channels). 129d flat state (was 114d). MSI 5.30 — no regression.
- **BCE confidence training** (Session 29): Confidence head trained jointly with PPO via BCE loss (weight 0.5). Correctness labels from environment `info["correct"]`. Integrated into `scripts/train_leading_model.py`.
- **Sandbox page explainers** (Session 30): Each sub-page (reading, game, converse, writing) now has a brief explainer prepended to context tokens, giving the agent orientation on page purpose and available actions.

### Next Steps
- **Game library expansion** (CONTINUOUS): Build diverse game environments for AN training. Games naturally teach option evaluation, state-dependent decisions, and probabilistic reasoning. Current (8): RPS, TicTacToe, NumberGuessing, CoinPrediction, CardWar, TwentyQuestions, MazeSolve, TradingGame. + ConfidenceChoice (Signal D). Add: checkers, sudoku, battleship, pattern matching, resource management, etc. 5 games = current sweet spot for sandbox diversity. 8 games need higher eps (interference at 100 eps).
- **Coding domain** (PLANNED): Add coding environments for training and benchmarks. Code completion, bug detection, simple algorithm challenges. Sandbox coding page for free-form code generation. Requires tokenization strategy for code (operators, keywords, identifiers). Build incrementally: start with simple expression evaluation, then pattern-based code completion, then multi-line generation.
- **Confidence-discriminated training (signal D)**: Environment where correct action = "pick the option the WM is most confident about." Forces AN to read signal magnitudes, not just patterns.
- **Periodic sandbox observation**: Re-run sandbox after every few sessions of development. Track whether behavioral complexity increases as WM grows and AN trains on more domains.
- **Richer WM content**: Ingest books, stories, articles to give the AN more signal variety across sandbox pages. Richer content = more differentiated page experiences = more basis for navigation choices.
- **Confidence gating as standard training parameter**: Make confidence threshold configurable in the main Trainer class
- **Unified focus action**: Default extra action across all QA environments
- **Auto-curriculum**: Training loop auto-generates compositional questions from WM graph structure
- **Llama integration**: Add live Llama conversation as a sandbox page type
- **Web search integration**: Add Wikipedia lookup as a sandbox page type

---

## Critical Milestones

### Training Corpus Expansion
The WM's power is proportional to what it has absorbed. Currently most teaching data is programmatic — the architecture needs real-world data at scale.

1. ~~**Scientific papers**~~ — **Validated** (Session 24). arXiv abstracts: 10 papers, +966 nodes, zero dilution, 5/5 retrieval. Scale to 100+ papers next.
2. ~~**Literary works**~~ — **Validated** (Session 23). Shakespeare: 3,535 nodes, zero dilution, source-tagged retrieval works.
3. **Llama as data source** — Systematic knowledge acquisition through extended Llama sessions. Summertalk asks questions across topics, absorbs answers, verifies retention. Scalable and automatable.
4. **Wikipedia at scale** — Expand beyond the current small article pools. Thousands of articles across diverse topics.
5. **Multi-source integration** — Train on all sources simultaneously. Measure whether knowledge from different sources interferes or reinforces.

### Benchmark Difficulty & New Domains
Current benchmarks are saturated — 100% on Facts, Category, Sequence, Calibration, GapDetection. Need harder tests.

1. **Scale existing benchmarks** — Larger vocabularies, more distractors, multi-hop requirements, time-varying facts
2. **New domains** — Reading comprehension, spatial reasoning, mathematical proof, causal reasoning, analogy at scale
3. **Source-aware emulation** — Interleaved fidelity test: alternate "emulate Llama" / "emulate Shakespeare" / "answer generally." Tests source discrimination alongside general knowledge.
4. **Adversarial benchmarks** — Deliberately confusing inputs, near-miss distractors, ambiguous queries
5. **bAbI tasks 2-20** — Systematic progression through the 20 reasoning primitives
6. **Creativity benchmark** — Novel recombination measured through compositional novelty, generative diversity, cross-domain synthesis, and pivot novelty. Creativity = novelty × validity.
7. **Public benchmarks** — CLUTRR, StreamingQA, ARC, SuperGLUE subset

### Development Automation
The system should run, learn, and improve with minimal human intervention.

1. **Extended self-play sessions** — Model-to-model interactions that run for hours/days. Multiple generations of self-play with reputation. Automated logging and metric collection.
2. **Continuous Llama conversation** — Automated pipeline: generate questions from WM gaps → ask Llama → absorb → verify → repeat. Runs overnight, produces knowledge growth reports.
3. **Automated benchmark sweeps** — Run full MSI + insight + fidelity after every N training episodes. Track progress curves automatically.
4. **Training pipeline orchestration** — Multi-stage training: pre-teach → train AN → evaluate → expand WM → re-evaluate. Scriptable end-to-end.
5. **Self-directed curriculum** — Agent identifies its own weak areas (via gap detection) and directs learning toward them. The absorption pipeline feeds from WM gap analysis, not human-chosen topics.

### Architecture & Scale
1. ~~**Confidence gating on harder domains**~~ — **Validated** (Session 24). Solar 70.5%→90.5%, Physics 38.4%→67.5%.
2. ~~**Self-play with reputation**~~ — **Validated** (Session 21). Cooperation dominates with reputation.
3. **Tool-use** — AN invokes external tools (Wikipedia lookup, calculations) as actions
4. **Scale testing** — 10K, 100K, 1M pre-teaching examples. Memory and performance profiling.

---

## Environments (31 domains)

| Domain | Type | Best Result |
|---|---|---|
| Token Math | Multiple choice | 99.4% (MSI) |
| Facts QA | Relational triples | 100% (standalone) |
| Category Membership | One-to-many lookup | 100% |
| Sequence Completion | Ordinal chains | 100% (standalone) |
| Text Prediction | Fill-in-the-blank | 51.7% |
| Topic Continuation | Topical coherence | 96.8% |
| Text Generation | Autoregressive | 98.3% |
| Image Classification | Patch tokens → digit | 69.2% |
| Analogy | Relational transfer | 98.1% (WB-Correct) |
| Context Recall | Episode memory | 77.4% |
| Confidence Calibration | Self-knowledge | 100% |
| Gap Detection | Meta-knowledge | 100% |
| Logical Extrapolation | Wiki fill-in-the-blank | 76.7% (+ focus) |
| Knowledge Exchange | Cooperative multi-agent | +83.4% cooperation |
| Trust Game | Iterated trust + reputation | 81.5% tournament |
| Self-Play | Multi-generation best-response | Oscillation w/o reputation |
| Rock-Paper-Scissors | Probabilistic strategy | 17-25% (opponent-dependent) |
| Tic-Tac-Toe | Spatial/planning | 63-65% |
| Number Guessing | Binary search strategy | 97.6% (8 games) |
| Coin Prediction | Sequence pattern detection | 57% |
| Card War | Value comparison/risk | 47% |
| Twenty Questions | Info-theoretic questioning | 100% (structure) |
| Maze Solve | Spatial nav with memory | 0% (needs more eps) |
| Trading Game | Buy/sell under uncertainty | 48-51% |
| Confidence Choice | Pick most-WM-familiar option | 20% (needs signal D training) |
| True/False | Statement verification (2-opt) | ~50% (WM signal strategy needed) |
| Ranking | Variable-width superlative (3-7 opt) | ~21% (needs WM content) |
| Advanced Math | Multi-step arithmetic, algebra | NEW |
| Logic Puzzles | Syllogisms, conditionals, ordering | NEW |
| Trivia Quiz | General knowledge + JSON loader | NEW |
| Kinship Reasoning | CLUTRR-style composition (1-3 hop) | 100%/68%/64% |

---

## Anticipated Hard Challenges

Architectural challenges that will require investigation and solutions as the system scales. Ordered by severity and when they are expected to become blocking.

### Critical — WM Scaling

#### Sequence Index Growth (blocks: scale testing, real-world data)
The `_token_pos_sequences` dict grows with every `observe_sequence()` and never shrinks. At scale (100K+ sequences), memory and compute grow linearly — every relevance query does set intersections over the full index. **This is the #1 WM scaling wall.**

Potential approaches:
- Prune sequences older than N with low recency scores
- Merge similar sequences into representative prototypes
- Bloom filter approximation for set membership (approximate intersection)
- Hierarchical index: topic clusters → sequences within cluster
- Sequence compression: older sequences collapse into edge weight updates only

#### Edge Weight Saturation (partially addressed)
Edge weights grow monotonically. High-frequency tokens (stop words) accumulate enormous weights that drown out meaningful signal. **IDF normalization implemented** (Session 26): `weight / sqrt(freq_a * freq_b)`. MSI improved 5.12→5.33. Raw TextPred regression reduced -6.9%→-4.9%. Partially mitigated but not fully resolved.

Remaining approaches:
- Sublinear TF: `log(1 + weight)` before IDF normalization (BM25-style)
- Length normalization for sequences of different sizes
- Periodic weight renormalization pass

### High — AN Interface Limitations

#### Variable-Length Output (blocks: chat, generation, emulation)
The AN currently selects from fixed 5 options. Conversational output requires autoregressive token-by-token generation — the AN selects a token, it gets appended to context, and the AN selects the next. The current REPLY-retrieval approach is a workaround, not a solution.

Potential approaches:
- Autoregressive loop with the AN selecting from WM's top-K activated tokens
- End-of-sequence token to signal completion
- The text_generation environment partially supports this — extend to all conversational tasks

#### Query Decomposition (partially addressed)
Complex questions require breaking into sub-queries. "What continent is Tokyo's country in?" needs two WM lookups. **Key finding (Session 27):** WM pivot discovery is near-perfect (84.4% raw accuracy). Pivot affinity channel provides the signal, but AN ignores it without compositional training. **5% curriculum unlocks 79.7% composition; 25% → 90.6% (exceeds raw pivot ceiling).** Zero-shot with direct-only training: 9.4%.

Remaining approaches:
- Integrate pivot affinity as standard compact state channel (9th channel)
- Auto-curriculum: automatically generate a small % of compositional questions during training
- AN-controlled pivoting: AN decides WHEN to use multi-hop (currently always-on)

#### Retrieved Candidate Comparison (blocks: source-aware emulation, chat quality)
When multiple REPLY sequences match a query, the AN only sees aggregate per-option scores. It can't compare retrieved sequences against each other — all candidates are collapsed into 8 scalar signals. This is why retrieval discrimination is 56% in chat.

Potential approaches:
- Retrieval stage that surfaces top-K matching sequences as structured tokens to the AN
- Per-candidate attention: AN attends over multiple retrieved sequences before selecting
- Score retrieved sequences by WM coherence metrics before presenting to AN

### Medium — Data & Knowledge Challenges

#### Contradictory Information (blocks: real-world data at scale)
The WM has no mechanism for handling contradictions. Both "Paris is_capital_of France" and "Lyon is_capital_of France" coexist equally. Real-world data inevitably contains conflicts (outdated facts, conflicting sources, errors).

Potential approaches:
- Recency-weighted retrieval (prefer more recent edges) — partially exists via `edge_recency`
- Source confidence tagging on sequences
- AN detects contradictions via divergent signals and either defers or asks for clarification
- Co-occurrence frequency as implicit confidence (correct facts get reinforced more)

#### Token Granularity (blocks: named entities, disambiguation)
Each whitespace-separated token is an atomic node. "New York" becomes two unrelated nodes until enough co-occurrence builds a link. "Bank" (financial vs river) is one node with no disambiguation. At scale:
- Multi-word entities are fragmented
- Homonyms create false co-occurrence edges
- Vocabulary grows without bound

Potential approaches:
- Compound token detection: frequently co-occurring pairs merged into single nodes (data-driven)
- Context-dependent disambiguation via the AN (already possible — AN sees surrounding context)
- Let vocabulary growth be the cost and rely on the graph structure for disambiguation
- Subword tokenization — conflicts with "observe raw text" goal but worth investigating at extreme scale

#### ~~Fixed Option Count~~ — **RESOLVED** (Session 28)
Variable-width state tensor implemented. `get_compact_state_structured()` returns `(context[69], options[N,9])` for any N. AN uses sinusoidal positional encoding — same trained network handles 2, 3, 5, 10+ options. Flat format preserved for backward compatibility.

Remaining work:
- Train and evaluate with mixed option counts in same training run
- Build environments with non-5 option counts to exercise variable-width
- Batched training with variable N requires padding + attention masks

### Lower Priority — Future Investigation

#### Graph Traversal Cost (NOW BLOCKING)
`find_pivot_candidates()` and `compute_neighbor_overlap()` iterate over neighbor sets for every query. With nodes having hundreds of neighbors at scale, these become expensive. **Measured (Session 29):** 180 nodes = ~5s/domain training, 380 nodes = ~30s+/domain, 440 nodes = unusable for interactive sessions. This is now blocking interactive WM expansion. Kinship teaching alone adds ~200 nodes, making combined WM too slow for standard training runs.

#### Temporal Structure in State
The compact state tensor is a snapshot with no representation of sequence within the current episode. Edge recency provides a weak temporal signal, but "2 steps ago" vs "50 steps ago within this episode" is indistinguishable. Matters for multi-turn conversation.

#### Multi-Token Options
Options are `list[list[str]]` but in practice always `[[single_token]]`. Multi-token answers (phrases, sentences) can't be scored as single options — only the first token of each option contributes to the signal.

#### Transfer Learning Between AN Instances
- Can a trained AN transfer to a different WM (same architecture, different knowledge)?
- How much retraining is needed? Zero-shot transfer would be architecturally significant.
- AN ensemble: multiple ANs reading the same WM, specializing in different task types

#### Multimodal Expansion
- Current image support is minimal (MNIST patches). Richer visual tokens?
- Audio tokenization — could speech be tokenized into the same WM?
- Grounded language: visual tokens co-occurring with text tokens in the same sequences

#### Reproducibility & Portability
- Checkpoint format for WM+AN state — can models be shared between machines?
- Deterministic evaluation mode (fixed seeds, no sampling)
- Export format for WM knowledge (human-readable dump of what the agent knows)
