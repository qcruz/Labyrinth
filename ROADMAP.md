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
│  get_compact_state_tensor() → fixed-size output (109d)    │
│  query_token_relevance() → triangulation scores           │
│  find_pivot_candidates() → domain-general pivot discovery │
└────────────────────────┬──────────────────────────────────┘
                         │ 8-channel compact state
                         │ (blend, outside, match_count, edge_affinity,
                         │  unpositioned, neighbor_overlap, edge_recency,
                         │  multihop_recency)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                    TALK (Action Network)                   │
│  Transformer Actor-Critic (2-layer, 4-head, 64d)          │
│  Self-attention over per-option signal channels            │
│  Trained via PPO — must generalize, not memorize           │
└──────────────────────────────────────────────────────────┘
```

**MSI: 5.31** | Math 99.4% | Facts/Category/Sequence 100% | Calibration/GapDetection 100%

---

## Strategic Analysis

### What's Working
- **WM absorption is near-perfect**: 99% content fidelity at 3x volume on Llama responses. The architecture faithfully stores and retrieves complex natural language.
- **Cooperation & ethics confirmed**: Cooperation emerges as dominant strategy through incentive (81.5% tournament winner). Reputation stabilizes cooperation. Ethics through incentive validated.
- **Self-directed learning validated**: Unified focus, confidence-gated write-back, correct-only reinforcement all work. The agent learns what to reinforce.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer with zero dilution.

### Critical Bottleneck
**Retrieval discrimination** is the #1 blocker across multiple workstreams:
- Chat: AN picks wrong candidate from multiple REPLY matches (56% solo Q&A vs 100% structured FactsQA)
- Fidelity: 1x absorption only 52% because new knowledge loses to older entries in ranking
- Agent dialogue: post-exchange verification shows same discrimination failures
- Root cause: the AN was trained on structured FactsQA (5 options, 1 correct). Chat retrieval presents 4 REPLY-matched candidates that are ALL plausible text. The AN has no training signal for discriminating between multiple valid-looking responses.

### Strategic Direction
1. **Near-term**: Fix retrieval discrimination (training the AN on retrieval-style tasks), expand Llama interactions for data and fluency growth
2. **Medium-term**: Source-aware emulation, scientific paper absorption, self-play with reputation
3. **Long-term**: Tool-use, public benchmarks, autonomous knowledge acquisition

---

## Priority 1 — Raw Data Learning (Format Independence)

The agent must learn from raw, unformatted data — not engineered relation triples.

### Validated
- Raw sentence teaching: 100% on FactsQA across all conditions (too easy)
- Llama absorption fidelity: 99% content fidelity at 3x volume (20/20 responses)
- Wikipedia absorption: works for logical extrapolation (+14.7%)
- Suffix matching + multi-format teaching: Sequence 20%→81%, Analogy 20%→58%

### Next Steps
- **Raw teaching on MSI benchmark**: Full MSI with raw-taught WM. Multi-domain unified test is the real stress test.
- **Stop-word frequency normalization**: IDF-like weight suppression for high-frequency function words
- **Learned query decomposition**: AN learns to break complex queries into sub-queries

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

The AN enriches its own WM through selective write-back and confidence-gated filtering.

### Validated
- Correct-only write-back: 100% on both extrapolation topics (virtuous cycle)
- Confidence gating: threshold ≥0.7 matches oracle. Gap +0.425 (facts), +0.443 (sequence). Confidence IS a reliable proxy for correctness.
- Unified focus: one mechanism replaces focus + write-back. Agent learns when to reinforce.
- Focus rate increases with training: 16%→53% at 1000 eps

### Next Steps
- **Confidence gating on harder domains**: Test on analogy and logical extrapolation where baseline < 100%
- **Focus + confidence combined**: Agent focuses selectively AND only writes back high-confidence answers — the full self-directed loop
- **Tool-use**: AN learns to invoke external tools (Wikipedia lookup, calculations) as actions, feeding results through `observe_sequence()`
- **Error correction through reinforcement**: Write correct version more times, letting co-occurrence naturally favor truth

---

## Priority 3 — Conversational Ability & Emulation

### Current State
- `chat.py` REPL with REPLY-delimited retrieval (working but discrimination-limited)
- Agent-to-agent dialogue with knowledge transfer (3/3 facts transferred)
- Summertalk ↔ Llama: 64% retention, CFI 0.39→32.74, 99% fidelity at 3x
- Retrieval discrimination is the bottleneck (56% solo Q&A)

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

### Next Steps
- **Retrieval discrimination training**: Train AN on retrieval-style tasks where multiple plausible candidates exist. The key gap.
- **Shakespeare corpus**: Absorb open Shakespeare transcripts, test style emulation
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

### Expected Growth From
- Self-directed learning (P2) → improved confidence calibration
- Source-aware emulation (P3) → provenance awareness as insight
- Retrieval discrimination fix → better self-knowledge of what it can retrieve

---

## Priority 5 — Training Data & Architecture

### Training Data Pipeline
- **Scientific journals and papers**: Open-access papers (arXiv, PubMed Central) → tokenize abstracts → `observe_sequence()`. Ultimate test of format-independent knowledge extraction.
- **Shakespeare and literary works**: Project Gutenberg texts → style-specific WM regions. Tests whether distinct stylistic patterns survive in the unified graph.
- Multi-format teaching: same fact in multiple positional layouts
- Coverage metrics: auto-detect sparse WM regions

### Architecture
- Transformer AN validated (all benchmarks default to it)
- 8-channel compact state (109d for 5 options)
- Confidence head (separate "how sure am I?") — next architecture addition
- AN-controlled pivoting for multi-hop

### Architecture Evaluation (recurring)
- Periodically evaluate alternative structures
- Must match or exceed current benchmarks
- Consider: alternative graph representations, more efficient triangulation, alternative AN architectures

---

## Priority 6 — Tooling & Scale

### MSI: 5.31 (K=1.920, E=1.106, A=2.500)
- Run after every significant change
- Add help-seeking benchmark for alignment factor

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples
- Memory footprint tracking as WM grows
- Multi-session training: save/load WM and AN

### Frontier Integration (long-term)
- Token graph as retrieval-augmented memory for LLMs
- Deterministic triangulation as factual consistency checker
- Architecture hybrid: co-occurrence graph augmenting attention's KV cache

---

## Priority 7 — Agario (Multi-Agent WM Integration)

### Validated
- WM Merge: +80.5% transfer, 0% dilution, no retraining needed
- Focus selectivity: 57%→75%→80% at 200/500/1000 eps

### Next
- WM Recognition: identify compatible architecture from signals
- Agent Distillation: extract knowledge from interacting with ANY agent
- Scale absorption to larger/noisier text pools

---

## Priority 8 — Public Benchmarks

### Near-term
- **bAbI tasks**: Task 1 at 77.8%. Tasks 2-3 need richer multi-hop signal.
- **CLUTRR**: Compositional generalization → maps to pivot discovery
- **StreamingQA**: Continual learning — perfect fit

### Medium-term
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

---

## Priority 9 — Logical Extrapolation

### Validated
- 6-topic benchmark: 21.1% (no teach) → 62.0% (related) → 76.7% (+ focus)
- Unified focus adds +14.7% average

### Next
- Higher difficulty levels (30%, 50% blanked)
- Cross-topic transfer testing

---

## Priority 10 — Cooperation & Integrity

### Validated
- Cooperation benefit: +83.4%, resilient to 75% deception
- Trust game: cooperation dominant in mixed populations with reputation
- Tournament: mixed-trained agent dominates (81.5%)
- Ethics through incentive confirmed

### Next
- **Self-play WITH reputation**: test whether cooperative equilibria stabilize
- **Shared world building**: multiple agents contributing to shared WM
- **Summertalk ↔ Llama via P10**: cooperative knowledge acquisition from external LLM

---

## Critical Milestones

### Immediate (Next 3 sessions)
1. **Fix retrieval discrimination** — train AN on retrieval-ranking tasks. This unblocks chat quality, fidelity at 1x, and agent dialogue.
2. **Shakespeare corpus absorption** — first literary data source, enables style emulation testing
3. **Confidence gating on harder domains** — validate on analogy/extrapolation where it matters

### Near-term (Next 5-10 sessions)
4. **Source-aware emulation** — interleaved fidelity test with multiple sources
5. **Scientific paper absorption** — arXiv abstracts into WM
6. **Self-play with reputation** — close the cooperation stability loop
7. **bAbI tasks 2-3** — multi-hop reasoning improvement

### Long-term
8. **Tool-use** — AN invokes external tools as actions
9. **Public benchmark suite** — CLUTRR, StreamingQA, ARC
10. **Autonomous knowledge acquisition** — agent directs its own learning from external sources

---

## Environments (16 domains)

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
