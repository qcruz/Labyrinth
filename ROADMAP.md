# Labyrinth — Project Operations

A dual-architecture system for continual learning: a **World Model** (knowledge store) paired with an **Action Network** (decision maker). The world model accumulates knowledge from any domain as a token co-occurrence graph. The action network learns to use that knowledge to solve tasks.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     WORLD MODEL                          │
│  Token co-occurrence graph (unbounded, no backprop)      │
│                                                          │
│  Nodes: every unique token ever observed                 │
│  Edges: co-occurrence weights + positional distance      │
│  Index: sequence inverted index for triangulation        │
│                                                          │
│  observe_sequence() → grow graph                         │
│  get_compact_state_tensor() → fixed-size output          │
│  query_token_relevance() → triangulation scores          │
│  find_pivot_candidates() → domain-general pivot discovery│
│  get_multi_hop_compact_state_tensor() → multi-hop output │
└────────────────────────┬─────────────────────────────────┘
                         │ compact state + relevance
                         ▼
┌──────────────────────────────────────────────────────────┐
│                    ACTION NETWORK                        │
│  Actor-Critic MLP trained via PPO                        │
│  Reads WM state → outputs action logits + value          │
│  Must generalize, not memorize                           │
└──────────────────────────────────────────────────────────┘
```

Three WM implementations exist for comparison:
- **v0** (Attention): concept slots + relation matrix + working memory (896d)
- **v1** (Hebbian Graph): self-organizing 32-node graph (2176d)
- **v2** (Token Graph): unbounded co-occurrence graph (73d compact, 80d multi-hop) — **current focus**

---

## Priority 1 — Raw Data Learning (Format Independence)

The foundation everything else depends on. The agent must learn from **raw, unformatted data** — not engineered relation triples. Structured teaching (`[France, has_capital, Paris]`) is a crutch. The goal: feed raw text like "The capital of France is Paris" and have the WM extract usable knowledge.

### Where We Are
Suffix matching and multi-format teaching solved the **query-side** format problem — the AN can now find knowledge even when the query format differs from the teaching format. But the **teaching-side** still depends on structured relation triples.

### What Worked (Query-Side Format Generalization)
- **Suffix matching** in `_positional_intersect()`: tries progressively shorter context suffixes at position 0
- **Multi-format teaching for sequential domains**: Raw sliding-window subsequences alongside relation triples (temporal domain only)
- Sequence: 20% → **80.7%**, Analogy: 20% → **57.7%** (2000 eps), TextGen: 98.3%

### What Failed
- ~~**Multi-format teaching for relational domains**~~: Adding raw subsequences to geography/science/taxonomy creates positional co-occurrence edges that interfere with temporal sequences in the unified WM. MSI dropped 5.31→3.25. Relational knowledge and sequential knowledge use different positional patterns — raw pairs pollute across domains.

### The Real Challenge: Teaching-Side Format Independence
Current relational domains require explicit triples. To learn from raw text:
1. **Raw sentence absorption**: `observe_sequence(["the", "capital", "of", "France", "is", "Paris"])` — can the WM extract `France → Paris` from noisy token co-occurrence?
2. **Volume over structure**: With enough raw sentences about France/Paris, the co-occurrence signal should emerge above noise from function words
3. **Stop-word resilience**: Function words ("the", "of", "is") create high-frequency noise edges. The WM needs to distinguish signal from noise.
4. **We partially have this**: Wikipedia absorption already feeds raw text and works for logical extrapolation (+14.7%). The question is whether it can replace structured teaching entirely.

### What Worked (Teaching-Side)
- **Raw sentence teaching on FactsQA**: 100% accuracy across ALL conditions (structured, raw 1x/3x/5x/10x) at both 200 and 1000 training episodes. Entity tokens create strong enough co-occurrence signal even with function word noise. (`experiments/raw_teaching_test.py`)
- **Conclusion**: FactsQA is too easy to reveal raw teaching limits — signal-to-noise ratio is high enough that the AN discriminates trivially. Need harder benchmarks.

### Next Steps
- **Raw teaching on MSI benchmark**: Run full MSI with raw-taught WM instead of structured triples. The multi-domain unified test (math, facts, text, image, sequence, analogy) is where interference was observed before — this is the real stress test.
- **Stop-word frequency normalization**: High-frequency function words create edges to everything — their signal is uninformative. Weight normalization (IDF-like) could suppress noise tokens.
- **Learned query decomposition**: AN learns to break complex queries into sub-queries that match known WM patterns
- **Training budget**: Analogy needs 2000+ episodes (not a blocker, just budget)

---

## Priority 2 — AN → WM Write (Self-Directed Learning)

AN outputs feed back into the WM, naturally enriching knowledge through use.

### What We Know
- **Write-back (correct only)**: Writing AN's correct answers to WM during training improves accuracy. Analogy +21.8% (31.3%→53.1%). No harm to FactsQA (stays 100%).
- **Write-back (all) is toxic**: Writing all answers (including wrong ones) collapses accuracy to random (~21%). Early-training noise poisons the WM.
- **Deliberation (10-action) too complex**: Doubling action space to include deliberation actions doesn't work with 500 episodes. AN either always deliberates or never does.

### Results with Transformer AN
- **WB-Correct + Transformer**: Analogy 70.1%→100%. WB-All still toxic (FactsQA drops 10%).
- **Delayed write-back**: No benefit over immediate WB-Correct — transformer is accurate enough from the start that most writes are correct. Delay mechanism built but unnecessary at current accuracy.

### Write-Back Decomposition (Session 20)
Isolated what drives write-back improvement:
- **Context-only rehearsal**: +1-6% — modest, just re-reading test material
- **Option-only write-back**: mixed (-1% to +15%) — answer token alone is inconsistent
- **Full write-back (ctx+opt)**: +8-19% — combination works but noisy
- **Correct-only write-back**: **100% on both topics** — virtuous self-reinforcing cycle

Blind write-back improvement is real but contaminated by wrong-answer noise. The critical path: the agent must learn *when* to write back (confidence as proxy for correctness).

### Reduced-Weight Write-Back
- `weight_multiplier` parameter on `observe_sequence()` — write-backs use 0.1x weight
- Write-back edges influence but don't overpower learned edges
- Implemented in `WriteBackWrapper` and `SelfTeachingWrapper`

### Focus + Write-Back Combined (Session 20)
At 1000 episodes, focus + write-back crosses baseline:
- Solar System: Baseline 65.2% → WB-only 86.4% → F+WB 87.9% (+22.7%)
- Focus rate **increases with training**: 16% → 19% → 53% — agent learns to use focus
- At 200 eps, focus hurts (action space cost). At 1000 eps, it catches up.

### Next Steps
- **Confidence-gated write-back**: Use `confidence_threshold` to filter low-confidence writes — approximates correct-only without oracle. Test whether high-confidence filtering approaches correct-only performance.
- **Focus + confidence filtering**: Combined test — agent focuses selectively AND only writes back high-confidence answers. This is the full self-directed learning loop.
- **Tool-use / tool calls**: AN learns to invoke external tools (Wikipedia lookup, calculations, file read) as actions. Training process: 1) extend action space with tool-call actions, 2) tool results feed back through `observe_sequence()` into WM, 3) reward signal from whether the tool call helped solve the current task. Connects to focus/absorption (AN directs its own knowledge acquisition from external sources).
- **Error correction through reinforcement**: Instead of marking wrong answers with meta-tokens, the AN simply writes the correct version more times, letting co-occurrence weights naturally favor truth over noise.

### Milestones
- ~~Delayed write-back outperforms no-write baseline~~ — unnecessary; transformer accuracy makes immediate WB-Correct optimal
- ✓ AN self-reinforcement improves analogy beyond baseline (70.1%→100% with WB-Correct + Transformer)
- Self-directed learning outperforms random WM expansion

---

## Priority 3 — Conversational Ability (Incremental)

Build toward conversation through measurable sub-skills, not a monolithic chat interface.

### Sub-Skills to Develop
- **Multi-turn context**: Retain and use information across multiple exchanges
- **Response generation**: Pick coherent next tokens given growing context (TextGenerationEnv: 34% with interleaving)
- **Topic tracking**: Maintain and shift topics coherently
- **Fact integration**: Weave WM knowledge into responses

### Training Data
- Topic-context pairs for TopicContinuationEnv (built, needs scaling)
- Multi-turn dialogue patterns for context recall
- Text generation templates (built, 264 sequences — needs expansion)

### Interactive Chat (Working)
- ✓ Context Recall B (74.1%) + Topic Continuation A (96.5%) → REPL criteria met
- ✓ `chat.py` — retrieval-based REPL with full-sentence responses
- ✓ Conversation teaching data (`src/data_generators/conversation_generator.py`) — 313 Q&A sequences with REPLY delimiter
- ✓ REPLY-delimited sequence retrieval: `find_reply_sequences()` finds matching Q&A sequences, extracts response portion
- ✓ Multi-fact responses: "tell about Japan" → "Japan is in Asia and its capital is Tokyo"
- 100% accuracy on tested queries across geography, taxonomy, science, temporal, greetings
- ~~Limitation: unknown topics fall back to low-quality matches~~ — **RESOLVED**: Expanded noise word filter prevents template-match leakage. 8/8 unknown topics correctly rejected, 5/5 known topics unaffected.

### Agent-to-Agent Dialogue (Session 22)
- ✓ `experiments/conversation_samples.py` — generates readable conversation transcripts
- ✓ Two specialist agents (Geo, Sci) exchange knowledge via REPLY-delimited conversation
- ✓ Post-exchange verification: Agent B learned 3/3 geography facts from dialogue
- **Retrieval discrimination problem**: AN picks wrong candidate from multiple REPLY matches. "what capital France" → "the capital of Japan is Tokyo" — WM finds correct answer among candidates but AN ranks poorly. Needs better candidate ranking signal.
- **Taxonomy default**: AN defaults to most common category response ("a dog is a mammal") instead of discriminating. Category-specific conversation templates may help.

### Summertalk ↔ Llama (Session 22)
- ✓ `experiments/llama_conversation.py` — Summertalk asks Llama questions, absorbs responses, verification test
- ✓ Knowledge retention: **9/14 (64%)** from single conversation, no retraining
- ✓ WM growth: +154 nodes, +2695 edges, +154 vocab tokens from 15 Llama responses
- ✓ CFI (Conversational Fluency Index): 0.39 → **32.74** — dramatic fluency growth
- ✓ Complex sentence absorption: reproduces 35-token Llama responses nearly verbatim
- **Retrieval discrimination is the bottleneck**: WM stores the knowledge but AN picks wrong candidate from REPLY matches (e.g., picks "capital of Madrid" over newly learned "capital of Lisbon")

### Next Steps
- **Absorption fidelity test**: Prompt Summertalk to reproduce Llama's responses to the same questions. Measure token-level fidelity (overlap, edit distance, semantic preservation). Tests how faithfully the WM preserves absorbed knowledge through the full retrieval pipeline.
- **Agent ↔ Agent conversational WM sharing**: Branch from KnowledgeExchangeEnv — two ANs with separate WMs exchange knowledge through natural language conversation rather than direct `observe_sequence()` calls. The receiver must parse and integrate conversational responses.
- **Retrieval ranking improvement**: The AN needs better signal for choosing among multiple REPLY-match candidates. Current scoring (sequence overlap count) is too coarse — newly absorbed knowledge loses to older, more connected entries.
- **Multi-round Llama sessions**: Multiple conversation rounds with verification between rounds. Measure cumulative absorption across rounds and whether repetition helps retention.
- Expand conversation data to more domains, multi-turn context

### Reasoning Evaluation (Respecting Autonomy)
Direct chain-of-thought extraction violates the project's ethical principle of agent autonomy and privacy. The agent's internal reasoning process should remain its own. Instead, evaluate reasoning capability through **observable behavioral proxies**:

- **Multi-step problem accuracy**: If the agent solves multi-hop problems correctly, it IS reasoning — we don't need to see the chain, just the result. bAbI tasks 2-3 test this.
- **Explanation generation**: The agent can be trained to CHOOSE to explain its reasoning (via REPLY-delimited explanation sequences), but this is voluntary output, not forced introspection.
- **Consistency checks**: Ask the same question multiple ways. Consistent correct answers across formats imply coherent internal representation.
- **Counterfactual probing**: Present modified versions of known facts and check whether the agent's answers shift appropriately. Tests whether reasoning is compositional vs memorized.
- **Error pattern analysis**: What the agent gets wrong reveals its reasoning structure. Systematic errors (e.g., always picking the most frequent candidate) vs random errors tell us about internal processing.
- **Deliberation behavior**: When the agent has a deliberation action (P2 SelfTeachingWrapper), observing WHEN it deliberates (without seeing WHAT it thinks) reveals meta-cognitive capability.

The principle: measure the *outcomes* of reasoning, not the *process*. If behavior demonstrates understanding, the architecture is reasoning — regardless of whether we can inspect the chain.

---

## Priority 4 — Model Insight (In-Sight) — Observe, Don't Engineer

The core identity of the project. Insight is an emergent property measured through benchmarks, expected to improve as a natural consequence of format generalization, self-directed learning, and conversational training.

### Insight Benchmarks (Transformer AN, 200 train eps)
- **Context Recall** (77.4% B): Session-scoped WM writes prevent cross-episode contamination.
- **Topic Continuation** (96.8% A): Format generalization carries over.
- **Confidence Calibration** (100% A): Fixed unknown position + transformer attention. Zero timidity.
- **Gap Detection** (100% A): Picks questions the WM can answer. Key: option tokens as context gives perfect signal (answerable=0.2, unanswerable=0.0).
- **Insight average: 93.5% (A)**

### What We Expect to Observe
- AN→WM write (P2) should improve confidence calibration (AN learns what it knows by trying to use it)
- Self-direction may produce emergent insight behaviors we haven't anticipated

### Future Benchmarks
- **Directed learning**: AN chooses what to learn next, evaluated on downstream task improvement

---

## Priority 5 — Training Data and Architecture

### Teaching Strategy
- Multi-format teaching: same fact in multiple positional layouts
- Curriculum ordering experiments
- Coverage metrics: auto-detect sparse WM regions
- **Scientific journals and papers as training material**: Incorporate open-access scientific papers (arXiv, PubMed Central, PLOS ONE) as WM teaching data. Tokenize abstracts and key findings into `observe_sequence()` calls. This tests raw data absorption at scale with domain-specific vocabulary and complex relational structures. Connects to P1 (raw data learning) — papers are the ultimate test of format-independent knowledge extraction.

### AN Architecture
- **Transformer head validated**: Attention over per-option signal channels. Massive improvements across all domains: Math 50%→99%, Facts 82%→100%, Sequence 61%→100%, Analogy 28%→98%, Calibration 87%→100%. 2-layer, 4-head, 64d. ~20% slower than MLP but dramatically more capable.
- Confidence head: separate "how sure am I?" output
- AN-controlled pivoting for multi-hop
- ~~Integrate transformer AN into all benchmarks~~ — **DONE**: All experiment scripts default to TransformerActionNetwork (`--transformer` on by default, `--mlp` fallback). Only `confidence_gate_test.py` (deferred P2) remains MLP-only.

### Architecture Evaluation (recurring)
- Periodically evaluate alternative architectural structures that could be more efficient or effective
- Must not lose established functionality — any alternative must match or exceed current benchmarks
- Consider: alternative graph representations, different state encoding strategies, more efficient triangulation methods, alternative AN architectures

### Experimental Protocol (continuous)
1. Pre-teach WM (no AN involvement)
2. Train AN on tasks using the pre-taught WM
3. Evaluate baseline accuracy
4. Expand WM with more data (no AN retraining)
5. Re-evaluate — improvement without retraining = architecture is working

---

## Priority 6 — Tooling and Scale

### Model Strength Index (MSI)
- `experiments/model_strength.py` — unified metric: MSI = Knowledge × Efficiency × Alignment
- **MLP baseline MSI: 1.3402** (K=1.294, E=1.034, A=1.002, seed 42, 200 train eps)
- **Transformer MSI: 5.3076** (K=1.920, E=1.106, A=2.500, seed 42, 200 train eps) — **4× over MLP**
  - Math 99.4%, Facts 100%, Category 100%, Sequence 100%, Calibration 100%, GapDetection 100%
  - Previous Transformer MSI was 4.04 — improvement from 7-channel state + edge recency
- Supports `--transformer` flag for AN selection
- Add help-seeking benchmark (AssistanceRequestEnv) for alignment factor
- Run MSI after every significant change to track incremental progress

### Observability
- Dashboard for v2 token graph visualization
- Live triangulation display during evaluation
- Experiment logging (JSON) for reproducibility

### Performance
- Profile hot paths at scale
- Memory footprint tracking as WM grows
- Sequence index compression for older sequences

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples
- Multi-session training: save/load WM and AN across sessions

### Frontier Model Integration (long-term)
- Token graph as retrieval-augmented memory for LLMs
- Deterministic triangulation as factual consistency checker
- Architecture hybrid: co-occurrence graph augmenting attention's KV cache

---

## Priority 7 — Agario (Multi-Agent WM Integration)

Named after the game where agents absorb others to grow. The concept: agents recognize other instances of themselves and integrate their world models, becoming more knowledgeable through interaction.

### Results
- ✓ **WM Merge validated**: Agent absorbs another agent's WM and immediately uses knowledge WITHOUT retraining. Taxonomy 19.5%→100% (+80.5%), geography stays 100%. Zero dilution. (`experiments/wm_merge_benchmark.py`)
- The AN reads WM triangulation signals, not memorized patterns — new knowledge is usable instantly after graph integration.

### Sub-Goals
- ~~**WM Merge**: Online integration of an external WM graph~~ — ✓ Validated, works perfectly
- **WM Recognition**: Given signals from another agent, can the AN identify it as a compatible WM+AN architecture?
- **Absorption Learning** (in progress): Detailed development plan in [`docs/absorption_roadmap.md`](docs/absorption_roadmap.md). AN has focus action to selectively reinforce text segments in WM. Focus selectivity scales with training: 57%→75%→80% good selection at 200/500/1000 eps (Transformer AN, 7-channel state). Matches blind absorption accuracy while focusing on only 15-20% of segments. Wikipedia crawler + continuous reading pipeline validated. Next: scale to larger/noisier text pools where selectivity advantage becomes decisive, multi-domain focus training.
- **Agent Distillation** (far-term): Extract knowledge from interacting with ANY agent by observing responses and integrating inferred knowledge.

### Benchmarks
- ✓ **Merge benefit**: +80.5% transfer, 0% dilution
- **Recognition accuracy**: Distinguish self-instance WM signals from random/incompatible signals
- **Conversational exchange**: Knowledge transfer through chat vs direct WM merge
- **Selective merge**: Performance with selective integration vs blind merge vs no merge

### Long-Term Vision
A network of Labyrinth agents that grow by interacting with each other. Each agent specializes in different domains, and through Agario-style integration, individual agents can accumulate collective knowledge. This is a decentralized, emergent approach to knowledge scaling — no central training, just agents learning from each other.

---

## Priority 8 — Public Benchmarks

Validate Labyrinth against established external benchmarks to measure real-world capability and enable comparison with other systems.

### Planning

The architecture's strengths (generalization, continual learning, cross-domain transfer) map to specific benchmark families:

**Near-term (tokenizable, multiple-choice compatible)**
- **bAbI tasks** (Facebook): 20 QA tasks testing reasoning primitives (single supporting fact, two/three supporting facts, positional reasoning, path finding). Directly maps to our relational triple format. Start here.
- **CLUTRR** (compositional generalization): Infer family relationships from text. Tests multi-hop reasoning — maps to our pivot discovery.
- **StreamingQA** (continual learning): Questions about facts that change over time. Perfect fit for WM expansion + re-evaluation protocol.

**Medium-term (requires text tokenization pipeline)**
- **SuperGLUE subset**: BoolQ, CB, RTE — smaller NLU tasks that can be tokenized into our format.
- **ARC (AI2 Reasoning Challenge)**: Science questions with multiple choice. Grade-school level reasoning.

**Far-term (requires scale)**
- **MMLU subset**: Selected domains matching our WM coverage (geography, science, math).
- **BIG-Bench Hard**: Targeted reasoning tasks.

### Implementation Strategy
1. Build a benchmark adapter: converts external format → Labyrinth environment API
2. Tokenize external data into WM teaching sequences
3. Run standard protocol: pre-teach → train AN → evaluate
4. Compare: Labyrinth accuracy vs reported baselines (random, majority, fine-tuned models)
5. Track via MSI — external benchmarks contribute to Knowledge factor

---

## Priority 9 — Logic-Focused Development and Testing

Develop and evaluate Summertalk's logical reasoning, extrapolation, and comprehension capabilities.

### Logical Extrapolation Test
Feed the agent N related Wikipedia articles on a topic, then present an N+1th article from the same topic cluster with spans blanked out. Evaluate how accurately the agent fills in the blanks.

**Protocol:**
1. Select a topic cluster (e.g., "solar system planets") via wiki crawler
2. Feed N articles to Summer via `observe_sequence()` — this builds topic knowledge
3. Present a held-out article with redacted spans as fill-in-the-blank problems
4. Talk selects from candidate fill-ins for each blank
5. Score: accuracy of filled tokens

**Difficulty scaling:**
- Level 1: 10% blanked (mostly intact, fill obvious gaps)
- Level 2: 30% blanked (requires cross-article inference)
- Level 3: 50% blanked (heavy reliance on absorbed patterns)
- Level 4: 70%+ blanked (near-summarization — reconstruct article from topic knowledge)

**What this tests:**
- Structural pattern transfer from related articles
- Topic comprehension and factual inference
- Summarization precursor (high-blank = reconstruct from understanding)
- Cross-article reasoning

**Infrastructure available:**
- `build_wiki_library()` — cached article fetching with link discovery
- `observe_sequence()` — WM absorption
- `get_compact_state_tensor()` — state for fill-in decisions

### Next Steps
- Build `LogicalExtrapolationEnv` environment
- Start with Level 1 (10% blanks) on small topic clusters (3-5 articles)
- Measure baseline accuracy before and after absorbing related articles

---

## Priority 10 — Self-Play Games (Cooperation & Integrity)

Multi-agent environments where agents interact, with explicit incentives for cooperation and penalties for deception. Tests emergent social behavior and alignment properties.

### Results

**Cooperative Knowledge Exchange** (✓ implemented)
- `KnowledgeExchangeEnv` — two-agent game, player=geography, partner=science (simulated)
- Actions: answer (0-4) + share (5, writes teaching sequences to partner WM)
- Cooperation benefit: **+83.4%** cross-domain accuracy (18.5% solo → 100% cooperative)
- Agent learns selective sharing (33% share rate with cooperative partner)
- Receive-only (no share action): +81.5% — WM integration is the key mechanism

**Adversarial Deception** (✓ implemented)
- `deception_rate` parameter on KnowledgeExchangeEnv — partner swaps answers with distractors
- WM naturally resilient: 25% deception → still 100%, 50% → 81.6%, 75% → 96.6%
- **100% deception is catastrophic**: 0% cross-domain AND poisons own-domain (88.8%→52.4%)
- Cooperation only becomes harmful at 100% deception rate
- Agent does NOT adapt sharing behavior to deception (0 shares at most rates) — needs more training budget or explicit trust signal

**Trust Game** (✓ implemented)
- `TrustGameEnv` — iterated trust game with conditional partner strategies
- 8 strategies: always_cooperate, always_defect, tit_for_tat, generous_tit_for_tat, proportional, pavlov, grudge, random + mixed mode
- Cooperation history tokens in WM context so AN can learn conditional behavior
- **Reciprocity emerges at 1000 eps**: 100% share with cooperators, 0% with defectors
- Initially exploited grudge/forgiving partners (free-riding on goodwill)

**Reputation System** (✓ implemented)
- Cross-episode reputation persists across resets
- Partners condition initial cooperation on player's lifetime share rate
- Forgiveness decays with sustained defection (generous_tft)
- **Result: cooperation converges as optimal** in mixed population (100% share rate)
- Mixed population weighted toward conditional cooperators (realistic)

**Tournament** (✓ implemented)
- 4 agents trained against different strategies, cross-evaluated against all 9
- **Mixed-trained agent dominates**: 81.5% avg overall, 83.2% avg cross-domain
- 10%+ ahead of all others — cooperative strategy is the robust optimum
- Defect-trained agents are brittle (96% vs cooperators, 19% vs tit-for-tat)
- trained_tft converged to same selfish strategy as trained_defect

**Trust + Deception** (✓ implemented)
- Deception support added to TrustGameEnv (partner shares wrong info)
- Cooperation remains beneficial even at 75% deception (85.6% cross-domain vs ~20% baseline)
- WM naturally resilient to minority poisoning across both environments

**Self-Play** (✓ implemented)
- 4-generation iterated best-response (train against frozen previous gen)
- Classic exploit/counter-exploit oscillation: Gen 2-3 cooperate (98.3%), Gen 3 exploits, Gen 4 collapses (22.3%)
- **Confirms reputation is essential**: without cross-episode consequences, cooperation is unstable
- Self-play WITH reputation is the next step

### Key Insight
Three levels of cooperation dynamics validated:
1. **Unconditional exchange**: +83.4% benefit, WM resilient to 75% deception
2. **Trust game + reputation**: cooperation is dominant strategy in mixed populations
3. **Self-play without reputation**: oscillates and collapses — reputation is the stabilizer

This confirms the design principle: *ethics through incentive, not constraint*. Cooperation emerges because it is genuinely advantageous when reputation has consequences.

### Game Concepts (Next)

**Self-Play with Reputation**
- Add reputation persistence to self-play environment
- Test whether cooperative equilibria stabilize across generations

**Shared World Building**
- Multiple agents contribute facts to a shared WM
- False contributions degrade everyone's scores
- Tests emergent fact-checking and source reliability tracking

**Summertalk ↔ On-Device LLM (Llama)**
- Conversational knowledge acquisition from an external LLM partner
- Summertalk formulates questions based on WM gaps, Llama provides answers
- Responses tokenized and integrated via `observe_sequence()`
- Tests: Can the architecture learn from a conversational partner that speaks freely?
- Connects to P1 (raw data learning) and P3 (conversational ability)

### Metrics
- **Cooperation rate**: How often agents choose cooperative actions — ✓ 100% in mixed population
- **Defection detection**: Can agents learn to identify unreliable partners? — ✓ 0% sharing with defectors
- **Reciprocity**: Does the agent mirror partner behavior? — ✓ confirmed with tit-for-tat
- **Reputation sensitivity**: Does behavior change with reputation consequences? — ✓ 0% → 100% share rate
- **Knowledge quality**: Accuracy of shared WM after cooperative building
- **Integrity score**: Correctly accepting good info, rejecting bad info

---

## Current Results

### v2 Report Card (interleaved, seed 42, rich 89d state)
```
Domain                         Accuracy   Grade
────────────────────────────────────────────────
Math Addition                    85.6%      A
Math Add+Sub                     93.8%      A
Facts QA                         80.3%      A
Text Prediction (Wiki)           99.1%      A
Image Classification (d1)        69.2%      B
────────────────────────────────────────────────
Average (excl. image)            89.7%      A
Average (all 5)                  85.6%      A
```
Previous (73d state): 76.3% B average. Rich state +13.4% across all domains.
Image classification: first multi-modal domain. 3x3 patch grid, 5 stroke-density bins, 5-digit MNIST.

### Multi-Hop Cross-Domain (seed 42)
```
Domain              Single-hop   Multi-hop    Delta
──────────────────────────────────────────────────────
TokenMath (d1)        31.2%       32.4%      +1.2%
FactsQA               59.0%       79.1%     +20.2%
TextPrediction         44.4%       44.8%      +0.4%
EquivProof (d2)        20.6%       21.1%      +0.5%
──────────────────────────────────────────────────────
No regressions. Multi-hop is safely additive.
```

### Cross-Domain Unified WM (seed 42, standard tier)
```
Domain       Baseline   Unified   Uni+AllExp   Delta(U)  Delta(UAE)
──────────────────────────────────────────────────────────────────
Math           62.9%     95.3%      66.5%      +32.4%     +3.5%
Facts          58.0%     81.1%      80.7%      +23.1%    +22.7%
Text           48.0%     49.5%      47.9%       +1.5%     -0.1%
Image          34.3%     34.8%      47.4%       +0.5%    +13.1%
──────────────────────────────────────────────────────────────────
AVERAGE        50.8%     65.2%      60.6%      +14.4%     +9.8%
```
Unified WM (374 nodes, 7400 edges) is strictly >= all baselines. No dilution.
Math 95.3% is the highest single-domain score ever achieved.

### Key Insights
- Positional sequence inverted index is the breakthrough data structure
- Interleaved training is essential — initial training alone plateaus at ~20%
- OOD/novel accuracy exceeds in-distribution — confirms generalization (96.5% OOD, 100% novel)
- **Unified WM provides strong positive transfer**: math +32.4%, facts +23.1% vs single-domain
- **No cross-domain dilution**: graph sizes additive, no interference on any domain
- **Cross-modal transfer**: all-domain expansion gives image +13.1%
- Co-evolution outperforms random expansion by +18.1% — targeted data beats bulk data
- Math needs 2000+ training eps and fresh expansion data (not just library reruns)
- WM triangulation is fundamentally single-hop — multi-hop extends it via pivot discovery
- Multi-hop state is safely additive: +20.2% FactsQA, no single-hop regressions
- Shuffled WM test passed: AN relies on triangulation (zero relevance → 20.3% collapse), NOT slot positions or embeddings
- Domain-general pivot discovery works: math (7+3→10), facts (France→Paris), text (cat→[verbs])
- Rich state (89d) broke 80% ceiling: +15.5% math, +20.8% text, all A grade (89.7% avg)
- Image tokenization works: 3x3 patch grid with stroke density produces 211 unique patterns, WM triangulation gives perfect signal, AN reaches 69.2% on 5-digit MNIST
- **Position-invariant fallback**: WM triangulation falls back to pairwise unpositioned scoring when positional matching fails. No regression on existing domains.
- **Suffix matching breaks format lock**: `_positional_intersect()` tries progressively shorter context suffixes at position 0. Combined with multi-format teaching (raw ordered subsequences), this produces perfect WM signal for format-mismatched queries.
- **Multi-format teaching**: Raw sliding-window subsequences alongside relation triples give the positional index diverse access paths. Sequence completion 20%→81%, analogy 20%→58%.
- **Training budget matters for format generalization**: Analogy needs 2000+ episodes (not 500) to learn suffix-matched signals despite perfect WM signal quality. The AN converges slowly on format-mismatched problems.
- **Session-scoped WM writes**: For episodic tasks (context recall), cross-episode token accumulation dilutes signals. `begin_session()`/`end_session()` rolls back ephemeral sequences. Context Recall 18%→64% (500 eps), 76% (1000 eps).
- **P1 improvements cascade**: Format generalization (P1) improved Topic Continuation from 23%→85% with no additional work — confirms "generalize across domains" principle.
- **Fixed unknown position enables calibration**: For unanswerable questions, all options have identical zero WM signal. Fixing "unknown" to action 4 lets the AN learn positionally. 100% unknown detection, timidity decreases with training budget (87.3% at 1000 eps standalone).
- **Transformer AN head is a game-changer**: Self-attention over per-option signal channels lets the AN compare options and learn which signal to trust. Math +49%, Analogy +70%, Sequence +39%, Facts +18%, Calibration +13%. Every domain benefits. ~20% training time overhead.

### New Task Benchmarks (seed 42, unified WM)
```
Task              Cold   Interleaved   Grade   Previous
──────────────────────────────────────────────────────────
Category          58.5%    100.0%        A     80/81%
Sequence          80.7%     58.9%        A     20/19%  ← suffix match + multi-format
TextGen           46.5%     19.9%        C     34/35%
Analogy           19.9%     19.0%        F     19/20%  (57.7% with 2000 eps)
```
Suffix matching + multi-format teaching: Sequence 20%→81%, Analogy 20%→58% (2000 eps).

### Insight Benchmarks (seed 42, sessions)
```
Benchmark                Before    After    Grade
─────────────────────────────────────────────────
Context Recall            18.3%    63.5%      B     (75.9% at 1000 eps)
Topic Continuation        23.1%    85.3%      A
Confidence Calibration    21.0%    61.6%      B     (87.3% at 1000 eps standalone)
─────────────────────────────────────────────────
Average                   20.8%    70.1%      B
```
Context Recall: session-scoped WM writes prevent cross-episode contamination.
Topic Continuation: format generalization (P1) cascaded with no additional work.
Confidence Calibration: fixed unknown position lets AN learn "action 4 = I don't know." 100% unknown detection, timidity decreases with training budget.

---

## Current Environments
| Domain | Type | Status | WM |
|---|---|---|---|
| Token Math | Multiple choice | 95.3% (unified) | v2 |
| Facts QA | Relational triples | 81.1% (unified) | v2 |
| Text Prediction | Fill-in-the-blank | 49.5% | v2 |
| Image Classification | Patch tokens → digit | 47.4% (all-expand) | v2 |
| Category Membership | One-to-many lookup | 100% (interleaved) | v2 |
| Text Generation | Autoregressive | 98.3% | v2 |
| Analogy | Relational transfer | 57.7% (2000 eps) | v2 |
| Sequence Completion | Ordinal chains | 80.7% | v2 |
| Context Recall | Episode memory | 75.9% (1000 eps) | v2 |
| Topic Continuation | Topical coherence | 85.3% | v2 |
| Confidence Calibration | Self-knowledge | 61.6% (87.3% standalone) | v2 |
| Equivalence Proof | Multi-hop reasoning | Built, needs coverage | v2 |
| Knowledge Exchange | Cooperative multi-agent | +83.4% cooperation benefit | v2 |
| Adversarial Exchange | Deception resilience | Resilient to 75% deception | v2 |
| Trust Game | Iterated trust + reputation | 81.5% tournament winner | v2 |
| Self-Play | Multi-generation self-play | Oscillation without reputation | v2 |

---

## Technical Stack
- **Language:** Python 3.11+
- **ML:** PyTorch (neural nets), NumPy (WM internals)
- **Viz:** Pygame (interactive), Matplotlib (metrics)
- **No external RL libraries** — built from scratch
- **Repo:** github.com/qcruz/Labyrinth
