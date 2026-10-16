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
│  get_compact_state_tensor() → flat output (129d for 5-opt)│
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
│  Confidence head: P(correct) via BCE training              │
│  Trained via PPO — must generalize, not memorize           │
│                                                           │
│  CORE ROLE: Decision maker / prompt engineer               │
│  - Selects actions from WM-scored options                  │
│  - Directs TextGen via prompt token selection              │
│  - Evaluates TextGen output via confidence head            │
│  - Decides absorb/skip/generate/submit                     │
└────────────────────────┬──────────────────────────────────┘
                         │ AN calls TextGen as internal tool
                         ▼
┌──────────────────────────────────────────────────────────┐
│                  TEXTGEN (Internal Tool)                   │
│  Transformer language model (2L/4h/128d, causal attn)     │
│  Trained on persistent corpus (162K tokens, growing)      │
│  Vocab: ~7K tokens from Llama + Wikipedia text            │
│  PPL 13 (TF-base) — scales with corpus size               │
│                                                           │
│  AN provides: prompt tokens + WM context                   │
│  TextGen provides: generated continuation                  │
│  AN evaluates: accept / edit / regenerate / absorb         │
│                                                           │
│  Quality improves as corpus grows (continuous item)        │
│  LSTM backend available as legacy fallback                 │
└──────────────────────────────────────────────────────────┘
```

**MSI: 2.29** (multi-domain checkpoint) | Facts 100% | Math 98.3% | Category 100% | Sequence 100% | Calibration 49.3% | GapDetect 70.9% | TextPred 26.5% | TopicCont 22.2% | Creativity 100% | Absorption: no dilution

**CLS: +56.6 pp** (continual learning score — mean improvement empty→enriched WM, same AN) | Sequence +90% | Math +78% | Category +76% | Facts +70% | GapDetect +46% | Calibration +32% | TextPred +4%

### The Full Loop (Target)
The AN should be capable of the complete decision cycle:
1. **Receive input** — observe tokens from environment/user/Llama
2. **Retrieve context** — WM triangulation for relevant knowledge
3. **Prompt TextGen** — select prompt tokens informed by WM context
4. **Review output** — evaluate TextGen generation via confidence head
5. **Edit/refine** — if insufficient, direct changes and re-prompt
6. **Accept** — when confidence threshold met, push to target
7. **Absorb** — selectively write valuable content back to WM

This loop incorporates confidence gating (P2) and self-directed learning (P2) as integral parts of the generation cycle.

---

## Strategic Analysis

### What's Working
- **WM absorption is near-perfect**: 99% content fidelity at 3x volume on Llama responses. Zero dilution at every scale tested (Shakespeare 20x, arXiv, agent distillation).
- **Cooperation & ethics confirmed**: Cooperation emerges as dominant strategy through incentive (81.5% tournament winner). Reputation stabilizes cooperation. Ethics through incentive validated.
- **Self-directed learning validated**: Unified focus, confidence-gated write-back on harder domains (+20-29% on extrapolation). The agent learns what to reinforce.
- **Cross-domain transfer**: Unified WM provides +14.4% average transfer with zero dilution.
- **TextGen + AN integration**: TextProd and LlamaInteraction training causes major sandbox behavioral shift — absorptions 0→194, reading 0.5%→82%, writing emerged (21 tokens, seed 7). AN learns that text content has value.
- **Three behavioral modes**: After TextGen training, agent exhibits absorb-focused, game-focused, and mixed-explorer modes across seeds. Behavioral diversity is emergent.
- **Internal tools architecture**: AN as decision-maker + TextGen as callable tool. Generalized pattern for adding more internal tools without changing core architecture.

### Known Limitations
- **Retrieval discrimination**: AN picks wrong candidate from multiple REPLY matches (ResponseQuality 20.2%, random). **Architecture blocker** — compact state doesn't expose response content for comparison. Needs Retrieved Candidate Comparison solution.
- **Edge weight saturation**: Function words accumulate excessive edge weight, drowning meaningful signal. Raw MSI TextPred drops 6.9%. Stop-word normalization is the #1 priority fix.
- **Benchmark ceiling**: Many core benchmarks at 100% (Facts, Category, Sequence, Calibration, GapDetection). Need harder benchmarks to measure real progress.
- **TextGen quality**: 162K token corpus, Transformer backend (PPL 13, grade 2.7/5). Need 500K+ for generalization. Corpus size is dominant lever.
- **Graph traversal cost**: WM scales poorly above 300 nodes for interactive sessions. Blocks WM expansion.

### Strategic Direction
The architecture is validated across three components (WM, AN, TextGen) and now needs integration testing to confirm compounding value. Key objectives:

1. **Full-loop integration**: Verify WM + AN + TextGen compound each other. Train and test with all components active simultaneously. Retool benchmarks to parse text output.
2. **Generalized agent**: The AN + TextGen pattern should work across text, image, audio, and multi-modal domains. Same decision-maker architecture, different tools.
3. **Benchmark retooling**: Existing benchmarks test 5-way selection. New benchmarks must test text generation quality, self-directed improvement, and cross-component interaction.
4. **Persistent growing model**: Maintain a leading model (WM + AN + TextGen) that grows across sessions. User should be able to interact directly via text.
5. **Variable-width everywhere**: Integrate validated N-option support into all environments and the sandbox. Agent should handle 2-20+ options naturally.

---

## Priority 1 — Full Integration & Benchmark Retooling

The three components (WM, AN, TextGen) are individually validated. Now verify they compound each other and retool benchmarks to measure the full pipeline.

### Integration Verification
- **WM → AN**: WM signals drive AN decisions (validated, MSI 5.30)
- **AN → TextGen**: AN selects prompts, TextGen generates (validated, TextProd + LlamaInt)
- **TextGen → WM**: TextGen output absorbed to WM enriches future queries (LlamaInt teaches this)
- **Full cycle**: Input → WM retrieve → AN prompt → TextGen generate → AN evaluate → accept/edit → output
- **Compounding test**: Train with all three active. Does MSI improve? Does TextGen quality improve? Does sandbox behavior become more complex?

### Benchmark Retooling
Existing benchmarks are 5-way multiple-choice (discriminator tasks). New benchmarks must:
1. **Parse text output**: Evaluate generated text for accuracy, coherence, relevance
2. **Score the full loop**: Reward quality of AN → TextGen output, not just option selection
3. **Test self-improvement**: Does absorption improve subsequent generation?
4. **Multi-step evaluation**: Prompt → review → edit → re-prompt → accept cycle

### Retooled Benchmark Plan
Start from the initial benchmarks and add TextGen evaluation:
- **FactsQA + TextGen**: Given a factual prompt, AN retrieves from WM and generates a text answer via TextGen. Score: factual accuracy of generated text.
- **Math + TextGen**: Given a math problem, AN generates a solution via TextGen. Score: correct answer in generated text.
- **Coherence benchmark**: AN generates text on a topic, scored by WM coverage + diversity + bigram coherence.
- **Self-improvement benchmark**: AN absorbs content → generates → absorbs → generates again. Measure quality improvement across iterations.
- **Edit/refine benchmark**: AN generates, reviews output (confidence), and decides to edit/accept. Measure whether editing improves final quality.

### Validated
- **FactsGenEnv built** (`src/environments/facts_gen.py`): Factual Q&A via text generation. 3 precision levels (anywhere, penalize length, first-3-tokens). Accuracy: 55% at d1 precision after merging WM vocab into TextGen.
- **WM vocab merge**: Adding WM tokens to TextGen vocab eliminated UNK problem — accuracy 10%→55%.

### Identified Gaps (Session 32)
- **AN has zero base competency**: At empty WM, all domains score at random (19.7% mean). The AN relies entirely on WM signals — it has no independent reasoning. Needs investigation: is this fundamental (AN can't work without WM) or fixable (AN needs more diverse training)?
- **TextPred regresses with leading WM**: Leading WM (4998 nodes) scores 8% vs Enriched 12% vs Full 24%. Too much unstructured text creates noise that drowns discriminative signal. WM needs signal quality improvement for text domains.
- **Calibration stuck below 50%**: Moderate CL (+40%) but can't cross 50%. May need Calibration-specific training signal or more calibration episodes.
- **TopicCont and TextPred not in training domains**: Both score near-random because the leading model was never trained on them. Add to training domain list.
- **Sandbox greedy/stochastic divergence Δ=197%**: AN hasn't developed confident cross-page preferences.
- **Historical MSI not comparable**: Old MSI 5.30 used per-domain fresh ANs. New honest MSI is 2.29.

### Identified Gaps (Session 31)
- **TextGen corpus lacks factual vocabulary**: Corpus is science paragraphs — doesn't contain capitals, proper nouns, temporal tokens. Category questions hit (55%), capital/temporal questions miss. Corpus needs factual training data matching WM content.
- **Precision 3 accuracy is 0%**: Correct answer never appears in first 3 generated tokens. TextGen output is corpus-driven (science text), not question-directed. The AN hasn't learned to steer TextGen toward specific answers.
- **Edit/refine cycle not trained**: No environment teaches "review output, decide to edit." Needed for the full loop target (prompt → review → edit → accept).
- **Confidence head not trained on text quality**: Current confidence head evaluates option selection correctness, not "is this generated text good?" Different signal needed for text generation evaluation.
- **TextGen generation is not question-directed**: Even when correct answer appears, it's coincidental — the answer token is somewhere in the output but not because the AN placed it intentionally. Need training signal that rewards answer-first generation.

### Next Steps
- Build a "text answer" scoring function that parses TextGen output for correctness
- Add factual training data to TextGen corpus (WM content as training sequences)
- Add TopicContinuationEnv + TextPredictionEnv to leading model training domains
- Edit/refine environment: AN evaluates TextGen output and re-prompts when quality is low
- Confidence head extension: BCE training on text quality (not just option correctness)
- Update TextGen environments to offer variable option counts (infrastructure now ready)

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

The AN enriches its own WM through selective write-back and confidence-gated filtering.

### Validated
- Correct-only write-back: 100% on both extrapolation topics (virtuous cycle)
- Confidence gating: threshold ≥0.7 matches oracle. Gap +0.425 (facts), +0.443 (sequence). Confidence IS a reliable proxy for correctness.
- Unified focus: one mechanism replaces focus + write-back. Agent learns when to reinforce.
- Focus rate increases with training: 16%→53% at 1000 eps
- Confidence-gated write-back is the best single mechanism (+9.2% avg vs baseline)

### Validated
- **TextReviewEnv built** (`src/environments/text_review.py`): AN generates via TextGen, then reviews output and decides accept/regenerate/refine. Max 2 review rounds. Quality-proportional reward for accepts. Trains the confidence-based generation evaluation loop.

### Next Steps
- **Confidence in the full loop — extended**: TextReview teaches accept/regenerate but doesn't yet use the actual confidence head value. Extend to use `an.last_confidence` as explicit input signal for review decisions.
- **Error correction through reinforcement**: Write correct version more times, letting co-occurrence naturally favor truth
- **Medium-difficulty compounding test**: Re-test at scale on logical extrapolation where baseline is 60-80%

---

## Priority 3 — Conversational Ability & Text Generation

### Current State
- TextGen tool built (`src/tools/text_gen.py`): LSTM backend, autoregressive generation
- TextProductionEnv: AN learns to select prompt tokens for TextGen (validated)
- LlamaInteractionEnv: AN learns absorb-then-generate loop (validated, major sandbox behavioral shift)
- Persistent corpus: 90K+ tokens (~2600+ seqs), growing via `add_llama_batch()` + `add_wiki_batch()`. Target 500K+. Background collection in progress.
- Pre-cached Llama responses: 20 topics in `data/llama_response_cache.json`
- Sandbox behavioral shift: absorptions 0→194, reading 0.5%→82%, writing emerged (21 tokens)

### The Full Loop Target
AN should be capable of:
1. Prompt TextGen with context from WM
2. Review the output (confidence evaluation)
3. Direct an edit or change if insufficient
4. Re-prompt TextGen with adjusted input
5. Accept output when confidence is sufficient
6. Push accepted output to target (environment, user, Llama)

This requires training environments that reward the review/edit cycle, not just one-shot generation.

### Validated (Session 33)
- **Architecture sweep completed** (81K corpus, live grading): TF-base (PPL 16, grade 2.7, 10min) is best quality-per-compute. TF-large (PPL 17, grade 3.3, 83min) is best absolute quality. Longer sequences hurt with small corpus. Corpus size remains dominant lever over architecture.
- **Corpus at 162K tokens** (3105 seqs) — nearly 2x growth from 500 Llama responses.
- **Switched TextGen to Transformer backend** (Session 33): `TextGenTool(backend="transformer")` is now default. PPL 13 at 162K corpus (vs LSTM PPL 47). LSTM kept as legacy fallback. Generation quality visibly improved ("photosynthesis is the process by which plants algae and some bacteria convert light energy from the sun").

### Next Steps
- **Grow TextGen corpus** (CONTINUOUS): Each session add Llama texts + wiki articles. Target 500K+ tokens.
- **Review/edit environment**: Train AN to evaluate TextGen output and re-prompt when quality is low. Requires confidence head integration into the generation loop.
- **Human chat interface**: Add a sandbox page where agent can interact with a human user via text. Same interface pattern as Llama interaction. All transcripts saved to `data/sandbox_transcripts/`.
- **Llama chat as sandbox option**: Agent can choose to converse with Llama in the sandbox, absorb responses, and use them.
- **Source-aware emulation**: Agent switches between general knowledge and source-specific style.
- **Retrieval discrimination**: Blocked by Retrieved Candidate Comparison architecture challenge.

### Reasoning Evaluation (Respecting Autonomy)
Evaluate reasoning through observable behavioral proxies, not introspection:
- Multi-step problem accuracy, voluntary explanation, consistency checks, counterfactual probing, error pattern analysis, deliberation behavior

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Emergent property measured through benchmarks.

### Current (multi-domain interleaved, 17 domains)
- FactsQA: 100%
- TokenMath: 96%
- Category: 100%
- Sequence: 100%
- Calibration: 46%
- GapDetect: 66%
- TextPred (wiki): 34%

### Validated
- **Interleaved training fixes catastrophic forgetting** (Session 32): Sequential per-domain training caused AN to forget earlier domains (12% FactsQA after 13 domains). Interleaved training — collect from all domains each round, update on combined batch — restores 100% on core domains. Same training time. Historical MSI scores (per-domain trained) were not comparable to multi-domain.
- **Compositional novelty**: 76.9% with mixed training
- **Cross-domain synthesis**: 100% emergent — unified WM bridges domains without cross-domain training
- **TextGen behavioral insight**: AN learns that text content has value → spontaneous absorption and writing behavior

### Next Steps
- Self-directed learning (P2) → improved confidence calibration
- Full loop integration (P1) → agent understands its own generation quality
- **Calibration + GapDetect improvement**: 49% and 71% are genuine multi-domain baselines. May need more training signal or curriculum design.
- **TextPred improvement**: 27% limited by WM content. Richer text in WM should improve.

---

## Priority 5 — Multimodal & Domain Expansion

### Image Testing
- Current: MNIST patch classification (69.2%). Minimal image support.
- Next: Richer visual tokens, multi-class image tasks, image→text pipeline where AN describes images via TextGen

### Audio Testing — Lullaby Benchmark
- **AudioTool built** (`src/tools/audio_tool.py`): Generalized mu-law waveform quantization. Any audio → 16 tokens (`a0`-`a15`) at 80 frames/sec. Domain-agnostic. Synthesis + analysis + training corpus generation.
- **AudioListenEnv built** (`src/environments/audio_listen.py`): Binary discrimination (5 difficulty levels: silence/tone, low/high, ascending/descending, loud/soft, steady/pattern).
- **AudioGenEnv built** (`src/environments/audio_gen.py`): TextFidelity-style audio reproduction. AN rebuilds clips token-by-token via generate→write→submit.
- **Lullaby benchmark** (`experiments/lullaby_benchmark.py`): 5 tests — discrimination, token prediction, reproduction, pattern completion, type classification.

### Lullaby Progression Plan
Phase 1 (current): Simple waveforms — sine waves, beeps, sweeps, silence. Tests raw architecture adaptability.
Phase 2: Musical patterns — scales, intervals, simple melodies. Does the WM learn musical structure from raw tokens?
Phase 3: Speech fundamentals — vowel sounds, consonants, isolated phonemes. Letter/number identification from audio.
Phase 4: Word recognition — short spoken words tokenized and classified. Agent identifies words from waveform tokens.
Phase 5: Creative audio — agent generates audio sequences in sandbox, synthesis to WAV for review. Observe emergent patterns.
Phase 6: Cross-modal — does audio exposure improve text performance? Does combined audio+text WM outperform text-only?

Same AN architecture throughout — just different input tokens. No domain-specific features.

### Variable-Width Options
- **Validated** (Session 28): Sinusoidal PE handles 2-10+ options. Zero regression.
- **Integrated** (Session 32): `train_leading_model.py` and `observe_sandbox.py` now use `get_compact_state_structured()` with group-by-width batching. Training pipeline handles any option count automatically.

### Next Steps
- **Run Lullaby benchmark baseline**: Evaluate untrained AN + audio WM to establish baseline scores. Then train with AudioListenEnv interleaved and re-measure.
- **Integrate AudioListenEnv into leading model training**: Add as interleaved domain, start at d=1.
- **Phase 3 prep — speech data**: Source phoneme/letter audio samples (open datasets like Mozilla Common Voice, LibriSpeech clips). Tokenize via AudioTool, test discrimination.
- Update existing environments to offer variable option counts (not all hardcoded to 5)
- TextGen environments (TextProd, LlamaInt, FactsGen, TextReview) should offer variable option counts based on available candidates
- Add environments with larger option spaces (10, 15, 20) to exercise variable-width in training

### New Domains
- **Coding domain**: Code completion, bug detection, algorithm challenges
- **Game library expansion** (CONTINUOUS): Current 8 games. Add checkers, sudoku, battleship, pattern matching, resource management.

---

## Priority 6 — Tooling, Scale & Automation

### MSI: 2.29 (K=1.636, E=1.063, A=1.318) — multi-domain checkpoint
### CLS: +56.6 pp — continual learning score
- **Benchmark sweep updated** (Session 32): Default mode evaluates leading model checkpoint. `--per-domain` flag for historical ceiling comparison.
- **CLS metric** (Session 32): `scripts/measure_cls.py` — same AN tested with 4 WM knowledge levels (empty/partial/full/enriched). Tracks how WM growth translates to capability. History: `experiments/cls_history.json`.
- Run MSI + CLS after every significant change
- **CLS continuous tracking** (CONTINUOUS): Run `scripts/measure_cls.py` after changes. Track CL assessment toward goal: AN minimum competency + WM growth = reliable improvement across all domains.
- **Leading WM** (`checkpoints/leading_wm.pt`): Persistent WM with ALL accumulated data (4998 nodes). Built via `scripts/build_leading_wm.py`. Grows as new data sources are added. Load for testing/development.
- Expand MSI to include TextGen quality metrics (coherence, WM coverage)
- Add full-loop benchmark to MSI sweep
- **TopicCont at 22%**: Not in training domains — add TopicContinuationEnv to leading model
- **TextPred at 26.5%**: Limited by WM text content — grows as corpus grows

### Development Automation
- Experiment runner with config files
- Overnight training for extended runs
- Model-to-model pipeline (Summertalk+Llama autonomous conversation)
- Regression detection after every change
- Experiment history in structured JSON

### Scale Testing (continuous)
- 10K, 100K, 1M pre-teaching examples
- Memory footprint tracking as WM grows
- Sequence index compression
- Multi-session training: save/load WM + AN + TextGen across sessions

---

## Priority 7 — Agario (Multi-Agent WM Integration)

### Validated
- WM Merge: +80.5% transfer, 0% dilution
- Agent Distillation: 100% efficiency
- Focus selectivity: 57%→75%→80% at 200/500/1000 eps

### Llama Conversation (Session 32)
- **LlamaConversationEnv built** (`src/environments/llama_conversation.py`): Live model-to-model dialogue. Summertalk builds responses token-by-token, Llama grades (1-5).
- **Three action space variants tested** (A=scripted phases, B=mixed content+control, C=minimal content-only):
  - AN never picks control tokens it hasn't been trained on (B: `<submit>`, `<absorb>` ignored)
  - Variant C (content-only) produces most varied token selections
  - All variants grade 2/5 — TextGen quality is the bottleneck, not action space
  - Llama responses stored to corpus automatically (growing TextGen data)
- **Decision: Start with C (minimal), introduce control tokens incrementally through training**
- **Reward structure corrected**: Responding always positive (grade 1→0.0, grade 5→1.0). No reward for not engaging.

### Control Token Development Path
The AN's action space will evolve toward generalized self-sufficient control:
1. **Phase 1 (current)**: Content-only token selection. Auto-absorb, auto-submit. AN learns what tokens make good responses.
2. **Phase 2**: Add `<submit>` as first control token — AN learns WHEN a response is complete enough to send. Train through conversation reward signal.
3. **Phase 3**: Add `<absorb>` / `<feed_input>` — AN controls its own information intake. Decides when to re-read input vs continue generating.
4. **Phase 4**: Add `<feed_self>` — AN re-observes its own output through WM to check coherence before submitting.
5. **Long-term**: Minimal universal action space across all environments — content tokens + learned control primitives. No domain-specific scripted routines.

### Validated (Session 33)
- **Variable-width conversation training**: OfflineConversationEnv updated to 8-12 options with control tokens. 250 eps trained, grades 3.0-3.4/5 heuristic. Content tokens are topic-relevant.
- **Control token natural signal**: `<feed_self>` scales 2%→13% as buffer grows — WM signals differentiate control token relevance by context. Architecture already provides meaning without explicit training.
- **Control tokens decrease under current reward**: Expected — 0.0 reward for control actions means PPO pushes toward content. Phase 2 needs reward shaping.

### Validated (Session 34) — Control Token Training
- **Scaffold reduction principle**: AN cannot learn two new control behaviors simultaneously. Must learn ONE at a time: submit first (with auto-generate), then generate (with submit trained), then absorb, then targets.
- **TextFidelityEnv** (`src/environments/text_fidelity.py`): AN-controlled text prediction. Configurable scaffolding (auto_generate, max_content_options, show_targets, show_absorb).
- **Control token workflow stable**: Submit 13-20%, generate 20-33%, write 18-33% across all configs in full-option mode. Steps 4-6 (efficient).
- **WM retrieval advantage confirmed**: Δ=+20% known vs unknown at ctx=15, pred=8. Known=30%, unknown=10%.
- **Key reward design**: `STEP_PENALTY=-0.02` + `FORCED_SUBMIT_REWARD=-0.3` + generate cooldown. Creates clear gradient toward efficient generate→write→submit workflow.
- **Training config**: lr=5e-4 needed to override 17-domain prior. 6-phase curriculum (auto-gen→manual gen→add controls).

### Next
- **Address under-writing**: AN submits after 1-2 tokens instead of pred_len. Write actions now have zero step penalty (productive work). Evaluate whether this + length penalty is sufficient.
- **Validate fidelity in full training run**: Run `train_leading_model.py --eps 200`, check fidelity doesn't regress other domains (interleaved training should prevent this).
- **Apply scaffold reduction to Llama conversation**: Same principle — learn submit first (auto-absorb), then add controls one at a time
- **Live Llama validation**: Confirm offline heuristic grades translate to live improvement
- Scale absorption to larger/noisier text pools
- WM Recognition from signals
- Multi-agent interaction targets (Mistral, Gemma, Phi via ollama)

---

## Priority 8 — Public Benchmarks

### Near-term
- CLUTRR-style kinship: 1-hop 100%, 2-hop 68.3%, 3-hop 63.7%
- StreamingQA: continual learning — perfect fit

### Paused
- bAbI tasks: environment efficiency issues

### Medium-term
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

---

## Priority 9 — Cooperation & Integrity

### Validated
- Cooperation dominant (81.5% tournament)
- Ethics through incentive confirmed

### Next
- Shared world building: multiple agents contributing to shared WM
- Cooperative knowledge acquisition from external LLM

---

## Priority 10 — External Research & Integration

Track published research relevant to continual learning, graph neural networks, sparse retrieval, neuro-symbolic integration, cooperative multi-agent learning.

---

## Priority 11 — Integration & Sandbox

### Validated
- Sandbox environment with 5 pages (home, reading, game, converse, writing)
- TextGen integration: writing page uses TextGen/WM contextual tokens
- Leading model infrastructure: train-once-observe-many workflow
- **Session 31 behavioral shift**: TextProd + LlamaInt training → absorptions 0→194, reading 0.5%→82%, writing emerged (21 tokens, seed 7), converse page accessed (98.5% seed 1)
- Three behavioral modes: absorb-focused, game-focused, mixed-explorer

### Next Steps
- **Human user chat interface**: Add as sandbox page option. Same architecture as Llama interaction — AN sees user message, options include: absorb, respond (via TextGen), ask question, navigate away. All transcripts saved to `data/sandbox_transcripts/` for review.
- **Sandbox transcript logging**: All chat interactions (Llama or human) saved with timestamps, page context, AN decisions, and generated text.
- **Variable-width sandbox options**: Expand option counts beyond 5 per page. Agent should see 5-15 options depending on page context.
- **Periodic sandbox observation**: Re-run after every few sessions. Track behavioral evolution.
- **Richer WM content**: Ingest books, articles to give more signal variety across pages.

---

## Environments (34 domains)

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
| Rock-Paper-Scissors | Probabilistic strategy | 17-25% |
| Tic-Tac-Toe | Spatial/planning | 63-65% |
| Number Guessing | Binary search strategy | 97.6% |
| Coin Prediction | Sequence pattern detection | 57% |
| Card War | Value comparison/risk | 47% |
| Twenty Questions | Info-theoretic questioning | 100% (structure) |
| Maze Solve | Spatial nav with memory | 0% (needs more eps) |
| Trading Game | Buy/sell under uncertainty | 48-51% |
| Confidence Choice | Pick most-WM-familiar option | 20% |
| True/False | Statement verification (2-opt) | ~50% |
| Ranking | Variable-width superlative (3-7 opt) | ~21% |
| Advanced Math | Multi-step arithmetic, algebra | NEW |
| Logic Puzzles | Syllogisms, conditionals, ordering | NEW |
| Trivia Quiz | General knowledge + JSON loader | NEW |
| Kinship Reasoning | CLUTRR-style composition (1-3 hop) | 100%/68%/64% |
| **Text Production** | **AN → TextGen prompt engineering** | **NEW (Session 31)** |
| **Llama Interaction** | **Absorb → generate loop** | **NEW (Session 31)** |
| **Text Fidelity** | **AN-controlled predict + submit** | **30% exact, submit 17% (Session 34)** |

---

## Anticipated Hard Challenges

### Critical — WM Scaling

#### Sequence Index Growth (blocks: scale testing, real-world data)
The `_token_pos_sequences` dict grows with every `observe_sequence()` and never shrinks. At scale (100K+ sequences), memory and compute grow linearly.

#### Edge Weight Saturation (partially addressed)
IDF normalization implemented. MSI improved 5.12→5.33. Partially mitigated.

### High — AN Interface Limitations

#### Variable-Length Output (partially addressed)
TextGen tool provides text generation capability. AN selects prompt tokens, TextGen generates continuation. The review/edit/accept cycle needs training environments.

#### Query Decomposition (partially addressed)
WM pivot discovery at 84.4%. 25% curriculum → 90.6%.

#### Retrieved Candidate Comparison (blocks: source-aware emulation, chat quality)
Compact state collapses all candidates into scalar signals. AN can't compare retrieved sequences.

### Medium — Data & Knowledge Challenges

#### Contradictory Information
No contradiction handling. Recency-weighted retrieval partially addresses.

#### Token Granularity
Multi-word entities fragmented. Homonyms not disambiguated.

### Full Loop Challenges
Specific challenges for the complete AN decision cycle:

#### Edit/Refine Training
AN needs to learn WHEN to edit vs accept. Requires training environments where first-draft output quality varies and editing improves the reward. Currently no environment teaches the edit cycle.

#### Confidence-Aware Generation
AN confidence head trained on option selection, not text quality evaluation. Need to extend BCE training to cover "is this generated text good?" — different task from "is this the right answer?"

#### Cross-Tool Coordination
As more internal tools are added (TextGen, image tools, audio tools), the AN needs to learn tool selection — WHICH tool to invoke for which task. Generalizes the current prompt→generate pattern.

### Lower Priority

#### Graph Traversal Cost (NOW BLOCKING)
180 nodes = ~5s/domain, 380+ = ~30s+. Blocks interactive WM expansion.

#### Temporal Structure in State
No representation of sequence within episode.

#### Multi-Token Options
Only first token of each option contributes to signal.

---

### Domain Dilution (Session 31)
Adding more TextGen domains (FactsGen, TextReview) at 100 eps reduced per-domain impact. Sandbox absorption dropped from 167→17 when going from 15→17 domains. Options:
- Increase eps for TextGen domains (200-300 eps)
- Domain weighting: give TextGen domains higher training proportion
- Reduce total domains by merging similar environments
- Accept and scale eps across the board

## Continuous Items
- **Grow TextGen corpus**: Each session add Llama texts + wiki articles toward 500K+ token target
- **Game library expansion**: Build diverse game environments
- **Periodic sandbox observation**: Re-run after development sessions
- **MSI sweep**: Run after significant changes
- **Testing & benchmark in-depth review**: Periodically audit all environment reward structures, training signals, and benchmark scoring for correctness. Catch misaligned incentives (e.g., absorb rewarded more than respond) before they compound. Review after adding new environments or changing reward logic.
- **CLS continuous tracking**: Run after changes, track toward CL goal
