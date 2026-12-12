# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Score snapshot after Session 81

See the [session log](../../SESSION_LOG.md) for subsequent experiments.

**Post-S81 architecture (3 domains, epoch 139, leading WM 45K nodes / 2.8M edges):**

| Domain | Level | RunAvg | Rand | pp>R | Status |
|--------|-------|--------|------|------|--------|
| TokenMath | D19 | 27.2% | 50% | -22.8 | Recovering post-buffer-separation |
| GenTrain | D17 | 23.8% | 50% | -26.2 | Recovering |
| TextProd | D6 | 24.6% | 50% | -25.4 | Recovering |

**PI: 0.0** (all below random — architecture reset in progress)

Controls: 23 active (all control tokens enabled including readActivation). Buffer separation: string_buffer starts empty, only control tokens fill it. Rich edge metadata (7-field) + edge splitting active. Checkpoint: `checkpoints/training_history.json` (epoch 139).

**Key architecture changes (S80-S81):**
1. Pure-activation control tokens — no reliance on text buffers separate from WM
2. Buffer separation — env input activates WM only, buffer starts empty
3. `readActivation` control — AN must explicitly read WM activation into buffer
4. Rich edge metadata — connection_strength, threshold, edge_activation per edge
5. Edge splitting — parallel edges for distinct co-occurrence contexts (strict policy)

**MSI/CLS not current** — last run was S46. Need fresh run after architecture stabilizes.

---

## Priority 1 — Training Pipeline & Architecture Stabilization

Stabilize the new buffer-separation + rich-edge architecture, then expand domains.

### Next Steps
- **Monitor edge splitting**: Track split_edges and split_pairs in training output after checkpoint rebuild. Confirm counts stay reasonable (< 1% of total edges). Adjust policy constants if needed.
- **Add WM diagnostics to training output**: Include split_edges, split_pairs in epoch logging so dashboard can display them.
- **Recovery tracking**: Monitor TokenMath/GenTrain/TextProd accuracy recovery after buffer separation. Expected: AN learns readActivation→query_sequence workflow within 50-100 more epochs.
- **Domain expansion**: Once accuracy recovers to above random on current 3 domains, re-add domains incrementally (FactsQA, Category, Sequence first — easiest).
- **De-escalate difficulty levels**: Current D19/D17/D6 may be too aggressive post-architecture-change. Consider resetting to D1-D3 for faster convergence.
- **Fresh MSI/CLS run**: Stale since S46. Run after architecture stabilizes.
- **New control tokens using edge metadata**: Design signals/controls that leverage connection_strength, threshold, edge_activation (e.g., query by edge activation, retrieve only strongly-connected edges).

### Known Gaps
- **All domains below random (S81)**: Buffer separation broke learned workflows. Recovery pattern visible but slow.
- **Equiv control-looping trap (S50)**: Collapses to review=100% in greedy eval.
- **Generation gap**: TextGen generates science-heavy fragments regardless of topic. Corpus-limited.
- **AN zero base competency**: 19.7% at empty WM = random (confirmed S46 CLS).
- **MSI/CLS stale**: Last run S46.

### Validated
- **Buffer separation (S81)**: Environment input activates WM only, string_buffer starts empty. Only control tokens fill buffer.
- **readActivation control (S81)**: Builds string_buffer from WM activation (>0.65 cutoff). Already getting 1.9% usage.
- **Rich edge metadata (S81)**: 7-field edges with connection_strength, threshold, edge_activation. Backward-compatible migration.
- **Edge splitting (S81)**: Strict policy (count>=50, 3x threshold, >0.3 abs, max 2 splits/pair). Decays naturally.
- **Pure-activation controls (S80)**: All 22+ control tokens operate on _ctx_activation, not text buffers.
- **Dashboard control token % (S81)**: Total percentage display in AN tab.
- **Scoring AN replay buffer (S76)**: Prevents cross-domain scoring weight overwrite.
- **Context stripping fix (S57)**: TokenMath +25pp, Equiv +18pp.
- **Baseline fingerprint caching (S77)**: ~12% speedup on WM signal computation.

---

## Priority 2 — Self-Directed Learning (AN → WM Write)

### Next Steps
- **Absorb training & refinement**: Cost controls in place (consecutive penalty, escalating cost, cap at 6/episode). Absorb fires ~637/ep. Memory domain still stuck — absorb creates co-occurrence edges but not ordinal structure.
- **SelfTrain autonomous learning loop**: Phased build (corpus write access → data collection tools → collect+append → TextGen fine-tuning → gap-driven topic selection → full autonomous loop).
- **SelfQuiz — automated training domain generation**: Model creates its own fill-in-the-blank MC domains from absorbed corpus data.
- **DreamState — WM token decomposition and composition**: Sub-function of sleepstate. Decomposition (token splitting) and Composition (bigram merging) both implemented in sleepstate. Need to evaluate effectiveness.

### Validated
- Absorb ungated (S53), cost controls in place
- Sleepstate decomposition + recomposition operational

---

## Priority 3 — Conversational Ability & Text Generation

### Next Steps
- **TextGen corpus expansion**: Current corpus science-heavy. Add dialogue-rich texts. Target 5M+ tokens.
- **TextGen architecture scaling** (future): Current 2L/4h/128d → evaluate 4L/8h/256d.
- **Dedicated TextGen training domain**: Simple text completion where generate→submit is the only path. Bridge the gap to D9 (generate-required) on other domains.
- **Review/edit environment**: Train AN to evaluate TextGen output and re-prompt when quality is low.

### Validated
- TextGen loaded and available to all domains (S56)
- LlamaConversation full pipeline (S56) — replaced by TextFidelity (S70)
- Human chat interface: `scripts/chat_sandbox.py`

---

## Priority 4 — Model Insight (In-Sight)

Core identity. Measured through benchmarks.

### Next Steps
- **Control token design philosophy (S87)**: Controls serve two purposes: (1) **Functionality** — ensure the model has the action ability to interact with environments (submit, generate, absorb, buffer I/O), and (2) **Data analysis** — algorithms for parsing WM node/edge data that output either activation state changes, buffer writes, or environment actions. Audit both categories regularly: are all functional needs covered? Are the most useful graph algorithms represented?
- **Spoke signal exploration**: Investigate the "spoke signal" concept — when a WM node is activated, the pattern of its outgoing edges (neighbor count, weight distribution, edge diversity) may carry discriminative signal independent of the neighbor identities. A node with 3 strong spokes to known tokens vs 50 weak spokes to noise tokens looks fundamentally different. Could be a compact per-node feature the AN uses for confidence/novelty estimation. Explore: (1) define spoke fingerprint (degree, mean/max/std edge weight, top-K concentration ratio), (2) test discrimination power on correct-vs-wrong options, (3) if promising, add as WM channel(s).
- **Predictive head retargeting (S87)**: Confidence head now predicts familiarity direction (sigmoid of fam_delta). Novelty head now predicts state change magnitude (sigmoid of L1 fingerprint delta). Both self-supervised — no teacher labels. Monitor: conf separation should appear, nov discrimination should appear, value MAE should decrease as inputs improve.
- **Train query→optionState→submit sequence**: AN currently skips queries — goes straight to optionState→submit.
- **Train AN on SignalRecognitionEnv**: Measure empty-WM accuracy after training — target >30%.
- **Rephrase/format via TextGen**: Control token that passes context to TextGen for cleaning.
- **Bootstrap test**: Can a signal-trained AN build a useful WM from scratch by choosing what to absorb?
- **AN-directed retrieval (Phase 2)**: Query tokens implemented (S45). AN currently skips them.

### Validated
- Content selection as trainable PPO step (S46)
- Control token ID channel (S45)
- Submit-based content selection (S45)
- Context enrichment suite implemented (S48)
- Progressive control scaffold (S50)

---

## Priority 5 — Multimodal & Domain Expansion

### Next Steps
- Audio difficulty progression: bump to d=2 once d=1 shows improvement
- Image domain: richer visual tokens, multi-class tasks
- **New environment brainstorm (S77)**:
  - Multi-step reasoning — chain of intermediate steps, each requiring a control decision
  - Tool selection — env presents a task, AN must pick which internal tool is most helpful
  - Dialogue — multi-turn conversation where WM context from prior turns matters
  - Reactivate existing envs: `pattern_match`, `context_recall`, `logical_extrapolation`, `trivia_quiz`

---

## Priority 6 — Tooling, Scale & Automation

### Next Steps
- **WM scaling bottleneck**: `get_compact_state_activated` cost grows with WM size and context length. At 8K nodes/84K edges, TokenMath took 200s/episode. Sparse WM (866 nodes) runs same in 1s. Need architectural solution.
- **Dashboard improvements (S77)**: Domain picker with presets, max epoch input, tabbed UI (Training/AN/WM). Feed source toggles. Epoch time + WM size overlay.
- **Node-permissive / edge-strict forgetting**: Nodes are cheap, edges drive compute. Let node count grow freely while making edge forgetting more aggressive.
- Expand MSI to include TextGen quality metrics
- Automated regression suite
- Corpus growth automation

### Validated
- MSI+CLS automation (S40)
- Desktop app via PyWebView (S76)
- Dashboard WM tab with feed toggles (S77)

---

## Priority 7 — Multi-Agent & Self-Play

### Next Steps
- Self-play arena: Two AN instances competing in games
- Shared world building: multiple agents contributing to shared WM
- Multi-agent targets (Mistral, Gemma, Phi via ollama)

### Validated
- Scaffold reduction for Llama conversation (S40)

---

## Priority 8 — Public Benchmarks

### Next Steps
- StreamingQA: 83.3% final accuracy, BWT=0%
- CLUTRR: re-measure after Kinship training
- SuperGLUE subset (BoolQ, CB, RTE)
- ARC (AI2 Reasoning Challenge)

---

## Priority 9 — Cooperation & Integrity

### Next Steps
- Phase 3: Self-play with two AN instances at different WM levels
- Reputation-based partner selection

---

## Priority 10 — External Research & Integration

### Key Papers (reviewed S39)
- **DRIFT** (Sun et al., 2026): Task-free continual graph learning
- **NeSyBiCL** (Banayeeanzade & Rostami, 2025): System 1/2 split validates WM+AN architecture
- **Knowledge Graphs as Grounded World Models** (2026): Direct parallel to WM token graph

---

## Priority 11 — Integration & Sandbox

### Next Steps
- Cross-domain transfer tracking
- Game expansion: crosswords, constraint satisfaction, cooperative games
- Periodic sandbox observation
- Train on ReadingComprehension + LiteraryUnderstanding

### Validated
- Human chat interface (S39)
- Book library (S42): 25 fiction titles, 3.1M tokens
- Sandbox library page + game menu (S42)

---

## Anticipated Hard Challenges

| Challenge | Severity | Status |
|-----------|----------|--------|
| Architecture reset recovery | High | Buffer separation dropped all domains below random. Recovery in progress (S81). |
| WM graph traversal cost (45K nodes) | High | Band fingerprint caching (12%). Leading WM at 2.8M edges. |
| Edge splitting ballooning risk | Medium | Strict policy in place. Needs monitoring after first checkpoint rebuild. |
| Sequence index growth (unbounded) | High | Rich edge metadata may eventually replace _token_sequences. |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| AN base competency (zero at empty WM) | Medium | 19.7% = random |
| Domain dilution (20 domains / 3 per epoch) | Medium | Currently only 3 domains active during recovery. |
| TextGen generate pipeline untrained | Medium | No domain has successfully used D9 generate mode |

---

## Standardization Items
- **Blank placeholder standardization**: Audit all domains and DB generators for inconsistent blank/gap placeholders (`[BLANK]`, `___`, `__`, `?`, etc.). Standardize to `?` across all cloze/fill-in-the-blank environments. Currently done: GenTrain (`?`), TextProd (`?`), WikiComp (`?`). Need to audit: any new domains, math_db if applicable, any hardcoded fallback contexts.

## Continuous Items
- Project cleanup & doc sync (every 5 sessions or after major changes)
- Grow TextGen corpus toward 5M+ tokens
- Periodic sandbox observation
- MSI + CLS after every significant change
- Benchmark/reward audit after adding new environments
