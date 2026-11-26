# Labyrinth — Roadmap

Actionable priorities only. Completed results live in `SESSION_LOG.md`. Milestones in `MILESTONES.md`.

---

## Current Scores

**Incremental training v43 (S77, 20 domains, epoch 315, persistent WM ~8.7K nodes checkpoint / ~25K during training):**

| Domain | Level | RunAvg | Rand | pp>R | Eps | Status |
|--------|-------|--------|------|------|-----|--------|
| WikiComp | D1 | 54% | 50% | +4 | 46 | OK |
| AdvMath | D1 | 50% | 50% | +0 | 47 | At random |
| TokenMath | D2 | 37% | 33% | +4 | 35 | OK |
| SignalRec | D2 | 35% | 33% | +2 | 43 | OK |
| Analogy | D2 | 29% | 33% | -4 | 43 | Below random |
| Comedy | D3 | 27% | 25% | +2 | 7 | OK |
| Equiv | D3 | 26% | 25% | +1 | 32 | Marginal |
| Memory | D3 | 25% | 25% | +0 | 40 | Stalled |
| Fidelity | D3 | 0% | 25% | -25 | 40 | **Dead** |
| Category | D4 | 22% | 20% | +2 | 36 | Marginal |
| EpiRecall | D4 | 28% | 20% | +8 | 27 | OK |
| FactsQA | D5 | 24% | 20% | +4 | 23 | Marginal |
| Sequence | D5 | 26% | 20% | +6 | 23 | OK |
| GenTrain | D5 | 21% | 20% | +1 | 12 | Marginal |
| Logic | D5 | 22% | 20% | +2 | 15 | Marginal |
| WordRel | D5 | 23% | 20% | +3 | 33 | Marginal |
| Kinship | D8 | 23% | 20% | +3 | 3 | Just escalated |
| GapDetect | D8 | 24% | 20% | +4 | 18 | Marginal |
| ConfCal | D9 | 0% | 20% | -20 | 19 | **Dead — over-escalated** |
| ReadComp | D9 | 0% | 20% | -20 | 20 | **Dead — over-escalated** |

**PI: 55.8** | 11 at D4+ | 16/20 above random

Controls: 14 active (optionState, submit, decompose, review, evaluate, absorb, retrieve, generate, focus, suppress, boost, dampen, prune, scatter). TextGen loaded from leading_model.pt. Checkpoint: `checkpoints/incremental_v43_ctx_only.pt` (epoch 315).

**Key issues identified (S77):**
1. WM balloons to 25K nodes — corpus replenishment (+40K edges every 15 epochs) overwhelms sleepstate trimming (~8K removed)
2. 14 control tokens is too many — AN can't distinguish effects of boost/dampen/prune/scatter
3. ConfCal D9, ReadComp D9, Fidelity D3 are dead (0% accuracy) — escalated too aggressively
4. Auto-escalation threshold too permissive — domains escalate then can't perform
5. 3 domains/epoch is thin — 20 domains means each trains once per ~7 epochs
6. TextGen generate used but no domain has successfully reached D9 (generate-required level)

**MSI/CLS not current** — last run was S46. Need fresh run after v43 integration.

---

## Priority 1 — Training Pipeline Tightening

Fix the core training loop issues before adding new capabilities.

### Next Steps
- **WM size control — fix corpus replenishment bloat**: Corpus replenish adds ~40K edges every 15 epochs, sleepstate only removes ~8K. Options: (a) disable replenishment entirely, (b) reduce to 50 seqs instead of 200, (c) increase sleepstate aggressiveness (higher pressure, lower targets), (d) replenish less frequently (every 50 epochs). Target: keep WM under 10K nodes during training.
- **Control token pruning**: Cut from 14 to ~7-8 core controls. Remove: `boost`, `dampen`, `prune`, `scatter` (activation manipulation — AN can't distinguish effects), possibly `focus`, `suppress`. Keep: `optionState`, `submit`, `retrieve`, `generate`, `absorb`, `review`, `evaluate`, `decompose`. Fewer controls = faster learning, more signal per control.
- **Auto-escalation fixes**: (a) Require sustained performance — running avg ≥ threshold for 5+ episodes, not just 3. (b) Add de-escalation — if domain drops below random for 10+ episodes at current level, drop back one level. (c) ConfCal/ReadComp/Fidelity need manual de-escalation in checkpoint.
- **De-escalate dead domains**: Reset ConfCal (D9→D1), ReadComp (D9→D1), Fidelity (D3→D1) in next checkpoint rebuild. These over-escalated and can't recover at their current levels.
- **Fresh MSI/CLS run**: Stale since S46. Need updated scores after v43 architecture changes.
- **Review domains per epoch**: Consider increasing from 3 to 4-5 domains/epoch for faster coverage, or implement smarter scheduling (prioritize stuck/new domains).

### Known Gaps
- **Equiv control-looping trap (S50)**: Collapses to review=100% in greedy eval. Enrichment cost fixes training but greedy still traps.
- **Generation gap**: TextGen generates science-heavy fragments regardless of topic. Corpus-limited.
- **AN zero base competency**: 19.7% at empty WM = random (confirmed S46 CLS).
- **Scoring AN catastrophic interference (S76)**: Replay buffer (max 2000 samples) added to mitigate cross-domain scoring weight overwrite. Scoring AN lr lowered to 3e-4.
- **MSI/CLS stale**: Last run S46.

### Validated
- **Scoring AN replay buffer (S76)**: Prevents single-domain distribution shift from erasing other domains' patterns.
- **Context stripping fix (S57)**: TokenMath +25pp, Equiv +18pp.
- **Simplified D1 levels (S77)**: Sequence D1 (single next token), Equiv D1 (identity match), Category D1 (echo-match). Progressive difficulty tiers for learnable gradients.
- **Category taxonomy reinforcement (S77)**: 5x taxonomy + 5x direct category→member pairs in `build_wm_enriched()`. Dashboard toggle.
- **Dashboard WM tab (S77)**: Feed source toggles including taxonomy. WM nodes/edges overlay on epoch time chart.
- **Baseline fingerprint caching (S77)**: ~12% speedup on WM signal computation.
- **Memory D1-D10 levels (S77)**: Full 10 difficulty tiers implemented.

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
- **Novelty head signal redesign**: Predictions still clustered. Needs more training with functional AN at higher difficulties.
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
| WM graph traversal cost (25K+ nodes in training) | High | Band fingerprint caching (12%). Corpus replenishment is primary bloat source. |
| Control token bloat (14 active) | High | Need pruning to ~7-8 core controls |
| Auto-escalation too aggressive | High | ConfCal/ReadComp/Fidelity dead at high levels |
| Sequence index growth (unbounded) | High | Bloom filter compression planned |
| Edge weight saturation (function words) | Medium | IDF partial fix |
| AN base competency (zero at empty WM) | Medium | 19.7% = random |
| Domain dilution (20 domains / 3 per epoch) | Medium | Each domain trains once per ~7 epochs |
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
