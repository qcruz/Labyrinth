# Training Roadmap — Difficulty Progression

## LlamaConversation

| Level | Exchanges | Absorb | Seed | Reward Signal | Goal |
|-------|-----------|--------|------|---------------|------|
| D1 | 3 | auto | hello | content submitted + length bonus + different-content bonus | Learn generate → select → submit mechanics |
| D2 | 5 | AN-controlled | hello | WM growth (0.1/node + 0.01/edge) + base 0.3 | Learn to absorb useful info from Llama |
| D3 | 7 | AN-controlled | hello | WM growth + mini-benchmark delta after convo | Learn to absorb info that improves OTHER domains |
| D4 | 10 | AN-controlled | empty | All D3 + model must initiate topic from nothing | Full autonomous conversation |
| D5 | unlimited | AN-controlled | empty | Sustained WM growth rate over time | Long-form knowledge acquisition |

### Status
- **D1**: Implemented and training. Model generates full responses via TextGen, selects from multiple options, submits to Llama. 3 exchanges per episode.
- **D2**: Implemented. AN must decide when to absorb. Reward tracks WM node/edge growth per exchange.
- **D3-D5**: Designed, not yet implemented.

### Key Mechanics
- `generate` calls TextGen with full context, produces complete response string
- Multiple `generate` calls accumulate response options
- `optionState` selects one full response from available options
- `submit` sends selected response to Llama, Llama replies naturally
- `absorb` (D2+) AN-controlled, writes Llama content to WM weighted by confidence
- `retrieve` pulls less-common WM nodes into context (random sample, outlier selection)

## Standard Domains

### Current (all at D1)
- FactsQA, Category, Sequence, TokenMath, Equiv, Kinship, GapDetect, Memory, SelfNoise

### Difficulty Escalation Plan
| Domain | D1 | D2 | D3 |
|--------|-----|-----|-----|
| FactsQA | Simple facts | Multi-hop facts | Inference from partial info |
| Category | Single membership | Multi-category | Hierarchical reasoning |
| Sequence | Simple patterns | Longer sequences | Pattern composition |
| TokenMath | Basic ops | Multi-step | Word problems |
| Equiv | Direct equivalence | Transitive chains | Cross-domain equivalence |
| Kinship | Direct relations | Multi-hop | Inverse + compositional |
| GapDetect | Single gap | Multiple gaps | Contextual gaps |
| Memory | Short recall | Longer sequences | Interference resistance |
| SelfNoise | Free exploration | Directed exploration | Goal-oriented exploration |

### Escalation Rules
- New domains always start at D1
- Escalate to D2 only after reviewing D1 results and user confirmation
- D2 = 50% D1 + 50% D2 questions (cumulative mix)
- D3 = 33% each level

## Training Configuration
- **Interleaved rotation**: 3 random domains per epoch from full pool
- **All controls active**: optionState, submit, decompose, review, evaluate, absorb, retrieve, generate
- **TextGen**: Loaded from leading_model.pt, available to all domains (only conversation envs use it meaningfully)
- **Checkpoint**: Saved every 10 epochs, resumable
