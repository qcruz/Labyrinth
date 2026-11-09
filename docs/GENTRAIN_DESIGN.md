# GenTrain Design Document

Universal cloze-style training environment. Goal: eventually replace all domain-specific training environments by generating questions from diverse real-world text, automatically adjusting difficulty, and rotating content.

## Architecture Overview

```
fetch_general_train.py          src/data_generators/gentrain_db.py       src/environments/general_train.py
   (data pipeline)                  (question database)                      (training env)
        |                                  |                                       |
   Fetch passages        -->    Generate questions from passages    <--    Sample questions by difficulty
   from web sources              Store per-question stats                  Present as MC or TextGen
   Rotate stale data             Adjust difficulty empirically             Record attempt results
   Balance sources               Retire mastered/broken Qs                 Save stats periodically
```

## Data Pipeline (`scripts/fetch_general_train.py`)

### Sources (weighted allocation)
- **Wikipedia random** (30%) — diverse topics, reliable
- **Wikipedia topic** (25%) — targeted from 40+ seed topics (math, physics, history, etc.)
- **Simple Wikipedia** (15%) — simpler language for easier questions
- **Wikiquote** (10%) — diverse perspectives, quotation style
- **Wiktionary** (10%) — definitions, vocabulary patterns
- **Corpus** (5%) — fallback, existing text corpus
- **Books** (5%) — fallback, Project Gutenberg library

### Tokenizer
`tokenize_simple()` — whitespace split, lowercase only. **No punctuation removal, no stop word filtering.** The model must learn every token including punctuation and common words.

### CLI
```bash
python3 scripts/fetch_general_train.py              # Fetch 50 passages
python3 scripts/fetch_general_train.py --count 200  # Fetch 200
python3 scripts/fetch_general_train.py --status     # Show DB stats
python3 scripts/fetch_general_train.py --rotate     # Retire stale, fetch replacements
```

### Rotation
- `--rotate` retires questions from passages older than 30 days (configurable)
- If active questions drop below 1000, auto-fetches replacements
- Called periodically by `auto_train.py` (every 5 cycles)

## Question Database (`src/data_generators/gentrain_db.py`)

### Storage
`data/gentrain_db.json` — persistent JSON with version tracking.

### Question Generation (`generate_questions_from_passage`)
From each passage, generates cloze questions at mask lengths 1, 2, and 3:
1. Pick a random position in the passage
2. Mask 1-3 consecutive tokens at that position
3. Build context window (12 tokens radius around mask, with `[BLANK]` placeholder)
4. Collect passage-local distractors (same-length spans from same passage)
5. Estimate initial difficulty tier from context length + mask length
6. Tag domains via keyword matching (science, geography, history, etc.)

### Per-Question Schema
```json
{
    "id": "q_abc123",
    "passage_id": "p_xyz789",
    "context_tokens": ["the", "cat", "sat", "[BLANK]", "the", "mat"],
    "masked_tokens": ["on"],
    "distractors": ["in", "by", "at", "to"],
    "mask_len": 1,
    "domain_tags": ["general"],
    "difficulty_tier": 1,
    "attempts": 0,
    "correct": 0,
    "last_used": null,
    "created_at": 1731000000,
    "retired": false
}
```

### Difficulty Estimation (initial, structural)
Based on context length and mask length at question creation:
- **Tier 1**: mask_len=1, context >= 20 tokens
- **Tier 2**: mask_len=1, context >= 15 tokens
- **Tier 3**: mask_len<=2, context >= 12 tokens
- **Tier 4**: mask_len<=2, context >= 8 tokens
- **Tier 5**: mask_len<=3, any context

### Empirical Difficulty Adjustment
Every 10 attempts on a question:
- Success rate > 80% and tier > 1 --> decrease tier by 1 (question is easier than estimated)
- Success rate < 30% and tier < 10 --> increase tier by 1 (question is harder than estimated)

### Question Retirement
After 20+ attempts:
- Success rate >= 80% --> retired as "mastered"
- Success rate <= 10% --> retired as "broken"

### Sampling (`sample_question`)
- Filters by difficulty tier (allows +/-1 range from requested tier)
- Freshness-weighted: `weight = 1 / (1 + sqrt(attempts))` — fresh questions get more exposure
- Optional domain filtering

### Distractors (`get_distractors`)
Currently: all passage-local (from same passage as answer). Falls back to global pool if passage doesn't have enough.

## Training Environment (`src/environments/general_train.py`)

### Difficulty Levels (as used in training)
- **D1-D5**: Multiple choice (5 options via scoring MLP)
- **D6-D8**: Generate mode (AN uses TextGen to produce masked word(s))

The environment maps its difficulty level to a DB tier for question sampling. Currently samples with +/-1 range.

### Episode Flow
1. Reset: load DB singleton, draw first question
2. Each round: present question as context + options (MC) or context only (generate)
3. AN selects via optionState->submit (MC) or retrieve->generate->submit (gen)
4. Record attempt in DB (updates stats, may trigger difficulty adjustment/retirement)
5. Draw next question, repeat for max_rounds (20)
6. Save DB stats periodically (every 10 min)

### WM Fallback
If DB is empty, generates passages from WM neighbor graph — seeds a token, collects neighbors, builds pseudo-passages.

## Current Issues (as of S62, ep 1012)

### GenTrain stuck at ~20% (D2, 159 episodes)
Possible causes:
1. **Passage-local distractors too hard at low difficulty** — at D1-D2, all distractors come from the same passage, so they share similar WM signal characteristics. The AN can't distinguish answer from distractors because the WM channels look nearly identical for all options. Lower difficulties should use more random/global distractors to give the AN an easier starting point.
2. **No cumulative difficulty mix** — D2 should present 50% D1 questions + 50% D2 questions (matching the project's difficulty level design). Currently uses +/-1 tier range which doesn't enforce this ratio.
3. **Stop word filter in distractor pool** — `_build_distractor_pool()` still filters STOP_WORDS from the global fallback pool, contradicting the "no artificial filter" policy.

### Planned Improvements
1. **Distractor gradient by difficulty**: D1-D2 use mostly random/global distractors (easy to distinguish), D3-D4 mix random and passage-local, D5+ use fully passage-local (hardest). Gradual shift across levels.
2. **Cumulative difficulty mix**: D2 = 50% tier-1 + 50% tier-2 questions. D3 = 33% each tier 1/2/3. Matching project convention.
3. **Remove STOP_WORDS from distractor pool builder** — no artificial filtering anywhere.
4. **Source expansion**: Add news feeds (RSS), scientific abstracts (arXiv), song lyrics (public domain), code documentation. Must be copyright-free or permissively licensed.

## Future Vision
GenTrain becomes the only training environment needed:
- Takes in new text from diverse sources automatically
- Generates questions fitted to difficulty tier formatting
- Deletes old data and rotates in new
- Saves challenging-but-solvable training data
- Auto-sorts into difficulty levels based on success rates
- Organizes into domains by keyword/WM neighborhood
- Runs continuously and autonomously
