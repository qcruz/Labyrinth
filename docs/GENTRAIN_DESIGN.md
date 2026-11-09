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

### Empirical Difficulty Adjustment (Percentile Re-ranking)
Every 50 global attempts, `rerank_questions()` runs:
1. Collect all active questions with >= 3 attempts
2. Sort by success rate (highest = easiest)
3. Distribute into tiers 1-5 by percentile (top 20% accuracy = tier 1, etc.)

This is **relative ranking** — even if global accuracy is 20%, the best-performing questions still land in tier 1. Prevents the death spiral where absolute thresholds push all questions to harder tiers.

Questions with < 3 attempts keep their structural estimate from `estimate_difficulty()`.

### Question Retirement
After 20+ attempts:
- Success rate >= 80% --> retired as "mastered"
- Success rate <= 10% --> retired as "broken"

### Sampling (`sample_question`) — Cumulative Difficulty Mix
Follows the project's cumulative difficulty convention:
- **D1**: 100% tier-1 questions
- **D2**: 50% tier-1 + 50% tier-2 (random tier chosen, then sample from that tier)
- **D3**: 33% each tier 1/2/3
- **D4**: 25% each tier 1-4
- **D5**: 20% each tier 1-5

Implementation: `random.randint(1, difficulty)` picks the tier, then questions from that exact tier are sampled with freshness weighting. Falls back to ±1 range if the exact tier is empty.

Freshness-weighted: `weight = 1 / (1 + sqrt(attempts))` — fresh questions get more exposure. Optional domain filtering.

### Distractors (`get_distractors`) — Difficulty Gradient
Distractor source varies by difficulty level:
- **D1**: 100% global/random distractors (very different from answer — easy to distinguish)
- **D2**: 75% global, 25% passage-local
- **D3**: 50% global, 50% passage-local
- **D4**: 25% global, 75% passage-local
- **D5+**: 100% passage-local (share WM signal characteristics — hardest)

Formula: `local_fraction = (difficulty - 1) / 4.0`, clamped to [0, 1].

Global distractors come from the full token pool across all passages — **no stop word filtering**. Every token is a valid distractor.

## Training Environment (`src/environments/general_train.py`)

### Difficulty Levels (as used in training)
- **D1-D5**: Multiple choice (5 options via scoring MLP)
- **D6-D8**: Generate mode (AN uses TextGen to produce masked word(s))

The environment passes its difficulty level to both `sample_question()` (for cumulative tier mix) and `get_distractors()` (for distractor gradient).

### Episode Flow
1. Reset: load DB singleton, draw first question
2. Each round: present question as context + options (MC) or context only (generate)
3. AN selects via optionState->submit (MC) or retrieve->generate->submit (gen)
4. Record attempt in DB (updates stats, may trigger re-ranking/retirement)
5. Draw next question, repeat for max_rounds (20)
6. Save DB stats periodically (every 10 min)

### WM Fallback
If DB is empty, generates passages from WM neighbor graph — seeds a token, collects neighbors, builds pseudo-passages.

## Resolved Issues

### GenTrain stuck at ~20% (D2, 159 episodes) — Fixed S62
Root causes identified and fixed:
1. **Passage-local distractors too hard at low difficulty** → Fixed with distractor gradient (D1=100% global, graduating to D5=100% passage-local)
2. **No cumulative difficulty mix** → Fixed with cumulative sampling (D2 = 50% tier-1 + 50% tier-2)
3. **Absolute threshold difficulty adjustment** → Replaced with percentile-based re-ranking every 50 attempts
4. **Stop word filter in distractor pool** → Removed, all tokens are valid distractors

### Remaining Improvements
1. **Source expansion**: Add news feeds (RSS), scientific abstracts (arXiv), song lyrics (public domain), code documentation. Must be copyright-free or permissively licensed.

## Future Vision
GenTrain becomes the only training environment needed:
- Takes in new text from diverse sources automatically
- Generates questions fitted to difficulty tier formatting
- Deletes old data and rotates in new
- Saves challenging-but-solvable training data
- Auto-sorts into difficulty levels based on success rates
- Organizes into domains by keyword/WM neighborhood
- Runs continuously and autonomously
