"""
WikiComp Question Database — pre-generated cloze questions from corpus text.

Questions are fill-in-the-blank items generated from corpus.json passages.
Each question tracks attempts, correctness, and difficulty tier.
Empirical difficulty adjusts based on actual training performance
(same percentile reranking approach as GenTrainDB).

DB format: {
    "version": 1,
    "questions": [...],
    "stats": {"total_attempts": N, "last_rerank": timestamp}
}
"""

import hashlib
import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "wikicomp_db.json")

CORPUS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                            "data", "text_corpus", "corpus.json")

# Tokens to skip as gap targets
SKIP_TOKENS = {
    ".", ",", "the", "a", "an", "is", "are", "was", "were", "of", "in",
    "to", "and", "for", "on", "with", "that", "this", "it", "as", "by",
    "at", "or", "be", "has", "had", "have", "from", "not", "but", "its",
    "can", "will", "do", "did", "may", "would", "could", "should", "than",
    "been", "being", "which", "their", "there", "they", "he", "she", "we",
    "his", "her", "you", "your", "my", "no", "so", "if", "about", "up",
    "into", "when", "what", "all", "more", "some", "very", "just", "also",
    "then", "who", "how", "each", "other", "these", "such", "only", "over",
    "new", "most", "after", "between", "much", "any", "two", "many",
    "?", "!", ";", ":", "(", ")", "[", "]", "-", "--", "''", '""',
}

MIN_TOKEN_LEN = 3

# Thresholds
RETIRE_ATTEMPTS = 20
RETIRE_MASTERED = 1.00      # Only retire at 100% success
RETIRE_BROKEN = 0.00        # Only retire at 0% success
RERANK_INTERVAL = 50
RERANK_MIN_ATTEMPTS = 10
NUM_TIERS = 10              # 10pp bands: 90%+=T1 ... 1-9%=T10


def _make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:12]
    return f"wc_{h}"


def _is_good_gap_token(token: str) -> bool:
    if token.lower() in SKIP_TOKENS:
        return False
    if len(token) < MIN_TOKEN_LEN:
        return False
    if token.isdigit():
        return True
    if not any(c.isalpha() for c in token):
        return False
    return True


def estimate_structural_difficulty(context_len: int, n_distractors: int) -> int:
    """Estimate initial difficulty from question structure.

    Longer context + fewer distractors = easier.
    """
    # Context length score: longer = easier
    if context_len >= 25:
        ctx_score = 1
    elif context_len >= 18:
        ctx_score = 2
    elif context_len >= 12:
        ctx_score = 3
    elif context_len >= 8:
        ctx_score = 4
    else:
        ctx_score = 5

    # Distractor score
    dist_score = min(n_distractors, 5)

    # Combine — weight context more heavily
    raw = (ctx_score * 2 + dist_score) / 3.0
    return max(1, min(5, round(raw)))


def generate_questions_from_corpus(corpus_sequences: list[list[str]],
                                   max_questions: int = 5000,
                                   wm_vocab: set | None = None) -> list[dict]:
    """Generate cloze questions at varying context lengths and distractor counts.

    Produces a diverse spread of difficulties by varying:
    - Context window size (8, 12, 15, 18, 25, full)
    - Number of distractors (1, 2, 3, 4)
    """
    now = int(time.time())
    questions = []
    seen_ids = set()

    # Build a global distractor pool from corpus
    all_tokens = set()
    for seq in corpus_sequences:
        for t in seq:
            if _is_good_gap_token(t):
                all_tokens.add(t)
    distractor_pool = list(all_tokens)

    # Context length configs — each produces different structural difficulty
    ctx_configs = [
        (25, 1),   # long context, 2 options — easiest
        (25, 2),   # long context, 3 options
        (18, 1),   # medium context, 2 options
        (18, 3),   # medium context, 4 options
        (12, 2),   # short context, 3 options
        (12, 4),   # short context, 5 options
        (8, 3),    # very short, 4 options — hardest
        (8, 4),    # very short, 5 options
    ]

    questions_per_config = max_questions // len(ctx_configs)

    for target_len, n_dist in ctx_configs:
        generated = 0
        attempts = 0
        max_attempts = questions_per_config * 10

        while generated < questions_per_config and attempts < max_attempts:
            attempts += 1
            seq = random.choice(corpus_sequences)
            if len(seq) < max(8, target_len // 2):
                continue

            # Find gap candidates
            candidates = []
            for i in range(2, len(seq) - 2):
                if _is_good_gap_token(seq[i]):
                    # If WM vocab provided, prefer tokens in WM
                    if wm_vocab is None or seq[i] in wm_vocab:
                        candidates.append(i)

            if not candidates:
                continue

            gap_idx = random.choice(candidates)
            correct = seq[gap_idx]

            # Extract context window
            half = target_len // 2
            start = max(0, gap_idx - half)
            end = min(len(seq), start + target_len)
            start = max(0, end - target_len)

            window = list(seq[start:end])
            new_gap = gap_idx - start
            if new_gap < 0 or new_gap >= len(window):
                continue

            # Build context with gap
            context = list(window)
            context[new_gap] = "?"

            # Build distractors — tokens NOT sharing sequences with correct
            distractors = []
            pool = list(distractor_pool)
            random.shuffle(pool)
            for d in pool:
                if d != correct and d not in distractors:
                    distractors.append(d)
                if len(distractors) >= n_dist:
                    break

            if len(distractors) < n_dist:
                continue

            # Build question
            q_id = _make_id(" ".join(context) + "|" + correct)
            if q_id in seen_ids:
                continue
            seen_ids.add(q_id)

            diff = estimate_structural_difficulty(len(context), n_dist)

            questions.append({
                "id": q_id,
                "context_tokens": context,
                "correct": correct,
                "distractors": distractors,
                "n_options": 1 + n_dist,
                "context_len": len(context),
                "difficulty_tier": diff,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "created_at": now,
                "retired": False,
                "retire_reason": None,
            })
            generated += 1

    random.shuffle(questions)
    return questions[:max_questions]


class WikiCompDB:
    """Persistent question database for WikiComp."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.stats = {"total_attempts": 0, "last_rerank": 0}
        self._loaded = False

    def load(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path) as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("version") == 1:
                    self.questions = data.get("questions", [])
                    self.stats = data.get("stats", self.stats)
            except (json.JSONDecodeError, IOError):
                pass
        self._loaded = True

    def save(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 1,
            "questions": self.questions,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def active_questions(self) -> list[dict]:
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = 1) -> dict | None:
        """Sample a question with sliding-scale difficulty.

        Sliding scale: each round picks a sub-difficulty from 1..difficulty.
        That sub-difficulty sets a minimum success rate threshold:
          min_rate = max(1%, 100% - sub_diff * 8%)
        Questions with success rate >= min_rate (or untested) are eligible.
        No difficulty cap — higher levels simply widen the pool to harder questions.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: pick an untested question to ensure new questions get ranked
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # Sliding scale difficulty
        sub_diff = random.randint(1, max(1, difficulty))
        min_rate = max(0.01, 1.0 - sub_diff * 0.08)
        rate_pool = []
        for q in pool:
            attempts = q.get("attempts", 0)
            if attempts < RERANK_MIN_ATTEMPTS:
                rate_pool.append(q)
            else:
                rate = q.get("correct_count", 0) / attempts
                if rate >= min_rate:
                    rate_pool.append(q)
        if rate_pool:
            pool = rate_pool

        # Freshness weighting
        weights = []
        for q in pool:
            attempts = q.get("attempts", 0)
            w = 1.0 / (1.0 + attempts ** 0.5)
            weights.append(w)

        total = sum(weights)
        if total == 0:
            return random.choice(pool)

        r = random.random() * total
        cumulative = 0
        for q, w in zip(pool, weights):
            cumulative += w
            if cumulative >= r:
                return q
        return pool[-1]

    @staticmethod
    def _rate_to_tier(rate: float) -> int:
        if rate >= 0.90: return 1
        if rate >= 0.80: return 2
        if rate >= 0.70: return 3
        if rate >= 0.60: return 4
        if rate >= 0.50: return 5
        if rate >= 0.40: return 6
        if rate >= 0.30: return 7
        if rate >= 0.20: return 8
        if rate >= 0.10: return 9
        return 10

    def record_attempt(self, question_id: str, correct: bool):
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct_count"] = q.get("correct_count", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1

                # Update tier on every attempt
                if q["attempts"] > 0:
                    rate = q["correct_count"] / q["attempts"]
                    q["difficulty_tier"] = self._rate_to_tier(rate)

                # Periodic bulk rerank (handles retirement)
                total = self.stats.get("total_attempts", 0)
                if total > 0 and total % RERANK_INTERVAL == 0:
                    self.rerank_questions()
                break

    def rerank_questions(self):
        """Re-rank by fixed success rate bands.

        Tier assignment by success rate:
          Tier 1: 90-100%    Tier 6: 40-49%
          Tier 2: 80-89%     Tier 7: 30-39%
          Tier 3: 70-79%     Tier 8: 20-29%
          Tier 4: 60-69%     Tier 9: 10-19%
          Tier 5: 50-59%     Tier 10: 1-9%

        Retirement: 0% (broken) and 100% (mastered) — only if 1000+ active.
        """
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        can_retire = len(active) >= 1000

        for q in rankable:
            rate = q["correct_count"] / q["attempts"]

            if can_retire and rate == 0.0:
                q["retired"] = True
                q["retire_reason"] = "broken"
                continue

            if can_retire and rate == 1.0:
                q["retired"] = True
                q["retire_reason"] = "mastered"
                continue

            if rate >= 0.90:
                tier = 1
            elif rate >= 0.80:
                tier = 2
            elif rate >= 0.70:
                tier = 3
            elif rate >= 0.60:
                tier = 4
            elif rate >= 0.50:
                tier = 5
            elif rate >= 0.40:
                tier = 6
            elif rate >= 0.30:
                tier = 7
            elif rate >= 0.20:
                tier = 8
            elif rate >= 0.10:
                tier = 9
            else:
                tier = 10

            q["difficulty_tier"] = tier

        self.stats["last_rerank"] = int(time.time())

    def summary(self) -> dict:
        active = self.active_questions()
        retired = [q for q in self.questions if q.get("retired", False)]
        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            tiers[t] = tiers.get(t, 0) + 1
        return {
            "total_questions": len(self.questions),
            "active": len(active),
            "retired": len(retired),
            "tiers": tiers,
            "total_attempts": self.stats.get("total_attempts", 0),
        }
