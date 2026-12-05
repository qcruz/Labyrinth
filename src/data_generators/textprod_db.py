"""
TextProd Question Database — unified next-token prediction format.

All questions stored as: context_tokens (prefix), answer (next token),
distractors (4 wrong options). Sources:
  - MathDB: arithmetic, algebra, physics, logic → converted to next-token
  - GenTrain: cloze passages → answer is the masked token(s)
  - Fact completions: "France capital" → "Paris"

Same tier system: 10 tiers, percentile-ranked, freshness-weighted sampling.
"""

import hashlib
import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "textprod_db.json")

MATH_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                             "data", "math_db.json")

GENTRAIN_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 "data", "gentrain_db.json")

RERANK_MIN_ATTEMPTS = 1
NUM_TIERS = 10
MAX_PER_ANSWER = 5


def _make_id(content: str) -> str:
    h = hashlib.md5(content.encode()).hexdigest()[:12]
    return f"tp_{h}"


class TextProdDB:
    """Persistent question database for TextProd — unified next-token format."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.stats = {"total_attempts": 0, "last_refresh": 0}
        self._loaded = False

    def load(self):
        """Load DB from disk. Import from sources if empty."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path) as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.questions = data.get("questions", [])
                    self.stats = data.get("stats", self.stats)
            except (json.JSONDecodeError, IOError):
                pass
        self._loaded = True

        if not self.questions:
            self._import_all_sources()

    def save(self):
        """Save DB to disk (reranks tiers before saving)."""
        self.rerank_questions()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 2,
            "questions": self.questions,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def _import_all_sources(self):
        """Import from all sources: MathDB + GenTrain."""
        self._import_from_math_db()
        self._import_from_gentrain()
        if self.questions:
            self.save()

    def _import_from_math_db(self):
        """Import MathDB questions as next-token prediction.

        Math question: context_tokens=["3", "+", "7", "=", "?"]
        → TextProd: context_tokens=["3", "+", "7", "="], answer="10"
        """
        if not os.path.exists(MATH_DB_PATH):
            # Try generating fresh
            try:
                from .math_db import MathDB
                mdb = MathDB()
                mdb.load()
            except Exception:
                return
            math_questions = mdb.questions
        else:
            try:
                with open(MATH_DB_PATH) as f:
                    mdata = json.load(f)
                math_questions = mdata.get("questions", [])
            except (json.JSONDecodeError, IOError):
                return

        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        imported = 0

        for mq in math_questions:
            if mq.get("retired", False):
                continue

            correct = mq.get("correct", "")
            if not correct:
                continue

            # Truncate at first "?" to make it a pure prefix (last-token format)
            full_ctx = list(mq.get("context_tokens", []))
            ctx = []
            for t in full_ctx:
                if t == "?":
                    break
                ctx.append(t)

            if not ctx:
                continue

            # Cap duplicate answers
            if answer_counts.get(correct, 0) >= MAX_PER_ANSWER:
                continue

            # Build distractors
            distractors = list(mq.get("distractors", []))[:4]
            # Pad if needed
            while len(distractors) < 4:
                try:
                    val = int(correct)
                    d = str(val + random.choice([-7, -5, -3, 3, 5, 7]))
                    if d != correct and d not in distractors:
                        distractors.append(d)
                    else:
                        distractors.append(f"x{len(distractors)}")
                except ValueError:
                    distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("math_" + " ".join(ctx) + "|" + correct)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": correct,
                "distractors": distractors[:4],
                "q_type": mq.get("q_type", "math"),
                "source": "math",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[correct] = answer_counts.get(correct, 0) + 1
            imported += 1

        return imported

    def _import_from_gentrain(self):
        """Import GenTrain cloze questions as last-token prediction.

        GenTrain format: context with ? at mask position, masked_tokens = answer.
        Conversion: context = everything before the ?, answer = first masked token.
        This makes it true last-token prediction (predict what comes next).
        """
        if not os.path.exists(GENTRAIN_DB_PATH):
            return 0

        try:
            with open(GENTRAIN_DB_PATH) as f:
                gt_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return 0

        gt_questions = gt_data.get("questions", [])
        existing_ids = {q.get("id") for q in self.questions}
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            answer_counts[q["answer"]] = answer_counts.get(q["answer"], 0) + 1

        imported = 0
        for gq in gt_questions:
            if gq.get("retired", False):
                continue

            masked = gq.get("masked_tokens", [])
            if not masked:
                continue

            # Answer is the first masked token
            answer = masked[0]
            if not answer or len(answer) < 2:
                continue

            if answer_counts.get(answer, 0) >= MAX_PER_ANSWER:
                continue

            # Context = everything before the first ? (true last-token format)
            full_ctx = list(gq.get("context_tokens", []))
            ctx = []
            for t in full_ctx:
                if t in ("?", "[BLANK]", "_"):
                    break
                ctx.append(t)

            if len(ctx) < 3:
                continue

            # Build distractors from other masked tokens in the DB
            distractors = []
            for other in random.sample(gt_questions, min(50, len(gt_questions))):
                if other is gq:
                    continue
                other_masked = other.get("masked_tokens", [])
                if other_masked and other_masked[0] != answer:
                    d = other_masked[0]
                    if d not in distractors and len(d) >= 2:
                        distractors.append(d)
                if len(distractors) >= 4:
                    break

            while len(distractors) < 4:
                distractors.append(f"wrong_{len(distractors)}")

            q_id = _make_id("gt_" + " ".join(ctx[-5:]) + "|" + answer)
            if q_id in existing_ids:
                continue

            self.questions.append({
                "id": q_id,
                "context_tokens": ctx,
                "answer": answer,
                "distractors": distractors[:4],
                "q_type": "cloze",
                "source": "gentrain",
                "difficulty_tier": 1,
                "attempts": 0,
                "correct_count": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(q_id)
            answer_counts[answer] = answer_counts.get(answer, 0) + 1
            imported += 1

        return imported

    def refresh(self):
        """Re-import any new questions from all sources."""
        added = 0
        added += self._import_from_math_db() or 0
        added += self._import_from_gentrain() or 0
        if added:
            self.save()
        return added

    def active_questions(self) -> list[dict]:
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = 1) -> dict | None:
        """Sample a question using tier-weighted difficulty.

        D1-D10: primarily from tiers 1..D, with 15% random from full pool.
        D11+: weighted toward harder tiers.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: untested question
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # 15% chance: random from full pool (prevents tier lock-in)
        if random.random() < 0.15:
            target_tier = random.randint(1, NUM_TIERS)
        # Pick target tier
        elif difficulty <= NUM_TIERS:
            target_tier = random.randint(1, difficulty)
        else:
            excess = difficulty - NUM_TIERS
            weights = [1.0 + excess * (t - 1) / (NUM_TIERS - 1)
                       for t in range(1, NUM_TIERS + 1)]
            total_w = sum(weights)
            r = random.random() * total_w
            cumul = 0.0
            target_tier = NUM_TIERS
            for t, w in enumerate(weights, 1):
                cumul += w
                if cumul >= r:
                    target_tier = t
                    break

        tier_pool = [q for q in pool if q.get("difficulty_tier", 1) == target_tier]
        if tier_pool:
            pool = tier_pool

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

    def record_attempt(self, question_id: str, correct: bool):
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct_count"] = q.get("correct_count", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1
                break

    def rerank_questions(self):
        """Re-rank by percentile into 10 tiers."""
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        to_rank = [(q["correct_count"] / q["attempts"], q) for q in rankable]
        to_rank.sort(key=lambda x: x[0], reverse=True)
        n = len(to_rank)
        for i, (rate, q) in enumerate(to_rank):
            tier = min(NUM_TIERS, int(i / n * NUM_TIERS) + 1) if n > 0 else 1
            q["difficulty_tier"] = tier

        self.stats["last_rerank"] = int(time.time())

    def summary(self) -> dict:
        active = self.active_questions()
        retired = [q for q in self.questions if q.get("retired", False)]
        tiers = {}
        sources = {}
        types = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            tiers[t] = tiers.get(t, 0) + 1
            s = q.get("source", "unknown")
            sources[s] = sources.get(s, 0) + 1
            qt = q.get("q_type", "unknown")
            types[qt] = types.get(qt, 0) + 1
        return {
            "total_questions": len(self.questions),
            "active": len(active),
            "retired": len(retired),
            "tiers": tiers,
            "sources": sources,
            "types": types,
            "total_attempts": self.stats.get("total_attempts", 0),
        }
