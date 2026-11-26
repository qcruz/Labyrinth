"""
TextProd Question Database — independent tracking for TextGen-based answer generation.

Sources questions from GenTrain passages but tracks its own attempt stats,
difficulty tiers, and retirement independently. This prevents TextGen pass/fail
from polluting GenTrain's MC-based difficulty rankings.

Same system: fixed 10pp rate bands, 0% retirement, 10% untested slot.
"""

import json
import os
import random
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "data", "textprod_db.json")

GENTRAIN_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 "data", "gentrain_db.json")

RERANK_MIN_ATTEMPTS = 1
NUM_TIERS = 10
MAX_PER_ANSWER = 3  # Cap duplicate answers to prevent stopword flooding


class TextProdDB:
    """Persistent question database for TextProd D6+ (TextGen generation)."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.questions: list[dict] = []
        self.stats = {"total_attempts": 0, "last_refresh": 0}
        self._loaded = False

    def load(self):
        """Load DB from disk, importing from GenTrain if empty."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path) as f:
                    data = json.load(f)
                self.questions = data.get("questions", [])
                self.stats = data.get("stats", self.stats)
            except (json.JSONDecodeError, IOError):
                pass
        self._loaded = True

        # Migrate [BLANK] → ? in existing questions
        self.migrate_blank_placeholder()

        # If empty, import questions from GenTrain DB
        if not self.questions:
            self._import_from_gentrain()

    def save(self):
        """Save DB to disk (reranks tiers before saving)."""
        self.rerank_questions()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 1,
            "questions": self.questions,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def _import_from_gentrain(self):
        """Import questions from GenTrain DB with fresh attempt tracking.

        Caps duplicate answers at MAX_PER_ANSWER to prevent stopword flooding.
        """
        if not os.path.exists(GENTRAIN_DB_PATH):
            return

        try:
            with open(GENTRAIN_DB_PATH) as f:
                gt_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return

        gt_questions = gt_data.get("questions", [])
        existing_ids = set(q.get("id") for q in self.questions)

        # Count existing answers for dedup cap
        answer_counts: dict[str, int] = {}
        for q in self.questions:
            ans = " ".join(q.get("masked_tokens", []))
            answer_counts[ans] = answer_counts.get(ans, 0) + 1

        imported = 0
        for gq in gt_questions:
            qid = gq.get("id", "")
            if qid in existing_ids or gq.get("retired", False):
                continue

            ans = " ".join(gq.get("masked_tokens", []))
            if answer_counts.get(ans, 0) >= MAX_PER_ANSWER:
                continue

            self.questions.append({
                "id": qid,
                "context_tokens": gq.get("context_tokens", []),
                "masked_tokens": gq.get("masked_tokens", []),
                "mask_len": gq.get("mask_len", 1),
                "domain_tags": gq.get("domain_tags", []),
                "difficulty_tier": 1,
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(qid)
            answer_counts[ans] = answer_counts.get(ans, 0) + 1
            imported += 1

        if imported:
            self.save()

    def refresh_from_gentrain(self):
        """Import any new GenTrain questions not yet in TextProd DB."""
        self._import_from_gentrain()

    def migrate_blank_placeholder(self):
        """Replace [BLANK] with ? in all question context tokens."""
        changed = 0
        for q in self.questions:
            ctx = q.get("context_tokens", [])
            if "[BLANK]" in ctx:
                q["context_tokens"] = ["?" if t == "[BLANK]" else t for t in ctx]
                changed += 1
        if changed:
            self.save()
        return changed

    def active_questions(self) -> list[dict]:
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = None) -> dict | None:
        """Sample a question using tier-based difficulty.

        Picks sub_diff from floor..ceiling based on difficulty level.
        D1-D10 widens the tier range, D11+ raises the floor.
        """
        pool = self.active_questions()
        if not pool:
            return None

        # 10% chance: pick an untested question to ensure new questions get ranked
        untested = [q for q in pool if q.get("attempts", 0) == 0]
        if untested and random.random() < 0.10:
            return random.choice(untested)

        # Tier-based filtering — floor rises past D10
        if difficulty is not None:
            floor = max(1, difficulty - (NUM_TIERS - 1))
            ceiling = min(NUM_TIERS, difficulty)
            sub_diff = random.randint(floor, max(floor, ceiling))
            tier_pool = [q for q in pool if floor <= q.get("difficulty_tier", 1) <= sub_diff]
            if tier_pool:
                pool = tier_pool

        # Weight by freshness: fewer attempts → higher weight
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
        """Record a training attempt on a question."""
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct"] = q.get("correct", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1
                break

    def rerank_questions(self):
        """Re-rank by percentile — sort by success rate, distribute into 10 tiers.

        Top 10% → Tier 1 (easiest), bottom 10% → Tier 10 (hardest).
        Retirement: 0% (broken) and 100% (mastered) — only if 1000+ active.
        Always retires 0% questions with >10 attempts regardless of pool size.
        """
        active = self.active_questions()
        rankable = [q for q in active
                    if q.get("attempts", 0) >= RERANK_MIN_ATTEMPTS]

        if not rankable:
            return

        can_retire = len(active) >= 1000

        to_rank = []
        for q in rankable:
            rate = q["correct"] / q["attempts"]
            # Always retire 0% questions with >10 attempts (truly broken)
            if rate == 0.0 and q["attempts"] > 10:
                q["retired"] = True
                q["retire_reason"] = "broken"
            elif can_retire and rate == 0.0:
                q["retired"] = True
                q["retire_reason"] = "broken"
            elif can_retire and rate == 1.0:
                q["retired"] = True
                q["retire_reason"] = "mastered"
            else:
                to_rank.append((rate, q))

        to_rank.sort(key=lambda x: x[0], reverse=True)
        n = len(to_rank)
        for i, (rate, q) in enumerate(to_rank):
            tier = min(NUM_TIERS, int(i / n * NUM_TIERS) + 1) if n > 0 else 1
            q["difficulty_tier"] = tier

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
