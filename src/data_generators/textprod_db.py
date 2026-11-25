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

RERANK_INTERVAL = 50
RERANK_MIN_ATTEMPTS = 10
NUM_TIERS = 10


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

        # If empty, import questions from GenTrain DB
        if not self.questions:
            self._import_from_gentrain()

    def save(self):
        """Save DB to disk."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        data = {
            "version": 1,
            "questions": self.questions,
            "stats": self.stats,
        }
        with open(self.db_path, "w") as f:
            json.dump(data, f)

    def _import_from_gentrain(self):
        """Import questions from GenTrain DB with fresh attempt tracking."""
        if not os.path.exists(GENTRAIN_DB_PATH):
            return

        try:
            with open(GENTRAIN_DB_PATH) as f:
                gt_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            return

        gt_questions = gt_data.get("questions", [])
        existing_ids = set(q.get("id") for q in self.questions)

        imported = 0
        for gq in gt_questions:
            qid = gq.get("id", "")
            if qid in existing_ids or gq.get("retired", False):
                continue

            self.questions.append({
                "id": qid,
                "context_tokens": gq.get("context_tokens", []),
                "masked_tokens": gq.get("masked_tokens", []),
                "mask_len": gq.get("mask_len", 1),
                "domain_tags": gq.get("domain_tags", []),
                "difficulty_tier": gq.get("difficulty_tier", 5),
                "attempts": 0,
                "correct": 0,
                "last_used": None,
                "retired": False,
            })
            existing_ids.add(qid)
            imported += 1

        if imported:
            self.save()

    def refresh_from_gentrain(self):
        """Import any new GenTrain questions not yet in TextProd DB."""
        self._import_from_gentrain()

    def active_questions(self) -> list[dict]:
        return [q for q in self.questions if not q.get("retired", False)]

    def sample_question(self, difficulty: int = None) -> dict | None:
        """Sample a question with sliding-scale difficulty and freshness weighting.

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
        if difficulty is not None:
            sub_diff = random.randint(1, max(1, difficulty))
            min_rate = max(0.01, 1.0 - sub_diff * 0.08)
            rate_pool = []
            for q in pool:
                attempts = q.get("attempts", 0)
                if attempts < RERANK_MIN_ATTEMPTS:
                    rate_pool.append(q)
                else:
                    rate = q.get("correct", 0) / attempts
                    if rate >= min_rate:
                        rate_pool.append(q)
            if rate_pool:
                pool = rate_pool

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
        """Record a training attempt on a question."""
        for q in self.questions:
            if q.get("id") == question_id:
                q["attempts"] = q.get("attempts", 0) + 1
                if correct:
                    q["correct"] = q.get("correct", 0) + 1
                q["last_used"] = int(time.time())
                self.stats["total_attempts"] = self.stats.get("total_attempts", 0) + 1

                # Update tier on every attempt
                if q["attempts"] > 0:
                    rate = q["correct"] / q["attempts"]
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
            rate = q["correct"] / q["attempts"]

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
