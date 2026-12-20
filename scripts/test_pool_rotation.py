import unittest
from unittest.mock import patch

from scripts.db_checkpoint import clear_counts
from src.data_generators import textprod_db as tp


class PoolRotationTests(unittest.TestCase):
    def test_slow_rotation(self):
        db = tp.TextProdDB()
        db.questions = [dict(answer="a", attempts=n, correct_count=k)
                        for n,k in [(9,9), (29,0), (100,1), (100,89)] +
                        [(10,10)]*4 + [(30,0)]*12]
        with patch.object(db, "flush"), patch.object(tp.random, "random", return_value=0):
            db.stats["total_attempts"] = tp.ROTATION_INTERVAL
            db.save()
            db.save()
            self.assertFalse(any(q.get("retired") for q in db.questions[:4]))
            self.assertEqual(db.stats.get("retired_mastered", 0), 0)
            self.assertEqual(db.stats["retired_hopeless"], 5)
            db.stats["total_attempts"] *= 2
            db.save()
            retry, = [q for q in db.questions if "retry_start_attempts" in q]
            self.assertFalse(retry["retired"])
            self.assertEqual(retry["attempts"], retry["retry_start_attempts"])

    def test_mastery_odds(self):
        for attempts, correct, roll, expected in [
            (1, 1, 0, False), (2, 2, .019, True), (2, 2, .02, False),
            (10, 9, 0, False), (11, 10, .109, True), (11, 10, .11, False),
            (100, 91, .999, True), (200, 180, 0, False),
        ]:
            db = tp.TextProdDB()
            q = dict(id="q", answer="a", attempts=attempts-1, correct_count=correct-1)
            db.questions = [q]
            with patch.object(tp.random, "random", return_value=roll):
                db.record_attempt("q", True)
                self.assertEqual(q.get("retire_reason") == "mastered", expected)

    def test_independent_mastery_and_retry(self):
        db = tp.TextProdDB()
        db.questions = [dict(id=i, answer="a", attempts=99, correct_count=99) for i in range(4)]
        with patch.object(tp.random, "random", return_value=0):
            for i in range(4):
                db.record_attempt(i, False)
            self.assertEqual(db.stats["retired_mastered"], 4)
            self.assertEqual(db.unretire_sample(), 1)
            q, = db.active_questions()
            db.record_attempt(q["id"], True)
            self.assertFalse(q["retired"])
            db.record_attempt(q["id"], True)
            self.assertTrue(q["retired"])
            self.assertEqual(q["attempts"], 102)

    def test_balanced_ties(self):
        db = tp.TextProdDB()
        db.questions = [dict(id=n, attempts=n, correct=n//2 if n%2==0 else 0,
                             answer="a") for n in reversed(range(24))]
        db.questions.extend([dict(retired=True, answer="a"), dict(answer="")])
        for _ in range(2):
            db.rerank_questions()
            active = sorted(db.active_questions(), key=lambda q: (
                -q["correct"]/max(q["attempts"], 1), q["attempts"]))
            tiers = [q["difficulty_tier"] for q in active]
            self.assertEqual(tiers, sorted(tiers))
            self.assertEqual(set(tiers), set(range(1, 11)))
            sizes = [tiers.count(t) for t in set(tiers)]
            self.assertLessEqual(max(sizes)-min(sizes), 1)
            active[0]["retired"] = True

    def test_windows_and_reset(self):
        db = tp.TextProdDB()
        q = dict(id="hard", attempts=100, correct_count=0)
        db.questions = [q, dict(id="easy", attempts=10, correct_count=10)]
        self.assertEqual(tp.pool_scores(db.questions), {"pool_questions": 0})
        for i in range(101):
            db.record_attempt("hard", i >= 91)
        db.record_attempt("easy", True)
        q.update(retired=True, retire_reason="hopeless")
        result = tp.pool_scores(db.questions)
        self.assertEqual(len(q["recent_results"]), 100)
        self.assertEqual(result["pool_last10"], 100)
        w = 2 - 10/201
        self.assertAlmostEqual(result["pool_last100"], 100*(1+w*.1)/(1+w), places=5)
        self.assertGreater(result["pool_gain100"], 0)
        clear_counts("textprod", dict(questions=db.questions, stats=db.stats))
        self.assertEqual(tp.pool_scores(db.questions)["pool_questions"], 0)

    def test_capacity(self):
        db = tp.TextProdDB()
        db.questions = [dict(id="original", retired=True)]
        def add():
            db.questions.extend(dict(id=i, source=i%2) for i in range(50))
        with patch.object(db, "_import_all_sources", add), patch.object(db, "save"), \
                patch.object(tp, "MAX_QUESTIONS", 25):
            self.assertEqual(db.refresh(), 20)
            self.assertEqual(db.refresh(), 4)
            self.assertEqual(db.refresh(), 0)
            self.assertEqual(db.questions[0]["id"], "original")
