import unittest
from unittest.mock import patch
from scripts.sandbox_time import SessionTime


class SandboxTimeTests(unittest.TestCase):
    def test_exact_once_and_resume(self):
        clock = SessionTime({})
        for draft in [[], ["more"], ["More", "time"], ["more time!"], ["more","time","please"]]:
            self.assertFalse(clock.submit(draft, 1))
        self.assertTrue(clock.submit(["more", "time"], 320))
        self.assertFalse(clock.submit(["more time"], 321))
        resumed = SessionTime(clock.state(completed=True))
        self.assertEqual(resumed.budget, 324)
        self.assertEqual(resumed.hits, 1)
        self.assertEqual(resumed.state(completed=True)["since"], 1)
        self.assertTrue(resumed.submit(["more time"], 12))
        self.assertEqual(resumed.budget, 328)

    def test_caps(self):
        for budget, roll, added in [(320,0,4),(400,0,3),(480,0,2),(560,0,1),
                                    (640,.4,1),(720,.4,0),(799,0,1),(800,0,0)]:
            clock = SessionTime(dict(budget=budget))
            with patch("scripts.sandbox_time.random.random", return_value=roll):
                self.assertTrue(clock.submit(["more", "time"], 1))
            self.assertEqual(clock.budget, budget + added)
            self.assertEqual(clock.hits, 1)
