import unittest

from scripts.train_focused import alignment_by_outcome


class Alignment(unittest.TestCase):
    def test_constant_cost_and_opposing_groups(self):
        def row(correct, prediction, reward):
            return (None,) * 6 + (correct, None, prediction, reward)
        steps = [row(-1, 2, -.02), row(1, 1, 3.48),
                 row(-1, 1, -.02), row(0, -1, -1)]
        conf = [.2, .8, .8, .2]
        out = alignment_by_outcome(conf, conf, steps, [False, True, False, False])
        self.assertEqual(out["confidence_target"], 1)
        self.assertIsNone(out["ordinary"]["confidence_observed_reward"])
        self.assertEqual(out["ordinary"]["confidence_reward"], -1)
        self.assertEqual(out["submitted"]["confidence_correct"], 1)
        self.assertEqual(out["submitted"]["reward_correct"], 1)
        self.assertEqual(out["forced"]["samples"], 1)
        self.assertIsNone(out["voluntary"]["confidence_reward"])

    def test_repeated_fractional_cost(self):
        from src.world_model.byte_test import pearson
        self.assertIsNone(pearson(range(1708), [-.02] * 1708))

    def test_empty(self):
        self.assertEqual(alignment_by_outcome([], [], [], []), {"confidence_target": None})
