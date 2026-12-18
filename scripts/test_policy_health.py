import unittest
from collections import Counter

from scripts.policy_health import collapsed, entropy_coefficient, observe, policy_metrics
from scripts.sandbox_eval import ProbeEnv


class PolicyHealthTest(unittest.TestCase):
    def test_cost(self):
        env = ProbeEnv(max_rounds=1)
        env.question = {"context_tokens": ["blue"], "answer": "sky"}
        for output, reward in [("", -1.5), ("  ", -1.5), ("sun", -1.), ("sky", 3.5)]:
            env.reset()
            env.string_buffer.append(output)
            self.assertEqual(env.step(env.options.index("«submit»"))[1], reward)

    def test_entropy_and_alert(self):
        self.assertAlmostEqual(entropy_coefficient(0, .02), .15)
        self.assertAlmostEqual(entropy_coefficient(.7, .02), .02)
        empty = policy_metrics([0.], [1.], Counter(), 160)
        self.assertTrue(collapsed(empty))
        repeated = policy_metrics([.01], [.999], Counter({"one":160}), 160)
        self.assertTrue(collapsed(repeated))
        health = {}
        for ep in range(1, 4):
            self.assertFalse(observe(health, ep, empty, 0, 0, 160))
        self.assertEqual(health["streak"], 3)

    def test_rolling_milestones(self):
        metrics = policy_metrics([.65], [.4], Counter({"one":90, "two":70}), 160)
        health = {}
        for epoch in range(1, 5):
            self.assertFalse(observe(health, epoch, metrics, 10, 0, 160))
        self.assertEqual(observe(health, 5, metrics, 10, 1, 160), ["retrieval", "exact"])
        self.assertFalse(observe(health, 6, metrics, 10, 0, 160))
        self.assertEqual(len(health["window"]), 5)
