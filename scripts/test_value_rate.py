import io
import unittest
import torch

from scripts.value_rate import rate_batch, summarize, LONG, SHORT
from scripts.new_checkpoint import new_state


def decision(reward, done=False, prediction=0.):
    return (None, None, None, None, None, None, 0 if done else -1,
            (torch.zeros(102), float(prediction)), None, reward)


class ValueRateTest(unittest.TestCase):
    def test_delayed_targets_and_resume(self):
        state, report = {}, {}
        self.assertFalse(rate_batch([decision(i) for i in range(255)], state, report))
        self.assertNotIn("value_mae", summarize(state, report))
        buf = io.BytesIO()
        torch.save(state, buf)
        buf.seek(0)
        state = torch.load(buf, weights_only=False)
        _, targets = rate_batch([decision(255)], state, report)
        metrics = summarize(state, report)
        self.assertEqual(targets.tolist(), [(31.5 + 127.5)/2])
        self.assertEqual(metrics["rate_trend"], 96)
        self.assertEqual(metrics["value_rate_samples"], 1)
        self.assertEqual(len(state["pending"]), LONG - 1)

    def test_baseline_uses_past_only(self):
        state, report = {}, {}
        rate_batch([decision(-1) for _ in range(LONG)], state, report)
        rate_batch([decision(1, prediction=1) for _ in range(LONG)], state, report)
        m = summarize(state, report)
        self.assertEqual(m["value_baseline_samples"], 1)
        self.assertEqual(m["rate_baseline_mae"], 2)
        self.assertEqual(m["rate_model_mae"], 0)

    def test_same_stream_with_or_without_submissions(self):
        # End markers and batch boundaries cannot alter action-based targets.
        rewards = [float(i % 19 - 9) for i in range(700)]
        a, b = {}, {}
        _, full = rate_batch([decision(r) for r in rewards], {}, a)
        state = {}
        chunks = []
        for i in range(0, len(rewards), 90):
            data = [decision(r, done=j % 7 == 0) for j,r in enumerate(rewards[i:i+90])]
            batch = rate_batch(data, state, b)
            if batch:
                chunks.append(batch[1])
        torch.testing.assert_close(full, torch.cat(chunks))
        self.assertEqual(a, b)
        self.assertEqual(len(full), len(rewards) - LONG + 1)
        for i, target in enumerate(full):
            expected = sum(sum(rewards[i:i+n])/n for n in (SHORT, LONG))/2
            self.assertAlmostEqual(target.item(), expected)

    def test_fresh_has_no_history(self):
        state = new_state(feed_sources={})
        self.assertNotIn("value_rate_state", state)
        self.assertEqual(state["value_target"], "lifetime_self_test_accuracy_v1")
        self.assertEqual(state["byte_self_test"]["totals"]["tests"], 0)
