import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from scripts.train_focused import build_an, ppo_update
from scripts.sandbox_eval import SandboxLearner
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, byte_options, watching


class LifetimeHeads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.net = build_an(TokenGraphWorldModel())
        graph = TokenGraphWorldModel()
        graph.input_mode = "direct_v1"
        graph.observe_sequence(["previous", "bytes"])
        self.inputs = byte_options(b"previous bytes", graph, text=True)
        self.stream = ByteTests()

    def test_old_counters_and_forecasts(self):
        old = self.stream.state_dict()
        old.pop("predictive_metrics")
        old["totals"].update(tests=900, correct=13, confidence_sum=11.)
        stream = ByteTests(old)
        self.assertIsNone(stream.summary()["confidence"])
        pred = stream.predict(self.net, self.inputs)
        before = deepcopy(self.net.state_dict())
        self.assertTrue(all(0 <= float(x.detach()) <= 1 for x in (pred[2], *pred[4:7])))
        stream.confirm(pred, pred[3], "sandbox")
        for head in ("confidence_head", "reward_head", "novelty_head", "value_head"):
            self.assertTrue(any(not torch.equal(t, before[k]) for k,t in
                                self.net.state_dict().items() if k.startswith(head)), head)
        self.assertAlmostEqual(stream.accuracy, 14/901)
        self.assertAlmostEqual(stream.summary()["delta"], 14/901 - 13/900)
        self.assertEqual(stream.summary()["forecasts"], 1)
        self.assertAlmostEqual(stream.summary()["value_mae"], abs(float(pred[6].detach())-14/901))
        stream = ByteTests(deepcopy(stream.state_dict()))
        pred = stream.predict(self.net, self.inputs)
        stream.confirm(pred, (pred[3]+1)%256, "corpus")
        self.assertAlmostEqual(stream.accuracy, 14/902)
        self.assertLess(stream.summary()["delta"], 0)
        self.assertEqual(stream.summary()["forecast_accuracy"], .5)

    def test_novelty_and_confidence(self):
        self.assertEqual(self.stream.novelty(.6, "live"), .5)
        self.assertGreater(self.stream.novelty(.1, "live", commit=False), .5)
        self.assertLess(self.stream.novelty(.8, "live"), .5)
        first = self.stream.predict(self.net, self.inputs)
        with torch.no_grad():
            self.net.novelty_head[2].bias.add_(2)
        second = self.stream.predict(self.net, self.inputs)
        self.assertLess(second[4].item(), first[4].item())

    def test_no_self_test_no_relabel(self):
        net = self.net
        self.stream.bind(net)
        state = deepcopy(net.state_dict())
        ctx, opts, _ = self.inputs
        opts = opts[:3]
        with torch.no_grad():
            logits, val = net((ctx, opts))
        steps = [(ctx, opts, i, logits.log_softmax(0)[i].item(), float(i), 0., 1.,
                  (net.last_value_input, val.item()), 0., 3.5, 3.5) for i in range(2)]
        ppo_update(net, steps, torch.optim.Adam(net.parameters()),
                   head_train_samples=[(ctx,opts[0],.1,.9)])
        for k,t in net.state_dict().items():
            if k.startswith(("confidence_head","value_head","reward_head","reward_evidence")):
                torch.testing.assert_close(t, state[k], atol=0, rtol=0)
        self.assertIsNone(self.stream.accuracy)

    def test_policy_credit(self):
        ctx, opts, _ = self.inputs
        with watching(self.stream, self.net, "sandbox"), patch("scripts.train_focused.ppo_update") as update:
            learner = SandboxLearner(self.net)
            self.stream.totals.update(correct=1, tests=4)
            learner.record(ctx, opts, 0, 0., ctx, .2, .99,
                           dict(accuracy_before=.25, conf_target=None, nov_target=.3, net_reward=-3.))
            self.stream.totals.update(correct=2, tests=5)
            learner.flush(next_value=.3)
            self.assertAlmostEqual(update.call_args.args[1][0][4], .15+.10)
            self.assertEqual(learner.summary()["value_rate_samples"], 5)

    def test_sandbox_runtime(self):
        import tempfile
        from scripts.train_incremental import run_sandbox_observation
        graph = TokenGraphWorldModel()
        graph.observe_sequence(["sun", "cloud"])
        stream = ByteTests(interval=256)
        stream.remaining = 1
        with tempfile.TemporaryDirectory() as folder, watching(stream, self.net, "sandbox"):
            result = run_sandbox_observation(graph, self.net, max_steps=8,
                        learner=SandboxLearner(self.net), trial_dir=folder)
        self.assertGreater(stream.totals["by_source"]["sandbox"], 0)
        self.assertEqual(result["updates"], 1)
        self.assertEqual(result["policy_credit"], stream.summary()["target"])
