from copy import deepcopy
import random
import unittest
from unittest.mock import patch

import torch

from scripts.train_focused import build_an
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, byte_options, correlations, learn_input, watching


class SparseTests(unittest.TestCase):
    def setUp(self):
        self.graph = TokenGraphWorldModel()
        self.graph.input_mode = 'direct_v1'
        self.graph.enable_shutter()
        self.model = build_an(self.graph)

    def test_feedback_and_isolation(self):
        a = self.model
        before = deepcopy(a.state_dict())
        a.last_value_input = sentinel = torch.tensor([7.])
        py, rng = random.getstate(), torch.get_rng_state()
        tests = ByteTests(interval=1)
        with torch.no_grad():
            inputs = byte_options(b'ab', self.graph)
            trial = tests.predict(a, inputs)
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in a.state_dict().items()))
            tests.confirm(trial, (trial[3]+1)%256, 'sandbox')
        self.assertEqual(tests.totals['correct'], 0)
        self.assertIs(a.last_value_input,sentinel)
        for name in ['policy_head','reward_head']:
            self.assertTrue(any(not torch.equal(v,before[k]) for k,v in a.state_dict().items()
                                if k.startswith(name)))
        self.assertTrue(all(p.grad is None for p in a.parameters()))
        self.assertEqual(random.getstate(),py)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(len(self.graph.vocab),0)

    def test_prefix_and_resume(self):
        tests=ByteTests()
        tests.remaining=2
        with patch('src.world_model.byte_test.byte_options', wraps=byte_options) as options:
            tests.consume(b'abXtail',self.model,self.graph,'training')
            options.assert_called_once_with(b'ab',self.graph,text=False)
        state = deepcopy(tests.state_dict())
        restored = ByteTests(state)
        other = deepcopy(self.model)
        for obj,model in [(tests,self.model),(restored,other)]:
            obj.consume(b'abcde'*4000,model,self.graph,'corpus')
        self.assertEqual(tests.summary(),restored.summary())
        self.assertEqual(tests.remaining,restored.remaining)
        self.assertTrue(1 < tests.totals['tests'] < 15)
        torch.testing.assert_close(self.model.state_dict(),other.state_dict())

    def test_input_and_eval(self):
        tests=ByteTests(interval=1)
        other=deepcopy(self.graph)
        with watching(tests,self.model,'sandbox'):
            learn_input(self.graph,['red','sky'])
        learn_input(other,['red','sky'])
        self.assertEqual(tests.totals['by_source'],{'sandbox':6})
        self.assertEqual(other._edges,self.graph._edges)
        self.assertEqual(other.byte_shutter.counts,self.graph.byte_shutter.counts)
        self.assertEqual(self.graph.byte_shutter.counts['bytes'],7)

    def test_correlations(self):
        x,y,z=[1,2,3],[3,2,1],[0,0,0]
        c=correlations(x,y,x,z,y)
        self.assertEqual(c['confidence_value'],1.)
        self.assertEqual(c['novelty_value'],-1.)
        self.assertIsNone(c['confidence_reward'])
        self.assertEqual(c['confidence_observed_reward'],-1.)

    def test_persistent_graph_and_read_only_activation(self):
        graph = self.graph
        graph.register_prompt_tokens(sorted(graph.byte_shutter.alphabet))
        graph.observe_sequence(["France", "Paris", "P"])
        graph.activate_context(["France"])
        for mode in ("direct_v1", "bands"):
            graph.input_mode = mode
            before = deepcopy(graph.state_dict())
            activation = graph._ctx_activation.copy()
            counts = graph._ctx_activation_count.copy()
            ctx, opts, _ = byte_options(b"France Paris", graph, text=True)
            self.assertEqual(len(opts), 256)
            self.assertEqual(activation, graph._ctx_activation)
            self.assertEqual(counts, graph._ctx_activation_count)
            after = graph.state_dict()
            torch.testing.assert_close(after.pop("node_embedding"), before.pop("node_embedding"))
            self.assertEqual(after, before)
            graph.clear_context_activation()
            other, _, _ = byte_options(b"Paris", graph)
            graph.activate_context(["France"])
            current, _, _ = byte_options(b"Paris", graph)
            self.assertFalse(torch.equal(other, current))
            for _ in range(3):
                graph.observe_sequence(["s", "P"])
            _, updated, _ = byte_options(b"France Paris", graph, text=True)
            self.assertFalse(torch.equal(opts[80], updated[80]))

    def test_prompt_before_registration_and_no_suffix_leak(self):
        from unittest.mock import Mock
        from src.environments.text_production import TextProductionEnv
        trials = []
        for suffix in ("Xfuture", "Ysecret"):
            graph = deepcopy(self.graph)
            graph.register_prompt_tokens(sorted(graph.byte_shutter.alphabet))
            env = TextProductionEnv()
            env.set_tools(graph, teach_controls=False)
            env._db = Mock()
            env._db.sample_question.return_value = dict(context_tokens=["France",suffix], answer="end")
            tests = ByteTests()
            tests.remaining = 7
            def capture(net, inputs):
                self.assertNotIn(suffix, graph.vocab)
                self.assertFalse(graph._ctx_activation)
                trials.append(inputs)
                return ByteTests.predict(tests, net, inputs)
            with patch.object(tests, "predict", side_effect=capture), watching(tests,deepcopy(self.model),"training"):
                env.reset()
            self.assertIn(suffix, graph.vocab)
            self.assertEqual(tests.totals["tests"],1)
        torch.testing.assert_close(*trials)

    def test_old_prefix_visible_and_sampled_once(self):
        self.graph.observe_sequence(["anchor", "distant"])
        old = b"anchor " + b"x"*48
        short = b"x"*32
        ctx, _, _ = byte_options(old, self.graph, text=True)
        tail, _, _ = byte_options(short, self.graph, text=True)
        self.assertFalse(torch.equal(ctx, tail))
        tests = ByteTests(interval=1)
        with patch('src.world_model.byte_test.byte_options', wraps=byte_options) as options:
            with watching(tests,self.model,"corpus"):
                learn_input(self.graph, ["abcde"], observe_sequence=True)
        self.assertEqual([c.args[0] for c in options.call_args_list],[b'a',b'ab',b'abc',b'abcd'])
        self.assertEqual(self.graph.byte_shutter.counts["bytes"],5)

    def test_media_is_deferred_until_prediction(self):
        from src.environments.text_production import TextProductionEnv
        env = TextProductionEnv()
        env.set_tools(self.graph, teach_controls=False)
        env._current_question = {"image":list(range(8))}
        tests = ByteTests()
        tests.remaining = 2
        with watching(tests,self.model,"training"):
            env._load_media()
            self.assertFalse(self.graph._ctx_activation)
            env.activate_frame(learn=True)
        self.assertTrue(self.graph._ctx_activation)
        self.assertEqual(tests.totals["eligible_bytes"],7)

    def test_reader_migration(self):
        old = ByteTests().state_dict()
        old.pop("reader")
        old["predictive_metrics"]["n"] = 5
        old["totals"].update(tests=10, correct=3)
        old["familiarity"] = {"prefix":(5,2.), "live":(10,3.)}
        tests = ByteTests(old)
        self.assertEqual(tests.accuracy,.3)
        self.assertEqual(tests.summary()["forecasts"],0)
        self.assertEqual(tests.remaining,old["remaining"])
        self.assertEqual(tests.familiarity, {"live":(10,3.)})
