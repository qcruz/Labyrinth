import unittest
from unittest.mock import patch
import torch
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching, sample_input
from scripts.train_incremental import build_an, build_optimizers, ENABLED_CONTROLS
from scripts.self_test_round import ObservationRound


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.w = w = TokenGraphWorldModel()
        w.input_mode = 'encoded_v1'
        w.round_tests = True
        w.enable_shutter()
        self.policy = build_an(w)
        self.tests = ByteTests(interval=1, rounds=True)
        self.tests.bind(self.policy)

    def test_space_is_not_empty(self):
        for write in (True, False):
            seen = []
            env = ObservationRound(b'a b', lambda: seen.append(True) or 32, True)
            env.set_tools(self.w, an=self.policy, teach_controls=False)
            env._enabled_controls = ENABLED_CONTROLS
            env.reset()
            self.assertIn(self.w.vocab[' '], self.w._ctx_activation)
            self.assertIn(' ',self.w.byte_shutter.alphabet)
            if write:
                env.step(env.options.index('«space»'))
            self.assertFalse(seen)
            _, _, done, info = env.step(env.options.index('«submit»'))
            self.assertTrue(done)
            self.assertEqual(info['exact_match'],write)
            self.assertEqual(seen,[True])

    def test_shared_training_and_resume(self):
        scorer = build_an(self.w)
        training = (scorer,None)
        before = self.policy.policy_head.weight.detach().clone()
        saved = dict(self.w.vocab)
        with patch('src.world_model.byte_test.byte_options',side_effect=AssertionError), torch.no_grad():
            for source in ('training','sandbox','corpus'):
                with watching(self.tests,self.policy,source,training=training):
                    sample_input(self.w,b'ab')
        self.assertFalse(torch.equal(before,self.policy.policy_head.weight))
        self.assertEqual(saved,self.w.vocab)
        self.assertFalse(self.w._ctx_activation)
        resumed = ByteTests(self.tests.state_dict())
        self.assertEqual(resumed.summary(),self.tests.summary())
        self.assertEqual(resumed.summary()['by_source'],dict(training=1,sandbox=1,corpus=1))
        self.assertEqual(resumed.summary()['forecasts'],3)
        self.assertTrue(all(p.grad is None for p in scorer.parameters()))

    def test_outcome_cannot_change_policy_credit(self):
        from copy import deepcopy
        from scripts.self_test_round import run_round, MICRO_LR
        from src.environments.text_production import TextProductionEnv
        a, b = deepcopy(self.policy), deepcopy(self.policy)
        # Force the same emitted space in both runs, then reveal different bytes.
        def choose(dist):
            return torch.tensor(0)
        def available(env):
            return ['«space»','«submit»'] if env.step_count == 0 else ['«submit»','«space»']
        with patch.object(TextProductionEnv,'_available_controls',available), \
             patch('torch.distributions.Categorical.sample',choose):
            for model, target in [(a,32),(b,33)]:
                tests = ByteTests(rounds=True)
                run_round(tests,model,self.w,b'x',target,'training',True,None)
                self.assertEqual(tests.totals['correct'],int(target==32))
        self.assertFalse(torch.equal(a.reward_head[-1].bias,b.reward_head[-1].bias))
        changes = []
        for (name,x), y, z in zip(a.named_parameters(),b.parameters(),self.policy.parameters()):
            if not name.startswith(('reward_', 'value_head', 'confidence_head', 'novelty_head')):
                self.assertTrue(torch.equal(x,y),name)
                changes.append((x-z).detach().norm())
        norm = torch.stack(changes).norm().item()
        self.assertGreater(norm,0)
        self.assertLess(norm,2.1*MICRO_LR)
