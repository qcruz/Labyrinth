import unittest
from unittest.mock import patch
import torch
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching
from src.world_model.sparse_reward import payout, advantage, TARGET, MAX_REWARD
from scripts.train_focused import build_an, ppo_update
from scripts.self_test_round import ObservationRound, run_round, MICRO_LR
from scripts.sandbox_eval import SandboxLearner


class SparseRewardTests(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.w.input_mode = 'encoded_v1'
        self.w.round_tests = self.w.sparse_reward = True
        self.w.enable_shutter()
        self.model = build_an(self.w)
        self.tests = ByteTests(sparse=True)
        self.tests.bind(self.model)

    def test_bounds(self):
        self.assertEqual(payout(0,0,1,.5),0)
        self.assertEqual(payout(1,.9,.2,.5),3.5)
        self.assertEqual(payout(1,0,1,.5),MAX_REWARD)
        self.assertAlmostEqual(payout(1,.3,.8,.5),4.235)
        for mean in (0,.1,2,3.5,4,5.25):
            for change in (-1000,0,1000):
                self.assertGreater(advantage(3.5,mean,change),0)
                self.assertLessEqual(advantage(0,mean,change),0)
                self.assertAlmostEqual(advantage(0,mean,1000),-.75*mean)

    def test_confirmed_credit_and_resume(self):
        def choices(env):
            return ['«space»','«submit»'] if not env.step_count else ['«submit»','«space»']
        def run(actual):
            with patch.object(ObservationRound,'_available_controls',choices), \
                 patch('torch.distributions.Categorical.sample',lambda _:torch.tensor(0)), \
                 patch('scripts.self_test_round.ppo_update',wraps=ppo_update) as update:
                before = self.model.policy_head.weight.detach().clone()
                run_round(self.tests,self.model,self.w,b'a',actual,'sandbox',True,None)
                delta = (self.model.policy_head.weight-before).norm().item()
                self.assertGreater(delta,0)
                self.assertLessEqual(delta,2.1*MICRO_LR)
                return [s[4] for s in update.call_args.args[1]]
        self.assertTrue(all(x>0 for x in run(32)))
        self.assertIsNone(self.tests.summary()['value_mae'])
        self.tests = ByteTests(self.tests.state_dict())
        self.assertEqual(self.tests.target,TARGET)
        self.assertTrue(all(x<0 for x in run(33)))
        summary = self.tests.summary()
        self.assertEqual(summary['correct'],1)
        self.assertEqual(summary['tests'],2)
        self.assertEqual(summary['value_samples'],1)
        self.assertGreater(summary['value_mae'],0)
        self.assertAlmostEqual(summary['average_reward'],summary['earned']/2)
        self.assertGreater(self.model.value_head[-1].weight.norm().item(),0)
        self.assertEqual(self.tests.totals['by_source'],{'sandbox':2})

    def test_sandbox_no_unearned_updates(self):
        with watching(self.tests,self.model,'sandbox'):
            learner = SandboxLearner(self.model)
            def step():
                learner.record(None,[None],0,0.,None,0.,1.,
                               dict(credit_before=(0.,0.),nov_target=.3,conf_target=None,net_reward=50))
            step()
            learner.flush()
            self.assertEqual(learner.summary()['updates'],0)
            step()
            self.tests.metrics.update(credit_total=2.,credit_bound=.25)
            with patch('scripts.train_focused.ppo_update') as apply:
                learner.flush(next_value=500.)
                self.assertEqual(apply.call_args.args[1][0][4],2.25)
            self.assertEqual(learner.summary()['updates'],1)
            self.assertEqual(learner.summary()['batches'],2)

    def test_independent_reward(self):
        self.w.activate_bytes(b'ab')
        data=self.w.get_compact_state_activated([['a'],['b']])
        with torch.no_grad():
            self.model.eval()
            self.model.reward_head[0].weight[:,-2:].zero_()
            self.model(data)
            original=self.model.last_reward_pred.clone()
            self.model.confidence_head[-2].bias.add_(5.)
            self.model.value_head[-1].bias.add_(2.)
            self.model(data)
            torch.testing.assert_close(self.model.last_reward_pred,original)

    def test_automatic_sandbox(self):
        import tempfile
        from scripts.train_incremental import run_sandbox_observation
        self.tests.remaining = 1
        self.w.observe_sequence(['red','blue'])
        with tempfile.TemporaryDirectory() as folder, watching(self.tests,self.model,'sandbox'):
            stats = run_sandbox_observation(self.w,self.model,max_steps=8,
                        learner=SandboxLearner(self.model),trial_dir=folder)
        self.assertEqual(stats['batches'],1)
        self.assertEqual(stats['policy_credit'],TARGET)
        self.assertGreater(self.tests.totals['by_source']['sandbox'],0)
