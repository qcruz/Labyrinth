"""Sandbox regressions with a small graph and no training-file writes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts import sandbox_eval as sandbox
from scripts import train_incremental as trainer
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.wm = TokenGraphWorldModel()
        self.wm.observe_sequence(["blue", "sky"])
        self.wm.register_control_tokens(["«submit»","«dampen»"])
        self.an = trainer.build_an(self.wm)
        self.ctx, self.options = self.wm.get_compact_state_activated([["«submit»"],["«dampen»"]])

    def test_direct_inputs_and_gradient_isolation(self):
        an = self.an
        ctx, opts = self.ctx, self.options
        logits, value = an((ctx,opts))
        original = an.last_reward_pred.detach().clone()
        # Zero-initialized readout adds policy and pre-action value once.
        with torch.no_grad():
            an.reward_evidence.weight[0,-2:] = torch.tensor([.3,.7])
        logits, value = an((ctx,opts))
        torch.testing.assert_close(an.last_reward_pred, original + .3*logits + .7*value)
        an.last_reward_pred[1].backward()
        grad = an.reward_evidence.weight.grad[0]
        torch.testing.assert_close(grad,torch.cat((ctx,opts[1],logits[1:2],value.reshape(1))))
        self.assertIsNone(an.policy_head.weight.grad)
        self.assertIsNone(an.value_head[0].weight.grad)
        self.assertIsNone(an.confidence_head[0].weight.grad)
        self.assertIsNone(an.novelty_head[0].weight.grad)
        self.assertIsNone(an.context_proj.weight.grad)

    def test_optimizer_resume(self):
        old = self.an
        opt, scoring, _ = trainer.build_optimizers(old, trainer.build_an(self.wm))
        old((self.ctx,self.options))
        old.last_reward_pred.sum().backward()
        opt.step()
        params = old.state_dict()
        params.pop("reward_evidence.weight")
        restored = trainer.build_an(self.wm)
        restored.load_state_dict(params)
        self.assertEqual(restored.reward_evidence.weight.count_nonzero(),0)
        new, new_score, _ = trainer.build_optimizers(restored, trainer.build_an(self.wm))
        for prior, current in ((opt,new),(scoring,new_score)):
            state = prior.state_dict()
            key = state["param_groups"][0]["params"].pop()
            state["state"].pop(key,None)
            current.load_state_dict(state)
        torch.testing.assert_close(opt.state[old.reward_head[0].weight]["exp_avg"],
                                   new.state[restored.reward_head[0].weight]["exp_avg"])
        restored((self.ctx,self.options))
        restored.last_reward_pred.sum().backward()
        new.step()
        self.assertGreater(restored.reward_evidence.weight.count_nonzero(),0)

    def test_session_panel(self):
        import random
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"questions.json"
            pool = [dict(id=str(i),context_tokens=["test"],answer=str(i)) for i in range(200)]
            pool[0]["retired"] = True
            path.write_text(json.dumps({"questions":pool}))
            sample = sandbox.probe_questions(path,rng=random.Random(12))
            self.assertEqual(len({q["id"] for q in sample}),100)
            self.assertNotIn("0", {q["id"] for q in sample})
            self.assertNotEqual(sample,sandbox.probe_questions(path,rng=random.Random(13)))
            path.write_text(json.dumps({"questions":pool[:80]}))
            with self.assertRaises(ValueError):
                sandbox.probe_questions(path)
            self.assertEqual(len(sample),100)

    def test_online_updates(self):
        base = copy.deepcopy(self.an.state_dict())
        learner = sandbox.SandboxLearner(self.an)
        with torch.no_grad():
            for i in range(320):
                logits,value = self.an((self.ctx,self.options))
                k = i%2
                f = dict(conf_target=.7,nov_target=.4,net_reward=-.01)
                learner.record(self.ctx,self.options,k,logits.log_softmax(0)[k].item(),
                               self.an.last_value_input,value.item(),.1 if k else -.01,f)
                if i==63:
                    self.assertEqual(learner.updates,1)
                    self.assertFalse(torch.equal(base["policy_head.weight"],self.an.policy_head.weight))
            t = learner.summary()
        self.assertEqual(t["updates"],5)
        self.assertEqual(t["value_rate_samples"],65)
        self.assertAlmostEqual(t["generated_per_action"],.045)
        for name in ("policy_head","value_head","reward_head","confidence_head","novelty_head"):
            self.assertTrue(any(not torch.equal(v,base[key]) for key,v in self.an.state_dict().items()
                                if key.startswith(name)))

    def test_value_change_is_policy_only(self):
        from unittest.mock import patch
        learner = sandbox.SandboxLearner(self.an)
        for v in (.05, .15, .03, .03):
            learner.record(self.ctx, self.options, 0, 0., self.ctx, v, .01,
                           dict(net_reward=-.2, conf_target=.5, nov_target=.5),
                           defer_update=True)
        with patch("scripts.train_focused.ppo_update") as update:
            report = learner.summary()
        steps = update.call_args.args[1]
        # Rising, falling, unchanged, and final (no successor).
        for row, expected in zip(steps, (.06, -.26, -.02, -.02)):
            self.assertAlmostEqual(row[4], expected)
            self.assertEqual(row[9], -.2)
        self.assertAlmostEqual(report["generated_per_action"], .01)

    def test_time_extension_on_final_step(self):
        from unittest.mock import patch
        from src.environments.sandbox import SandboxEnv
        from src.environments.control_env import CTRL_SUBMIT
        from scripts.sandbox_time import SessionTime
        resolve = SandboxEnv.resolve_control
        def scripted(env, action):
            if env.step_count in (0, 319, 321):
                env.string_buffer = ["more", "time"]
                if env.step_count == 0:
                    return "«skip»", CTRL_SUBMIT, 1, {"round_cap_forced": True}
                return CTRL_SUBMIT, CTRL_SUBMIT, 1, {}
            return resolve(env, action)
        trace = []
        model = self.an.eval()
        with tempfile.TemporaryDirectory() as folder, patch.object(SandboxEnv, "resolve_control", scripted):
            result = trainer.run_sandbox_observation(
                self.wm, model, max_steps=320, learner=sandbox.SandboxLearner(model),
                trial_dir=folder, clock=SessionTime({}), trace=trace)
        self.assertEqual(result["actions"], 324)
        self.assertEqual(result["updates"], 6)
        self.assertEqual(result["tripwire"]["hits"], 1)
        self.assertEqual([x["step"] for x in trace[:-1] if "tripwire" in x], [320])

    def test_credit_across_online_updates(self):
        from unittest.mock import patch
        from scripts.train_focused import ppo_update
        import random
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        random.seed(42)
        model = self.an.eval()
        learner = sandbox.SandboxLearner(model)
        values, batches = [], []
        hook = model.register_forward_hook(
            lambda _, inputs, out: values.append(out[1].item()) if out[1].ndim == 0 else None)
        self.addCleanup(hook.remove)

        def check_update(net, steps, *args, **kwargs):
            self.assertEqual(len(steps), 64)
            # The first four batches see the next state under pre-update weights.
            self.assertEqual(len(values), 65 if len(batches) < 4 else 64)
            for i, row in enumerate(steps):
                self.assertAlmostEqual(row[7][1], values[i])
                delta = values[i+1]-values[i] if i+1 < len(values) else 0.
                self.assertAlmostEqual(row[4], row[8]-values[i]+delta)
            batches.append(len(steps))
            values.clear()
            return ppo_update(net, steps, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch(
                "scripts.train_focused.ppo_update", side_effect=check_update):
            result = trainer.run_sandbox_observation(
                self.wm, model, max_steps=320, learner=learner, trial_dir=folder)
        self.assertEqual(batches, [64]*5)
        self.assertEqual(result["value_rate_samples"], 65)
        self.assertEqual(result["policy_credit"], "reward_rate_delta_v1")
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
