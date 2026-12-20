"""Run with python3 -m unittest scripts.test_training_updates."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import train_incremental as trainer
from scripts import sandbox_eval
from scripts.new_checkpoint import new_state
from scripts.train_focused import train_transition_heads
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class TrainingUpdates(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.wm.observe_sequence(["blue", "sky"])
        self.an = trainer.build_an(self.wm)

    def test_isolated_head_gradients(self):
        opt, _, heads = trainer.build_optimizers(self.an, trainer.build_an(self.wm))
        main = {id(p) for g in opt.param_groups for p in g["params"]}
        self.assertFalse(any(id(p) in main for g in heads.param_groups for p in g["params"]))
        old = {k: v.clone() for k,v in self.an.named_parameters()}
        x = torch.ones(self.wm.compact_context_size())
        train_transition_heads(self.an, [(x, None, .95, .05)], heads)
        changed = {k.split('.')[0] for k,v in self.an.named_parameters() if not torch.equal(old[k], v)}
        self.assertEqual(changed, {"confidence_head", "novelty_head"})
        self.assertTrue(all(p.grad is None for p in self.an.parameters()))

    def test_prompt_output_and_handler(self):
        env = sandbox_eval.ProbeEnv(max_rounds=1)
        env.question = dict(context_tokens=["blue"], answer="blue")
        env.set_tools(self.wm, an=self.an)
        env.reset()
        self.wm.reset_memory()
        self.wm.activate_context(env.get_initial_context())
        self.assertIn(self.wm.vocab["blue"], self.wm._ctx_activation)
        self.assertFalse(env.string_buffer)
        env.step(env.options.index("«writeTop»"))
        self.assertTrue(env.step(env.options.index("«submit»"))[3]["correct"])
        env.reset()
        env.string_buffer = ["blue","extra"]
        info = env.step(env.options.index("«submit»"))[3]
        self.assertTrue(info["correct"])
        self.assertFalse(info["exact_match"])
        env.reset()
        with patch.object(env, "_do_spread", return_value=0) as handler:
            env.step(env.options.index("«spread»"))
            handler.assert_called_once()

    def test_growth_state(self):
        self.assertEqual(self.wm.compute_growth_rate(), .5)
        self.wm.record_growth_snapshot()
        self.wm.observe_sequence(["new", "words"])
        self.wm.record_growth_snapshot()
        other = TokenGraphWorldModel()
        self.assertEqual(other.compute_growth_rate(), .5)
        other.load_state_dict(self.wm.state_dict())
        self.assertGreater(other.compute_growth_rate(), .5)

    def test_zero(self):
        state = new_state(feed_sources={})
        self.assertFalse(state["wm_state"]["vocab"])
        self.assertFalse(state["textgen_state"]["trained"])
        for k in ["opt_state","head_opt_state","scoring_opt_state"]:
            self.assertFalse(state[k]["state"])
        self.assertEqual(state["epoch"], 0)

    def test_online_sandbox_isolation(self):
        questions = [dict(id="q", context_tokens=["blue"], answer="sky")]
        old = self.wm._sequence_counter
        initial = {k:v.clone() for k,v in self.an.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder, patch.object(trainer, "__file__", folder+"/scripts/example.py"), \
                patch.object(trainer, "SANDBOX_MAX_STEPS", 3), patch.object(sandbox_eval, "probe_questions", return_value=questions):
            trainer.paired_sandbox(self.wm,self.an,None,None,50)
            rows = [json.loads(x) for x in Path(folder,"logs/sandbox_comparisons.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["ids"],["q"])
            self.assertEqual(rows[0]["updates"],1)
            self.assertEqual(rows[0]["protocol"],"reward_head_online_v1")
            for k,v in self.an.state_dict().items():
                torch.testing.assert_close(v, initial[k])
            self.assertTrue(all(r["n"]==1 for r in rows))
        self.assertEqual(old, self.wm._sequence_counter)
        self.assertTrue(self.an.training)

    def test_candidate_forecasts_and_resume(self):
        _, _, heads = trainer.build_optimizers(self.an, trainer.build_an(self.wm))
        self.wm.register_control_tokens(["«submit»", "«dampen»"])
        ctx, options = self.wm.get_compact_state_activated([["«submit»"], ["«dampen»"]])
        with torch.no_grad():
            self.an((ctx, options))
            baseline = torch.cat((self.an.confidence_head(ctx), self.an.novelty_head(ctx)))
            torch.testing.assert_close(self.an.last_transitions, baseline.expand(2, 2))
        train_transition_heads(self.an, [(ctx, options[1], .95, .05)], heads)
        rows = self.an.transition_offset[:len(self.an.transition_ids)]
        self.assertEqual(int(rows.any(dim=1).sum()), 1)
        restored = trainer.build_an(self.wm)
        restored.load_state_dict(self.an.state_dict())
        _, _, resumed = trainer.build_optimizers(restored, trainer.build_an(self.wm))
        trainer.restore_head_optimizer(resumed, heads.state_dict())
        self.assertEqual(resumed.state[restored.transition_offset]["step"].item(), 3)
        with torch.no_grad():
            restored((ctx, options))
            predictions = restored.last_transitions.clone()
            restored.select_transition(1)
            torch.testing.assert_close(torch.stack((restored.last_confidence,
                                                    restored.last_novelty)), predictions[1])
            restored((ctx, options.flip(0)))
            torch.testing.assert_close(restored.last_transitions, predictions.flip(0))

    def test_old_head_optimizer(self):
        legacy = torch.optim.Adam(list(self.an.confidence_head.parameters()) +
                                  list(self.an.novelty_head.parameters()), lr=.001)
        ctx = torch.ones(self.wm.compact_context_size())
        train_transition_heads(self.an, [(ctx, None, .3, .6)], legacy)
        _, _, heads = trainer.build_optimizers(self.an, trainer.build_an(self.wm))
        trainer.restore_head_optimizer(heads, legacy.state_dict())
        self.assertNotIn(self.an.transition_offset, heads.state)
        for param, state in legacy.state.items():
            torch.testing.assert_close(heads.state[param]["exp_avg"], state["exp_avg"])
