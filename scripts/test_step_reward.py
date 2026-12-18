"""Verify credit assignment without adding observations to any prediction head."""
import unittest
from unittest.mock import patch

import torch

from scripts.sandbox_eval import ProbeEnv
from scripts import train_incremental as trainer
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class StepRewardTests(unittest.TestCase):
    def collect(self, forced=False):
        wm = TokenGraphWorldModel()
        wm.observe_sequence(["sky", "blue"])
        an = trainer.build_an(wm)
        env = ProbeEnv(max_rounds=1, max_steps_per_round=2)
        env.question = {"context_tokens":["sky"], "answer":"blue"}
        env.set_tools(wm, an=an, teach_controls=False)
        actions = iter(["«dampen»", "«dampen»" if forced else "«submit»"])
        with patch.object(torch.distributions.Categorical, "sample",
                          side_effect=lambda: torch.tensor(env.options.index(next(actions)))):
            data = trainer.collect_episodes(wm, an, env, batch_size=1)
        return an, data

    def test_immediate_and_remaining_returns(self):
        for forced in (False, True):
            _, data = self.collect(forced)
            a, b = data[0]
            terminal = -1.52 if forced else -1.5
            self.assertAlmostEqual(a[9], -.02)
            self.assertAlmostEqual(b[9], terminal)
            self.assertAlmostEqual(a[10], terminal - .02)
            self.assertAlmostEqual(b[10], terminal)
            self.assertAlmostEqual(data[8]["nonterminal_reward_mae"], abs(a[8] + .02))
            self.assertAlmostEqual(data[8]["step_reward_mae"],
                                   (abs(a[8] + .02) + abs(b[8]-terminal))/2)
            self.assertAlmostEqual(data[6], abs(b[8]-terminal))

    def test_nonterminal_updates_only_chosen_reward(self):
        an, data = self.collect()
        opt, _, _ = trainer.build_optimizers(an, trainer.build_an(TokenGraphWorldModel()))
        a = data[0][0]
        grads = []
        def capture(module, inputs, out):
            out.register_hook(lambda grad: grads.append(grad.detach().clone()))
        handle = an.reward_head.register_forward_hook(capture)
        try:
            trainer.ppo_update(an, [a], opt)
        finally:
            handle.remove()
        self.assertTrue(grads)
        for grad in grads:
            self.assertTrue(grad.isfinite().all())
            self.assertEqual(grad.nonzero().tolist(), [[0, a[2], 0]])

    def test_active_node_count_from_bands(self):
        wm = TokenGraphWorldModel()
        wm.register_prompt_tokens([str(i) for i in range(101)])
        wm.activate_context(["1", "50", "99", "100"])
        context, _ = wm.get_compact_state_activated(None)
        bands = wm._build_band_partitions()
        counts = [round(float(frac)*len(band)) for frac,band in
                  zip(context[::wm._FINGERPRINT_K], bands)]
        self.assertEqual(counts, [sum(wm._ctx_activation.get(i,0)>0 for i in band)
                                  for band in bands])
