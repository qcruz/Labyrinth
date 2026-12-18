import unittest

import torch

from experiments.action_conditioned_heads import ConditionalHeads, ti, TokenGraphWorldModel


class ConditionalTest(unittest.TestCase):
    def test_predictions_and_gradient_isolation(self):
        wm = TokenGraphWorldModel()
        actions = sorted(ti.ENABLED_CONTROLS)
        wm.register_control_tokens(actions)
        an = ti.build_an(wm)
        _, _, heads = ti.build_optimizers(an, ti.build_an(wm))
        ctx, opts = wm.get_compact_state_activated([[t] for t in actions])
        model = ConditionalHeads(an, wm, "both")
        expected = torch.cat([an.confidence_head(ctx), an.novelty_head(ctx)])
        torch.testing.assert_close(model(ctx, opts), expected.expand(len(actions), 2))
        opt = model.optimizer(heads.state_dict())
        model.update(opt, ctx[None], opts[:1], torch.tensor([[1., 0.]]))
        self.assertTrue(all(p.grad is None for p in an.parameters()))
        self.assertEqual((model.offset[:len(model.ids)] != 0).any(1).sum().item(), 1)
        pred = model(ctx, opts)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertFalse(torch.equal(pred[0], pred[1]))
        torch.testing.assert_close(model(ctx, opts.flip(0)), pred.flip(0))
        torch.testing.assert_close(model(ctx[None], opts[None])[0], pred)
        torch.testing.assert_close(model(ctx[None], opts[:1])[0], pred[0])

    def test_context_optimizer_matches_training_loop(self):
        from scripts.train_focused import train_transition_heads

        wm = TokenGraphWorldModel()
        an = ti.build_an(wm)
        _, _, heads = ti.build_optimizers(an, ti.build_an(wm))
        ctx = torch.randn(6, wm.compact_context_size())
        opts = torch.randn(6, wm.activated_num_signals())
        targets = torch.rand(6, 2)
        samples = [(c, None, y[1].item(), y[0].item()) for c, o, y in zip(ctx, opts, targets)]
        train_transition_heads(an, samples, heads)
        model = ConditionalHeads(an, wm, "context")
        opt = model.optimizer(heads.state_dict())
        model.update(opt, ctx, opts, targets)
        train_transition_heads(an, samples, heads)
        expected = torch.cat([an.confidence_head(ctx), an.novelty_head(ctx)], dim=-1)
        torch.testing.assert_close(model(ctx, opts), expected)

    def test_integrated_head_matches_experiment(self):
        from scripts.train_focused import train_transition_heads

        wm = TokenGraphWorldModel()
        an = ti.build_an(wm)
        _, _, heads = ti.build_optimizers(an, ti.build_an(wm))
        reference = ConditionalHeads(an, wm, "both")
        opt = reference.optimizer(heads.state_dict())
        ctx = torch.rand(8, wm.compact_context_size())
        actions = torch.rand(8, wm.activated_num_signals())
        actions[:, -2] = an.transition_ids[:8]
        targets = torch.rand(8, 2)
        samples = [(x, a, y[1].item(), y[0].item()) for x, a, y in zip(ctx, actions, targets)]
        reference.update(opt, ctx, actions, targets)
        train_transition_heads(an, samples, heads)
        _, pred = an.transition_predictions(ctx, actions)
        torch.testing.assert_close(pred, reference(ctx, actions))
        torch.testing.assert_close(an.transition_offset, reference.offset)
