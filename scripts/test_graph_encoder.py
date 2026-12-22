import unittest
import torch
from scripts.train_focused import build_an, batch_contexts
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, byte_options


class GraphReadout(unittest.TestCase):
    def setUp(self):
        w = self.w = TokenGraphWorldModel()
        w.input_mode = 'encoded_v1'
        w.enable_shutter()
        self.an = build_an(w)
        self.tests = ByteTests()
        self.tests.bind(self.an)

    def test_full_context_and_gradients(self):
        w, an = self.w, self.an
        opts = [['0'], ['1']]
        empty, _ = w.get_compact_state_activated(opts)
        for i in range(60):
            w._ctx_activation[w._get_or_create(str(i))] = .25
        edge = (1,1,1,0,1,.2,.1,2)
        w._neighbors = {0:set(range(1,60))}
        w._edges = {(0,i):edge for i in range(1,60)}
        w._split_edges = {(0,59):[edge]}
        ctx, options = w.get_compact_state_activated(opts)
        self.assertEqual(w.last_pack_stats['kept_nodes'],60)
        self.assertEqual(w.last_pack_stats['kept_links'],60)
        w._split_edges.clear()
        other, _ = w.get_compact_state_activated(opts)
        out = an.encode_context(batch_contexts([ctx,other,empty]))
        self.assertEqual(out.shape,(3,128))
        self.assertTrue(out.isfinite().all())
        self.assertFalse(torch.allclose(out[0],out[1]))
        torch.testing.assert_close(out[0],an.encode_context(ctx[None])[0])
        logits, value = an((ctx,options))
        for head in (logits[0], value, an.last_reward_pred[0], an.last_confidence, an.last_novelty):
            grad, = torch.autograd.grad(head,an.graph_encoder.message[0].weight,retain_graph=True)
            self.assertGreater(grad.norm().item(),0)

    def test_self_training(self):
        w, an = self.w, self.an
        before = an.graph_encoder.compress[3].weight.detach().clone()
        trial = self.tests.predict(an,byte_options(b'ab',w))
        self.tests.confirm(trial,97,'sandbox')
        self.assertFalse(torch.equal(before,an.graph_encoder.compress[3].weight))
