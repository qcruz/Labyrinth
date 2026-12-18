import unittest
from unittest.mock import patch
import torch
from src.world_model import TokenGraphWorldModel
from scripts.sandbox_eval import probe
from scripts.train_incremental import build_an, ENABLED_CONTROLS


class DirectPackTest(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.wm.input_mode = "direct_v1"

    def test_direction_threshold_parallel(self):
        w = self.wm
        a,b = [w._get_or_create(t) for t in "ab"]
        w._ctx_activation = {a: .7, b: .5}
        w._neighbors = {a:{b}, b:{a}}
        edge = (1,1,1,0,1,.2,.1)
        w._edges = {(a,b):edge}
        def read():
            return w.get_compact_state_activated([["a"],["b"]])
        x,y = read()
        w._edges = {(b,a):edge}
        z,t = read()
        self.assertFalse(torch.equal(x,z))
        self.assertFalse(torch.equal(y,t))
        w._split_edges[b,a] = [(*edge[:5],.8,.1)]
        u,_ = read()
        self.assertEqual(w.last_pack_stats["kept_splits"],1)
        w._split_edges[b,a] = [(*edge[:5],.6,.1)]
        self.assertFalse(torch.equal(u,read()[0]))

    def test_overflow_and_empty(self):
        w = self.wm
        self.assertEqual(w.get_compact_state_activated([])[1].shape,(0,474))
        for i in range(55):
            w._ctx_activation[w._get_or_create(str(i))] = .25
        w._neighbors = {0:set(range(1,55))}
        w._edges = {(0,i):(100,1,1,0,1,.2,.1) for i in range(1,55)}
        w._split_edges = {(0,i):[(1,1,1,0,1,.9,.1)] for i in range(1,55)}
        with patch.object(w,'_compute_activation_fingerprint',side_effect=AssertionError):
            ctx,opts = w.get_compact_state_activated([["0"],["unknown"]])
        self.assertEqual(ctx.shape,(472,))
        self.assertEqual(opts.shape,(2,474))
        self.assertEqual(w.last_pack_stats,dict(nodes=55,kept_nodes=48,links=108,
                                               kept_links=32,splits=54,kept_splits=8))
        self.assertEqual(w.next_id,55)

    def test_mode_and_sandbox(self):
        w = self.wm
        w.enable_shutter()
        state = w.state_dict()
        copy = TokenGraphWorldModel()
        copy.load_state_dict(state)
        self.assertEqual(copy.input_mode,'direct_v1')
        result = probe(copy,build_an(copy),None,ENABLED_CONTROLS,
                       [dict(id='a',context_tokens=['x'],answer='x')],build_an(copy))
        self.assertTrue(result)
        state.pop('input_mode')
        copy.load_state_dict(state)
        self.assertEqual(copy.input_mode,'bands')
        with self.assertRaises(ValueError):
            copy.load_state_dict(dict(state,input_mode='unknown'))
