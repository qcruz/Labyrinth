import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import world_view
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class WorldViewTests(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.wm.observe_sequence(['blue','sky'])
        self.wm.activate_context(['blue'])
        self.wm.internal_observations = dict(count=7, context_edges={('sky','«gate»'):(2,3)},
            nodes={'«value_low»':2}, associations={'«gate»':{'«value_low»':2}})

    def test_read_only_and_directions(self):
        wm = self.wm
        old = dict(wm._ctx_activation)
        src, dst = wm.vocab['blue'], wm.vocab['sky']
        wm._edges[(dst,src)] = [3.,1.,7,1.]
        wm._edges[(src,dst)] = [1.,1.,2,1.]
        d = world_view.snapshot(wm, 'sky', 'SK')
        self.assertEqual(d['matches'], ['sky'])
        self.assertEqual([x[:3] for x in d['links']], [['blue','out',3.],['blue','in',1.]])
        self.assertEqual(d['returns'], [['«gate»',2,1.5]])
        self.assertEqual(d['observations'], 7)
        self.assertEqual(wm._ctx_activation, old)
        self.assertNotIn('node', world_view.snapshot(wm, 'absent', ''))

    def test_watch_expiry(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(world_view, '_next_sample', 0):
            folder = Path(folder)
            def emit():
                world_view._next_sample = 0
                world_view.sample(self.wm, SimpleNamespace(view_epoch=7),'«gate»',0.1,0.2,folder)
            emit()
            self.assertFalse((folder/'world_view.json').exists())
            self.assertFalse(world_view.request_view(None,'',folder))
            emit()
            d = world_view.request_view(None,'',folder)
            self.assertEqual(d['epoch'],7)
            self.assertEqual(d['selected'],'blue')
            os.utime(folder/'world_watch.json',(0,0))
            emit()
            self.assertEqual(world_view.request_view(None,'',folder), d)
