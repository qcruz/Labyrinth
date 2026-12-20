import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.feed_world_model import feed
from src.utils.run_io import exclusive_run
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class FeedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / 'model.pt'
        (self.root / 'dashboard').mkdir()
        (self.root / 'dashboard/config.json').write_text(json.dumps(
            dict(wm_node_limit=1000, wm_edge_limit=1000)))
        folder = self.root / 'data/text_corpus'
        folder.mkdir(parents=True)
        (folder / 'corpus.json').write_text(json.dumps(
            dict(sequences=[['selected', 'source']])))
        self.wm = TokenGraphWorldModel()
        self.wm.observe_sequence(['previous', 'graph'])
        self.save()

    def save(self):
        torch.save(dict(epoch=19, wm_state=self.wm.state_dict(),
                        opt_state={'steps': 7}, an_state=torch.arange(3)), self.model)

    def test_corpus_only_both_modes(self):
        for direct in (False, True):
            if direct:
                self.wm.input_mode = 'direct_v1'
                self.wm.enable_shutter()
                self.save()
            result = feed(self.model, ['corpus'], self.root)
            self.assertEqual(result['counts'], {'corpus': 1})
            state = torch.load(self.model, weights_only=False)
            self.assertEqual(state['epoch'], 19)
            self.assertTrue(torch.equal(state['an_state'], torch.arange(3)))
            self.assertEqual(state['opt_state'], {'steps': 7})
            graph = TokenGraphWorldModel()
            graph.load_state_dict(state['wm_state'])
            self.assertEqual(graph.input_mode, self.wm.input_mode)
            self.assertIn('previous', graph.vocab)
            self.assertIn('selected', graph.vocab)
            self.assertNotIn('Monday', graph.vocab)
            if direct:
                self.assertEqual(graph.byte_shutter.counts['bytes'], len('selected source'))

    def test_new_checkpoint_reads_saved_sources(self):
        from scripts import new_checkpoint
        config = self.root / 'dashboard/config.json'
        with patch.object(new_checkpoint, 'ROOT', self.root):
            for direct in (False, True):
                config.write_text(json.dumps(dict(wm_node_limit=33000,
                    wm_feed_sources=dict(corpus=True, sequential=False))))
                state = new_checkpoint.new_state(direct_pack=direct)
                self.assertEqual(state['initial_feed']['counts'], {'corpus': 1})
                self.assertEqual(state['wm_state']['node_limit'], 33000)
                self.assertIn('selected', state['wm_state']['vocab'])
                self.assertNotIn('Monday', state['wm_state']['vocab'])
                self.assertEqual(state['epoch'], 0)
                self.assertFalse(state['opt_state']['state'])
                if direct:
                    self.assertGreater(state['wm_state']['byte_shutter']['bytes'], 0)
            config.write_text(json.dumps(dict(wm_feed_sources=dict(corpus=False, sequential=True))))
            state = new_checkpoint.new_state()
            self.assertIn('Monday', state['wm_state']['vocab'])
            self.assertNotIn('selected', state['wm_state']['vocab'])
            config.write_text(json.dumps(dict(wm_feed_sources=dict(corpus=False))))
            self.assertFalse(new_checkpoint.new_state()['wm_state']['vocab'])

    def test_capacity(self):
        with patch('scripts.feed_world_model.batches', return_value=[
                ('corpus', [[str(i) for i in range(1100)]])]):
            r = feed(self.model, ['corpus'], self.root)
        self.assertEqual((r['nodes'], r['edges']), (1000, 1000))

    def test_failed_feed_preserves_file(self):
        before = self.model.read_bytes()
        for choices in [[], ['web_archive'], ['unknown'], ['web_pages']]:
            with self.assertRaises(ValueError):
                feed(self.model, choices, self.root)
        for lock in ['.trainer.lock', '.auto_train.lock']:
            with exclusive_run(self.root / lock), self.assertRaises(RuntimeError):
                feed(self.model, ['corpus'], self.root)
        with patch('scripts.feed_world_model.torch.save', side_effect=OSError), self.assertRaises(OSError):
            feed(self.model, ['corpus'], self.root)
        self.assertEqual(before, self.model.read_bytes())
