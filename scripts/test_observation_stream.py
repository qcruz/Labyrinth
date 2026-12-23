import unittest
from unittest.mock import Mock, patch
from copy import deepcopy
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching
from src.world_model.observation_stream import present_text, prediction_view, activate_text
from scripts.train_focused import build_an
from src.environments.text_production import TextProductionEnv


class Streams(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.w.input_mode = 'encoded_v1'
        self.w.stream_rounds = self.w.round_tests = self.w.sparse_reward = True
        self.w.enable_shutter()
        self.a = build_an(self.w)
        self.t = ByteTests(structured=True)

    def test_same_page_and_prompt(self):
        other = deepcopy(self.w)
        pages = ByteTests(structured=True)
        pages.remaining = 7
        with patch('scripts.self_test_round.run_round', return_value=1) as run:
            with watching(self.t, self.a, 'training'), patch.object(self.t.stop_rng, 'randrange', return_value=7):
                present_text(self.w, ['Welcome', 'to', 'the', 'sandbox'], question=True)
            with watching(pages, self.a, 'sandbox'):
                present_text(other, 'Welcome to the sandbox')
            self.assertEqual([call.args[3:5] for call in run.call_args_list], [(b'Welcome', 32)]*2)
        self.assertEqual(self.w._ctx_activation, other._ctx_activation)
        self.assertEqual(self.w.vocab, other.vocab)
        self.assertEqual(self.w._edges, other._edges)
        self.assertEqual(self.t.stops['random']['space_hits'], 1)
        self.assertEqual(pages.stops['sandbox']['space_hits'], 1)

    def test_real_submission(self):
        env = TextProductionEnv(max_rounds=1)
        env.set_tools(self.w, an=self.a)
        env._db = Mock()
        env._db.sample_question.return_value = dict(context_tokens=['red','car'], answer='café', id='test')
        with watching(self.t, self.a, 'training'), patch('scripts.self_test_round.run_round', return_value=0) as run:
            env.reset()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(self.w.byte_shutter.counts['bytes'], 7)
            env.step(env.options.index('«submit»'))
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[3:5], (b'red car caf\xc3', 0xa9))
            self.assertEqual(env.total_count, 1)
        self.assertEqual(self.w.byte_shutter.counts['bytes'], 13)
        self.assertGreaterEqual(self.w._edges[self.w.vocab['r'], self.w.vocab[' ']][7], 1)
        restored = ByteTests(self.t.state_dict())
        self.assertEqual(restored.stops, self.t.stops)
        self.assertEqual(restored.stop_rng.random(), self.t.stop_rng.random())

    def test_artifact_and_private_view(self):
        with watching(self.t, self.a, 'training'), patch('scripts.self_test_round.run_round', return_value=0) as run:
            present_text(self.w, 'draw', question=True, final_prompt=True)
            self.assertEqual(run.call_args.args[3:5], (b'dra', ord('w')))
            self.assertEqual(run.call_count, 2)
        before = deepcopy(self.w._edges)
        view = prediction_view(self.w)
        activate_text(view, b'draw unseen')
        view.observe_sequence(['draw','unseen'])
        self.assertNotIn('unseen', self.w.vocab)
        self.assertEqual(before, self.w._edges)
