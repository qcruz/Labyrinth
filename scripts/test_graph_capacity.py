"""Capacity and adaptive byte segmentation tests on disposable graphs."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from dashboard import serve
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_graph import ByteGraph
from src.world_model.capacity import trim, validate_limit


class Capacity(unittest.TestCase):
    def test_limits(self):
        for n in (True, -1, 2, 500001, "1000", 1000.5):
            with self.assertRaises(ValueError):
                validate_limit(n)
        for n in (0, 1000, 500000):
            self.assertEqual(validate_limit(n), n)

    def test_compaction(self):
        wm = TokenGraphWorldModel()
        wm.register_prompt_tokens(['cold','«submit»'] + [str(i) for i in range(16)])
        wm.observe_sequence(['hot','pair'])
        key = wm.vocab['hot'], wm.vocab['pair']
        wm._edges[key][5] = 0.375
        wm._split_edges[key] = [wm._edges[key][:]]
        wm._edges[key[::-1]] = wm._edges[key[::-1]][:4]
        wm._compound_tokens.add('cold')
        wm._ctx_activation[key[0]] = 1
        trim(wm, 25)
        self.assertEqual(len(wm.vocab), 20)
        # Include enough weak edges to allow pruning a pair.
        for i in range(2, 16, 2):
            wm._edges[i,i+1] = [0.1, 1, 1, 0]
            wm._edges[i+1,i] = [0.1, 1, 1, 0]
        stats = wm.sleepstate(False, True, False, False, forget_chance=0, node_limit=20, edge_limit=17)
        self.assertEqual(stats['capacity_nodes_removed'], 1)
        self.assertEqual(stats['capacity_edges_removed'], 2)
        self.assertEqual(wm.next_id, 19)
        self.assertFalse(wm._ctx_activation)
        self.assertNotIn('cold', wm._compound_tokens)
        self.assertIn('«submit»', wm.vocab)
        self.assertEqual(set(wm.vocab.values()), set(range(19)))
        copy = TokenGraphWorldModel()
        copy.load_state_dict(wm.state_dict())
        a, b = copy.vocab['hot'], copy.vocab['pair']
        self.assertEqual(copy._split_edges[a,b][0][5], 0.375)
        self.assertEqual(copy._edges[a,b][5], 0.375)
        self.assertEqual(copy._token_pos_sequences[a,0], {1})
        self.assertIn(b, copy._neighbors[a])
        copy.observe_sequence(['hot','new'])
        self.assertEqual(copy.vocab['new'], 19)

    def test_slider_config(self):
        with tempfile.TemporaryDirectory() as root, patch.object(serve, 'ROOT', root):
            directory = Path(root)/'dashboard'
            directory.mkdir()
            (directory/'config.json').write_text('{"sleepstate_enabled":true}')
            handler = object.__new__(serve.DashboardHandler)
            handler.path = '/an-config'
            replies = []
            handler._json_response = replies.append
            for n in (25000, -1):
                body = json.dumps(dict(wm_node_limit=n)).encode()
                handler.headers = {"Content-Length": str(len(body))}
                handler.rfile = io.BytesIO(body)
                handler.do_POST()
                self.assertEqual(replies[-1]['ok'], n == 25000)
            self.assertEqual(handler._read_config(), dict(sleepstate_enabled=True, wm_node_limit=25000))

    def test_manual(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'model.pt'
            wm = TokenGraphWorldModel()
            wm.register_prompt_tokens([str(i) for i in range(1100)])
            torch.save(dict(wm_state=wm.state_dict()), path)
            (Path(root)/'config.json').write_text(json.dumps(dict(wm_node_limit=1000)))
            with patch.object(serve, 'DASHBOARD_DIR', root), patch.object(serve, '_find_checkpoint', return_value=path):
                result = serve._sleep_checkpoint()
            self.assertTrue(result['ok'], result)
            self.assertEqual(result['after_nodes'], 950)
            self.assertEqual(torch.load(path, weights_only=False)['wm_state']['next_id'], 950)

    def test_bytes(self):
        wm = ByteGraph()
        frame = b'abcde' * 16
        for _ in range(3):
            wm.ingest(frame)
            wm.consolidate_bytes()
        self.assertNotIn(b'ba', wm.vocab)
        self.assertTrue(any(len(c)>2 for c in wm.vocab))
        self.assertLess(len(list(wm.shutter(frame))), len(frame))
        self.assertFalse(wm._token_sequences)
        other = ByteGraph()
        other.load_state_dict(wm.state_dict())
        self.assertEqual(list(other.shutter(frame)), list(wm.shutter(frame)))
        other.consolidate_bytes(limit=256)
        self.assertEqual(len(other.vocab), 256)
        raw = frame + bytes(range(256))
        self.assertEqual(b''.join(other.shutter(raw)), raw)


class Inactivity(unittest.TestCase):
    def test_large_recent_graph_continues_past_25000(self):
        wm = TokenGraphWorldModel()
        wm.register_prompt_tokens([str(i) for i in range(25001)])
        wm._node_frequency[:] = [1] * 25001
        wm._node_recency[:] = [1.] * 25001
        for i in range(25001):
            for j in range(1, 6):
                wm._edges[i, (i+j)%25001] = [.01, 1, 1, 1.]
        stats = wm.sleepstate(False, True, False, False, forget_chance=1)
        self.assertEqual(stats["edges_removed"], 0)
        self.assertEqual(len(wm._edges), 125005)
        wm.register_prompt_tokens(["next"])
        self.assertEqual(len(wm.vocab), 25002)

    def test_only_stale_weak_links_and_inactive_rare_orphans(self):
        wm = TokenGraphWorldModel()
        wm.register_prompt_tokens(["cold","hot","frequent","active","fresh","anchor","parallel"])
        wm.register_control_tokens(["«submit»"])
        wm.enable_shutter()
        wm._node_frequency[:] = [1] * wm.next_id
        wm._node_recency[:] = [.01] * wm.next_id
        wm._node_frequency[2] = 3
        wm._node_recency[1] = 1
        wm._ctx_activation[3] = 1
        wm._node_recency[4] = wm._node_frequency[4] = 0
        wm._edges[0,5] = [.01,1,1,.01]
        wm._edges[1,5] = [.01,1,1,.01,1,0,1]
        wm._edges[5,6] = [.01,1,1,.01]
        wm._split_edges[5,6] = [[.01,1,1,1.]]
        wm._edges[6,5] = [.01,1,3,.01]
        before = set(wm.vocab)
        stats = wm.sleepstate(False, True, False, False, forget_chance=1)
        self.assertEqual(before-set(wm.vocab), {"cold"})
        self.assertEqual(stats["edges_removed"], 1)
        self.assertEqual(wm.next_id, len(wm.vocab))
        self.assertIn((wm.vocab["anchor"], wm.vocab["parallel"]), wm._split_edges)
        self.assertIn(wm.vocab["hot"], wm._neighbors[wm.vocab["anchor"]])


class FixedGraph(unittest.TestCase):
    def test_live_limits_and_reload(self):
        wm = TokenGraphWorldModel()
        wm.node_limit, wm.edge_limit = 4, 4
        wm.observe_sequence(['a', 'b'])
        wm._try_split_edge((0, 1), 1., 1, .5)
        wm.observe_sequence(list('abcdefgh'))
        self.assertEqual(len(wm.vocab), 4)
        self.assertEqual(len(wm._edges) + wm.split_count, 4)
        other = TokenGraphWorldModel()
        other.load_state_dict(wm.state_dict())
        count = other._edges[0,1][2]
        other.observe_sequence(list('abcdef'))
        self.assertGreater(other._edges[0,1][2], count)
        self.assertEqual(len(other.vocab), 4)
        self.assertEqual(len(other._edges) + other.split_count, 4)

    def test_pressure(self):
        from src.world_model.capacity import target, budgets
        self.assertEqual([target(n,1000) for n in (800,900,1000,1100)], [800,877,950,950])
        self.assertEqual(budgets({}), (15000,1200000))
        for value in (True, -1, 999, 2.4, '1000'):
            with self.assertRaises(ValueError):
                budgets(dict(wm_edge_limit=value))

    def test_independent_links_and_packed_utility(self):
        from src.world_model.direct_pack import context
        wm = TokenGraphWorldModel()
        for i in range(10):
            wm.observe_sequence([str(i), 'x'+str(i)])
        wm._ctx_activation = {0:1., 1:1.}
        context(wm)
        wm.sleepstate(False, True, False, False, 1., edge_limit=20)
        self.assertEqual(len(wm.vocab), 20)
        self.assertEqual(len(wm._edges), 18)
        self.assertIn((0,1), wm._edges)
        self.assertIn((1,0), wm._edges)
        self.assertEqual(wm.pack_nodes[0], .5)

    def test_full_shutter(self):
        wm = TokenGraphWorldModel()
        wm.enable_shutter()
        wm.node_limit, wm.edge_limit = 256, 2
        wm.byte_shutter.learn(wm, b'abcd'*20)
        wm.sleepstate(forget_chance=1.)
        self.assertTrue(wm.byte_shutter.alphabet.issubset(wm.vocab))
        self.assertLessEqual(len(wm._edges) + wm.split_count, 2)

    def test_sweep_runs_at_every_pressure(self):
        for limit in (0, 100, 22, 20):
            wm = TokenGraphWorldModel()
            wm.register_prompt_tokens([str(i) for i in range(20)])
            wm._edges[1,2] = [.01, 1, 1, .01]
            stats = wm.sleepstate(False, True, False, False, 1., node_limit=limit)
            self.assertEqual(stats['n_passes'], 1)
            self.assertEqual(stats['edges_removed'], 1)
            self.assertFalse(wm._edges)

    def test_exposure_remaps_and_decays(self):
        from src.world_model.direct_pack import context
        wm = TokenGraphWorldModel()
        wm.register_prompt_tokens([str(i) for i in range(20)])
        wm._ctx_activation = {1:1.}
        context(wm)
        wm.sleepstate(False, True, False, False, 1., node_limit=20)
        self.assertNotIn('0', wm.vocab)
        self.assertEqual(wm.pack_nodes, {wm.vocab['1']: .5})
        new = TokenGraphWorldModel()
        new.load_state_dict(wm.state_dict())
        self.assertEqual(new.pack_nodes, wm.pack_nodes)
        new.sleepstate(False, True, False, False, 1., node_limit=0)
        self.assertFalse(new.pack_nodes)

    def test_shared_parameters(self):
        from scripts.architecture_trial import networks
        wm = TokenGraphWorldModel()
        wm.input_mode = 'direct_v1'
        actor, scorer = networks(wm, 'shared64x1')
        self.assertIs(actor.transformer, scorer.transformer)
        self.assertIsNot(actor.policy_head, scorer.policy_head)
        self.assertEqual(actor.d_model, 64)
        self.assertEqual(len(actor.transformer.layers), 1)
