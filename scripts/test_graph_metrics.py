"""Isolated graph diagnostics with disposable state and local sandbox data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import graph_run
from scripts.graph_metrics import SelectionMetrics
from src.environments.graph_reading import Reader, SandboxReader
from src.world_model.potential import PotentialGraph, SUBMIT, SCAN


class Diagnostics(unittest.TestCase):
    def test_pairing(self):
        g = PotentialGraph(seed=7)
        g.activate(65)
        def scores(graph, blocked, inactive, controls, before):
            before.update({SUBMIT: .9, SCAN: .4})
            return {SUBMIT: 1., SCAN: 1.3}
        with patch.object(g.memory, 'candidates', scores):
            self.assertEqual(g.select(), SCAN)
            self.assertEqual(g.before_noise, SUBMIT)
        for _ in range(5):
            self.assertNotEqual(g.select({SUBMIT}), SUBMIT)
            self.assertNotEqual(g.before_noise, SUBMIT)

    def test_round_counts(self):
        state = {}
        metrics = SelectionMetrics(state, 'training')
        metrics.start('digit')
        metrics.finish([(SCAN, SCAN), (SUBMIT, SUBMIT)], 'passes', False)
        metrics.finish([(SCAN, 65)], 'byte', False)
        metrics.finish([(SCAN, SUBMIT)], 'skip', True)
        metrics.finish([(None, SUBMIT)], 'passes', False)
        row = metrics.data['total']
        self.assertEqual((row['paired'], row['flips']), (4, 2))
        self.assertEqual((row['rounds'], row['success'], row['forced']), (4, 2, 1))
        self.assertEqual((row['same_success'], row['changed_submits'], row['unpaired']), (1, 1, 1))
        for _ in range(20):
            metrics.finish([(65, 65)], 'byte', False)
        self.assertEqual(len(metrics.data['recent']), 12)
        self.assertEqual(SelectionMetrics(state, 'sandbox').data['total'], {})

    def test_resume(self):
        with tempfile.TemporaryDirectory() as root, patch.multiple(
                graph_run, ROOT=Path(root), SAVE=Path(root)/'graph.json.gz'):
            g = PotentialGraph()
            g.activate(65)
            g.connect(65, 1, 66)
            g.activate(65, external=True)
            g.potentials()
            g.activate(66, external=True)
            self.assertGreater(g.rows[65,1][66][7], 0.)
            g.rows[65, 1][66][1] = .12
            m = SelectionMetrics(state := {}, 'training')
            m.start('N')
            m.finish([(SCAN, SUBMIT)], 'passes', False)
            g.threshold_history[SUBMIT] = (5, .45, .03)
            graph_run.save(g, state)
            restored, data = graph_run.load()
            self.assertEqual(restored.rows[65,1][66],g.rows[65,1][66])
            self.assertEqual(restored.memory.support_history(),g.memory.support_history())
            self.assertEqual(tuple(restored.threshold_history[SUBMIT]), (5, .45, .03))
            import gzip
            with gzip.open(graph_run.SAVE, 'rt') as f:
                old = json.load(f)
            del old['score_scale']
            with gzip.open(graph_run.SAVE, 'wt') as f:
                json.dump(old, f)
            migrated, _ = graph_run.load()
            self.assertEqual(migrated.threshold_history, {})
            self.assertEqual(migrated.rows, restored.rows)
            restored.memory.set_half_life(42)
            restored.boundary()
            self.assertEqual(restored.memory._freq_map, g.memory._freq_map)
            self.assertEqual(restored.rows[65, 1][66][1], .12)
            self.assertEqual(data, json.loads(json.dumps(state)))

    def test_sandbox_reader(self):
        env = SandboxReader()
        g = PotentialGraph()
        m = SelectionMetrics({}, 'sandbox')
        reader = Reader(g, env, m)
        home = reader.raw
        self.assertIn(b'output newsxz', home)
        for choice, draft in [(SUBMIT, b''), (SUBMIT, b'newsxz!'), (SUBMIT, b'newsxz')]:
            g.before_noise = choice
            reader.buffer.extend(draft)
            with patch.object(g, 'select', return_value=choice):
                reader.step()
            if draft != b'newsxz':
                self.assertEqual(reader.raw, home)
        self.assertEqual(env.page, 'reading')
        self.assertIn(' '.join(env.env._reading_tokens[:15]).encode(), reader.raw)
        self.assertEqual(m.data['pages']['home']['success'], 1)
        self.assertEqual(m.data['total']['rounds'], 3)
        self.assertEqual(g.stats['external_bytes'], 3*len(home)+len(reader.raw))


class GraphRecords(unittest.TestCase):
    def test_leaders_and_age_bands(self):
        from scripts.graph_metrics import graph_records
        g = PotentialGraph()
        g.use[32] = 30
        g.use[SCAN] = 7
        g.connect(SCAN, 2, SUBMIT)
        g.rows[SCAN, 2][SUBMIT][2] = 8
        for tick, dst in [(9000, 65), (9900, 66), (10000, 67)]:
            g.clock = tick
            g.connect(32, 1, dst)
        g.connect(32, 1, 67)
        snapshot = graph_records(g)
        records = {x['title']: x for x in snapshot['records']}
        self.assertEqual(records['Most activated node']['name'], 'Space')
        self.assertEqual(records['Most activated control']['value'], 7)
        self.assertEqual(records['Strongest edge']['name'], 'scan → submit')
        self.assertEqual(records['Strongest control pair']['value'], 8)
        self.assertEqual(records['Most frequent edge']['value'], 2)
        self.assertEqual(records['Most connected node']['value'], 3)
        self.assertEqual(snapshot['ages'], [1, 1, 1, 1])
        self.assertEqual(snapshot['control_ages'], [0, 0, 0, 1])
        self.assertEqual(snapshot['health']['fire_rate'], 25)
        json.dumps(snapshot)

    def test_empty_graph(self):
        from scripts.graph_metrics import graph_records
        snapshot = graph_records(PotentialGraph())
        self.assertEqual(snapshot['records'], [])
        self.assertEqual(snapshot['ages'], [0]*4)
