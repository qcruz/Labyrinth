"""Disposable retention and checkpoint compatibility checks."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import graph_run
from src.world_model.potential import PotentialGraph, edge_usefulness, LEGACY_AGE, sleep_priority


class Retention(TestCase):
    def test_stale_reverse_entries_repaired_before_either_ranking_path(self):
        for size in (3, 16):
            g = PotentialGraph(edge_cap=2)
            for src in range(size):
                g._observe_edge(src, 1, 80)
            g._observe_edge(90, 1, 81)
            g.in_edges[80].update({(90, 1), (91, 1)})
            g.in_count[80] += 2
            g.read_pairs.add((90, 1, 80))
            g.trim_incoming(80)
            self.assertEqual(g.stats['incoming_repairs'], 1)
            self.assertEqual(g.in_edges[80], {(0, 1), (1, 1)})
            self.assertEqual(g.in_count[80], 2)
            self.assertEqual(g.links, 3)
            self.assertIn(81, g.rows[90, 1])
            self.assertNotIn((91, 1), g.rows)
            self.assertNotIn((90, 1, 80), g.read_pairs)

    def test_large_batch_matches_full_ranking_with_ties(self):
        for cap in (1,32,62):
            g = PotentialGraph(edge_cap=cap)
            for src in range(64):
                g._observe_edge(src,1+src%7,80)
            expected = sorted(g.in_edges[80],key=lambda k: (
                edge_usefulness(g.rows[k][80],k[1],g.clock),-k[1],-k[0]))[-cap:]
            g.trim_incoming(80)
            self.assertEqual(g.in_edges[80],set(expected))
            self.assertEqual(g.links,cap)

    def test_batch_is_order_independent(self):
        for order in ([1, 2, 3, 4], [4, 3, 2, 1]):
            g = PotentialGraph(edge_cap=2)
            g.clock = 10
            g._sources = {i: 10-i for i in order}
            g.activate(65, external=True)
            self.assertEqual(g.in_edges[65], {(1, 2), (2, 3)})
            self.assertEqual(g.read_pairs, {(1, 2, 65), (2, 3, 65)})
            self.assertEqual(g.links, 2)
            self.assertEqual(g.stats['edge_rejected'], 2)
            self.assertEqual(len(g.rows), 2)

    def test_existing_edge_reinforced_before_competition(self):
        g = PotentialGraph(edge_cap=1)
        g.connect(1, 2, 65)
        g.clock = 1
        g._sources = {2: 1, 1: 0}
        g.activate(65)
        self.assertEqual(g.in_edges[65], {(1, 2)})
        self.assertEqual(g.rows[1, 2][65][0], 2)
        self.assertEqual(g.rows[1, 2][65][4], 0)

    def test_new_evidence_can_displace_old(self):
        g = PotentialGraph(edge_cap=1)
        for _ in range(3):
            g.connect(1, 1, 65)
        g.clock = 2000
        g.connect(2, 1, 65)
        self.assertEqual(g.in_edges[65], {(2, 1)})
        self.assertEqual(g.stats['edge_displaced'], 1)
        edge = g.rows[2, 1][65]
        self.assertEqual(edge_usefulness(edge, 1, 2000), 2*edge_usefulness(edge, 4, 2000))

    def test_development_credit_fades_in_graph_ticks(self):
        self.assertAlmostEqual(sleep_priority(0., 0), .05)
        self.assertAlmostEqual(sleep_priority(.2, 8000), .22)
        self.assertAlmostEqual(sleep_priority(0., 16000), .0125)
        self.assertEqual(sleep_priority(1., 0), 1.)

    def test_sleep_uses_rates(self):
        # 20% node trim gives 15% edge trim, rounding to one of five links.
        g = PotentialGraph(sleep_trim=20)
        g.promote(b'old', 'sleep_chunks')
        old = g.next_id-1
        g.use[old] = 4
        for _ in range(3):
            g.connect(65, 1, 66)
        g.clock = 2000
        g.promote(b'new', 'sleep_chunks')
        new = g.next_id-1
        g.use[new] = 1
        for dst in range(67, 71):
            g.connect(65, 1, dst)
        g.sleep()
        self.assertNotIn(old, g.last)
        self.assertNotIn(old, g.created)
        self.assertIn(new, g.last)
        self.assertEqual(set(g.rows[65, 1]), {67, 68, 69, 70})
        self.assertEqual(g.links, 4)
        self.assertEqual(g.in_count[67], 1)

    def test_legacy_dates_migrate_once(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'graph.json.gz'
            with patch.multiple(graph_run, ROOT=root, SAVE=path):
                g = PotentialGraph()
                g.clock = 9000
                g.promote(b'ab', 'input_pairs')
                node = g.next_id-1
                g.connect(65, 1, node)
                graph_run.save(g, {})
                with gzip.open(path, 'rt') as f:
                    data = json.load(f)
                del data['created']
                data['rows'][0][2][0][1].pop()
                with gzip.open(path, 'wt') as f:
                    json.dump(data, f)
                g, _ = graph_run.load()
                g.clock += 20
                g.connect(65, 1, node)
                graph_run.save(g, {})
                g, _ = graph_run.load()
                self.assertEqual(g.created[node], 9000-LEGACY_AGE)
                self.assertEqual(g.rows[65, 1][node][4], 9000-LEGACY_AGE)
