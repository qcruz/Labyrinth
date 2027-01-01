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
    def test_base_rate_removal_uses_observed_frequency_and_waits(self):
        from scripts.graph_sleep_review import review
        g = PotentialGraph(edge_trim=0)
        for dst in (65, 66, 67, 68):
            g.connect(1, 1, dst)
            g.rows[1, 1][dst].extend([16, 0])
        g.clock = 100
        g.use.update({65: 50, 66: 1, 67: 50, 68: 50})
        g.rows[1, 1][67][4] = 69
        g.rows[1, 1][68][5] = 7
        self.assertEqual(review(g,20,0,1)['losses']['below_chance']['edges'],1)
        g.sleep()
        self.assertEqual(set(g.rows[1,1]), {66,67,68})
        self.assertEqual(g.stats['below_chance_removed'], 1)
        self.assertEqual(g.links, 3)
        self.assertFalse(g.in_edges[65])

    def test_weak_links_and_nodes_rank_before_unproven_competitors(self):
        g = PotentialGraph(edge_trim=20)
        for raw in (b'AA',b'AB',b'AC',b'AD',b'AE'):
            g.promote(raw, 'input_chunks')
        src = g.literal[b'AE']
        for source in (src, 1):
            for dst in range(65,70):
                g.connect(source, 1, dst)
            g.rows[source,1][69].extend([10, 4])
        g.clock = 100
        g.use[69] = 66
        self.assertFalse(g.below_chance(69,g.rows[1,1][69]))
        g.sleep()
        self.assertNotIn(src,g.last)
        self.assertNotIn(69,g.rows[1,1])
        self.assertEqual(g.stats['below_chance_removed'],0)

    def test_unproven_singletons_precede_confirmed_nodes(self):
        g = PotentialGraph()
        for raw in (b'AB', b'CD', b'EF', b'GH', b'IJ'):
            g.promote(raw, 'input_chunks')
            g.use[g.literal[raw]] = 1
        for raw in (b'AB', b'CD', b'EF', b'GH'):
            g.connect(g.literal[raw], 1, 65)
            g.rows[g.literal[raw], 1][65][2] = 1
        g.clock = 32
        g.sleep()
        self.assertNotIn(b'IJ', g.literal)
        self.assertEqual(len(g.literal), 4)

    def test_singleton_sleep_exceptions(self):
        from scripts.graph_sleep_review import review
        g = PotentialGraph(edge_trim=0)
        for src in range(5):
            g.connect(src, 4, 65)
        g.connect(0, 1, 65)
        g.connect(1, 4, 65)
        g.rows[2, 4][65].extend([1, 1])
        g.rows[3, 4][65].extend([0, 0, 0., .1])
        g.rows[4, 4][65][4] = 1
        g.clock = 32
        self.assertEqual(review(g, 5., 0., 1)['losses']['unsupported']['edges'], 1)
        g.sleep()
        self.assertEqual(g.stats['unsupported_removed'], 1)
        self.assertEqual(g.links, 5)
        self.assertNotIn((0, 4), g.in_edges[65])

    def test_sampling_never_blocks_reinforcement(self):
        g = PotentialGraph()
        g.promote(b'AB', 'input_pairs')
        src = g.literal[b'AB']
        g.connect(src, 5, 70)
        with patch.object(g.random, 'random', return_value=.99999):
            for cap in (1, 2):
                g._sources = {src: 1}
                g.clock = 6
                if cap == 1:
                    g._observe_capped(70, [(src, 5)], 1, True)
                else:
                    g._observe_edge(src, 5, 70, sample=True)
                self.assertIsNone(g._observe_edge(src, 5, 71, sample=True))
        self.assertEqual(g.rows[src,5][70][0], 3)

    def test_byte_forecast_is_measured_before_observation(self):
        g = PotentialGraph()
        g.connect(65, 1, 66)
        g.activate(65, external=True, prefix=b'A')
        g.activate(66, external=True, prefix=b'AB')
        self.assertEqual((g.stats['byte_hits'], g.stats['byte_trials']), (1,1))
        self.assertEqual(g.stats['byte_trial_edges'], 1)
        g.activate(67, external=True, prefix=b'ABC')
        self.assertEqual((g.stats['byte_hits'], g.stats['byte_trials']), (1,2))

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

    def test_mature_unused_leaf_first(self):
        from src.world_model.potential import CONTROL_ID
        g = PotentialGraph()
        for i in range(8):
            g.promote(bytes([i, 65]), 'sleep_chunks')
        used, recalled, credit, source, dest, constituent, idle, young = sorted(g.chunks)
        g.use[used] = 1
        g.last_recall[recalled] = (1, CONTROL_ID['scan'])
        g.activation_use[credit] = .1
        g.connect(source, 1, dest)
        g.promote((constituent, 1, 65), 'sleep_events')
        g.clock = 8000
        g.created[young] = g.created[g.next_id-1] = 1
        self.assertEqual(g.retention_order()[1], {idle})
        g.sleep()
        self.assertEqual(g.stats['idle_removed'], 1)
        self.assertNotIn(idle, g.last)
        self.assertIn(recalled, g.last)

    def test_preview_matches_actual_cuts_and_keeps_caps_at_zero_percent(self):
        from scripts.graph_sleep_review import review
        g = PotentialGraph(edge_cap=2, edge_trim=0)
        for i in range(5):
            g.connect(1, 1, i)
            g.rows[1, 1][i].extend([1, 0, 0., .1])
        g.promote(b'XY', 'sleep_chunks')
        g.connect(2, 1, g.next_id-1)
        preview = review(g, 3., 0., 7)
        self.assertEqual(g.links, 6)
        self.assertEqual(preview['losses']['incident']['edges'], 1)
        self.assertEqual(preview['losses']['capacity']['credited'], 3)
        self.assertEqual(preview['losses']['percentage']['edges'], 0)
        g.sleep()
        self.assertEqual(g.links, 2)
        self.assertEqual(g.stats['edges_cap_trimmed'], 3)
        self.assertEqual(g.stats['credited_cap_trimmed'], 3)

    def test_sleep_uses_rates(self):
        # Independent 15% edge trim rounds to one of five links.
        g = PotentialGraph(sleep_trim=20, edge_trim=15)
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

    def test_recall_checkpoint(self):
        from src.world_model.potential import CONTROL_ID
        with TemporaryDirectory() as folder, patch.object(graph_run, 'SAVE', Path(folder)/'g.gz'):
            g = PotentialGraph()
            g.edge_trim = 1.25
            g.fire(CONTROL_ID['boostOldest'], recall=(65,))
            graph_run.save(g, {})
            restored, _ = graph_run.load()
            self.assertEqual(restored.edge_trim, 1.25)
            self.assertEqual(restored.last_recall, g.last_recall)
            self.assertFalse(restored.induced)
            self.assertEqual(restored.use[65], 0)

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


class RetentionProbe(TestCase):
    def test_overlap_preserves_endpoints_and_path_credit(self):
        g = PotentialGraph()
        for raw in (b'23', b'123', b'0123'):
            g.promote(raw, 'input_chunks')
            node = g.literal[raw]
            g.use[node] = 1
            g.connect(node, 1, 42)
        short, middle, long = map(g.literal.get, (b'23', b'123', b'0123'))
        self.assertEqual(g.retention_order()[0], [short, middle, long])
        self.assertEqual(g.retention_order(experiment='redundancy')[0], [middle, short, long])
        g.activation_use[middle] = 1
        self.assertEqual(g.retention_order(experiment='redundancy')[0][-1], middle)

    def test_span_and_trial_grace_are_opt_in(self):
        g = PotentialGraph()
        for raw in (bytes(range(100)), b'23'):
            g.promote(raw, 'input_chunks')
            g.use[g.literal[raw]] = 1
        g.clock = 400
        long, short = g.literal.values()
        self.assertEqual(g.retention_order()[0], [long, short])
        self.assertEqual(g.retention_order(experiment='length')[0], [short, long])
        # Give both nodes the same incident-link youth bonus. Only the
        # shorter span has already had its two forecast opportunities.
        g.connect(long, 1, 42)
        g.connect(short, 1, 42)
        g.rows[short, 1][42].extend([2, 0])
        self.assertEqual(g.retention_order()[0], [long, short])
        self.assertEqual(g.retention_order(experiment='opportunity')[0], [short, long])
        self.assertEqual(g.retention_order(sleeping=False, experiment='combined'),
                         g.retention_order(sleeping=False))
