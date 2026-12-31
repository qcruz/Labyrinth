"""Small synthetic graphs only. No live checkpoint, corpus or sandbox."""
import unittest
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT
from src.world_model.novelty import reachable_novelty, HOPS, LAG_TICKS
from math import exp


class NoveltyTests(unittest.TestCase):
    def setUp(self):
        self.g = PotentialGraph(half_life=16, seed=3)

    def test_novel_destination_then_familiarity_reverses_choice(self):
        g = self.g
        for control, middle, end in [(SCAN, 65, 66), (SUBMIT, 67, 68)]:
            g.connect(90, 1, control)
            g.connect(control, 1, middle)
            g.connect(middle, 1, end)
        g.use[68] = 100
        g.activate(90)
        scores = g.potentials()
        self.assertGreater(scores[SCAN], scores[SUBMIT])
        g.use[66], g.use[68] = 1000, 1
        g.activate(90)
        scores = g.potentials()
        self.assertGreater(scores[SUBMIT], scores[SCAN])

    def test_sparse_sweeps_match_numpy_with_multiple_lags(self):
        from unittest.mock import patch
        from src.world_model.novelty import NoveltyPaths
        g = self.g
        for lag in (1,2,3,7):
            g.connect(SCAN,lag,65)
        g.connect(65,1,SCAN)
        g.connect(65,1,SUBMIT)
        baseline = NoveltyPaths(g)
        with patch('src.world_model.novelty.SPARSE_MIN_EDGES',1):
            compressed = NoveltyPaths(g)
        if compressed.linear is None:
            self.skipTest('SciPy not installed')
        for tick in (1,40):
            g.clock = tick
            g.use[65] = tick
            baseline.update(g)
            compressed.update(g)
            for node, value in baseline.effective.items():
                self.assertAlmostEqual(value, compressed.effective[node], places=12)

    def test_single_edge_penalty(self):
        g = self.g
        g.connect(SCAN, 1, 65)
        g.connect(SUBMIT, 101, 65)
        values = reachable_novelty(g)
        self.assertAlmostEqual(values[SUBMIT]/values[SCAN], exp(-100/LAG_TICKS))

    def test_directed_paths_and_compound_nodes(self):
        g = self.g
        mid = g.next_id
        g.promote(b'AB', 'test')
        g.connect(SCAN, 1, mid)
        g.connect(mid, 1, 67)
        g.connect(SUBMIT, 1, 68)
        values = reachable_novelty(g)
        self.assertGreater(values[SCAN], values[SUBMIT])
        self.assertEqual(values[67], 0)
        self.assertEqual(values[68], 0)

    def test_new_and_old_at_identical_recency(self):
        g = self.g
        g.clock = 1000
        for i in [65, 66]:
            g.use[i] = 1 if i == 65 else 999
            g.last[i] = g.clock
        g.connect(SCAN, 1, 65)
        g.connect(SUBMIT, 1, 66)
        values = reachable_novelty(g)
        self.assertGreater(values[SCAN], values[SUBMIT])
        g.clock += 64
        self.assertGreater(reachable_novelty(g)[SUBMIT], values[SUBMIT])

    def test_uncertainty_shrinks_with_forecast_trials(self):
        g = self.g
        for n in (65, 66):
            g.connect(n, 1, 67)
        g.rows[66, 1][67].extend([100, 50])
        reachable_novelty(g)
        p = g.novelty_paths
        self.assertGreater(p.local[p.index[65]], p.local[p.index[66]])

    def test_cyclic_graph_is_bounded_and_horizon_is_finite(self):
        g = self.g
        for n in range(HOPS + 1):
            g.connect(n, 1, n+1)
        g.connect(100, 1, 101)
        g.connect(101, 1, 100)
        first = reachable_novelty(g)
        self.assertTrue(all(0 <= x <= 1 for x in first.values()))
        g.use[HOPS+1] = 10000
        g.clock += 1
        second = reachable_novelty(g)
        self.assertEqual(first[0], second[0])
        self.assertGreater(first[1], second[1])

    def test_local_bonus_for_live_literals_and_associations(self):
        from src.world_model.potential import WRITE_SEQUENCE
        g = self.g
        for item in (b'AB', b'CD', (65, 1, 67)):
            g.promote(item, 'test')
        old, new, event = range(g.next_id-3, g.next_id)
        g.use[old] = 1000
        g.clock = 100000  # frequent history, modest per-tick baseline
        for n in (old, new, event):
            g.connect(90, 1, n)
        g.activate(90)
        scores = g.potentials()
        self.assertEqual(g.novelty_paths.reachable[new], 0.)
        self.assertEqual(g.novelty_paths.effective[new], .5)
        self.assertGreater(scores[new], scores[old])
        self.assertEqual(scores[new], scores[event])
        self.assertEqual(g.write_candidate(WRITE_SEQUENCE, b''), b'CD')
        self.assertNotIn(g.select(), (old, new, event))
        self.assertEqual(scores[SCAN], 0.)

    def test_rare_path_preserved_under_high_fanout(self):
        from unittest.mock import patch
        from src.world_model.novelty import NoveltyPaths
        g = self.g
        for n in range(100):
            g.connect(SCAN, 1, n)
            if n:
                g.use[n] = 10000
        with patch('src.world_model.novelty.CUBIC_SHARE', 0.):
            baseline = NoveltyPaths(g)
            baseline.update(g)
        mixed = reachable_novelty(g)
        self.assertGreater(mixed[SCAN], baseline.reachable[SCAN])
        self.assertLess(mixed[SCAN], 1.)
        self.assertTrue(all(0 <= x <= 1 for x in g.novelty_paths.effective.values()))

    def test_promoted_node_gets_local_score_before_edge_refresh(self):
        from src.world_model.novelty import effective_novelty
        g = self.g
        effective_novelty(g)
        cached = g.novelty_paths
        cached.edge_interval = 256
        node = g.next_id
        g.promote(b'AB', 'test')
        self.assertEqual(effective_novelty(g)[node], .5)
        g.activate(node)
        self.assertLess(effective_novelty(g)[node], .5)
        self.assertIs(g.novelty_paths, cached)

    def test_empty_graph_has_local_but_no_downstream_novelty(self):
        from src.world_model.novelty import effective_novelty
        self.assertEqual(effective_novelty(self.g)[SCAN], .5)
        self.assertEqual(reachable_novelty(self.g)[SCAN], 0.)

    def test_sleep_invalidates_routes(self):
        g = self.g
        g.connect(SUBMIT, 1, 66)
        reachable_novelty(g)
        g.sleep()
        self.assertIsNone(g.novelty_paths)
        self.assertGreater(reachable_novelty(g)[SUBMIT], 0.)

    def test_measurements_are_paired_and_page_specific(self):
        from scripts.graph_metrics import SelectionMetrics
        tracker = SelectionMetrics({}, 'training')
        tracker.discovery('write', SCAN, .25, 3)
        tracker.discovery('submit', SCAN, .5, 0)
        total = tracker.data['total']['controls']['scan']
        self.assertEqual(total, dict(samples=2, reach_sum=.75, external_nodes=3))
        self.assertEqual(tracker.data['pages']['write']['controls']['scan']['samples'], 1)
