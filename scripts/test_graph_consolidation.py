"""Exercise sleep mechanisms on disposable graphs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import graph_run
from scripts.graph_metrics import graph_records
from src.world_model.consolidation import discover, consolidate
from src.world_model.potential import PotentialGraph, SUBMIT


class Consolidation(TestCase):
    def test_transfer_and_resume(self):
        g = PotentialGraph(seed=5)
        node = g.next_id
        g.promote((65, 0, 66, 'shared_out'), 'sleep_or')
        self.assertEqual(g._match_events([65, 66]), [node])
        g.activate(65)
        self.assertIn(node, g._tick_active)
        g.fire(SUBMIT)
        self.assertIn(SUBMIT, g.rows[node, 1])
        with TemporaryDirectory() as tmp, patch.multiple(
                graph_run, ROOT=Path(tmp), SAVE=Path(tmp)/'copy.gz'):
            graph_run.save(g, {})
            g, _ = graph_run.load()
        self.assertEqual(g.pairs[65, 0, 66], node)
        g.activate(66)
        self.assertIn(node, g._tick_active)
        self.assertIn(SUBMIT, g.memory._pending)
        self.assertEqual(g.stats['actions'], 1)
        g.fire(SUBMIT)
        self.assertGreater(g.stats['or_shared_out_hits'], 0)
        graph_records(g)

    def test_sleep_sampling_and_limits(self):
        g = PotentialGraph(seed=6)
        for i in range(200):
            g.activate(i)
        for i in range(200):
            for j in range(5):
                g.connect(i, 1, j)
                g.rows[i,1][j][2] = 1
        made = discover(g, 20)
        self.assertLessEqual(made, 20)
        for method in ('shared_out', 'shared_in', 'tail', 'random'):
            self.assertGreater(g.stats['or_'+method+'_formed'], 0)
        self.assertEqual(made, g.stats['sleep_or'])
        self.assertEqual(len(g.pairs), len(g.events))
        self.assertEqual(discover(g, 0), 0)
        self.assertLessEqual(len([i for i in g._match_events(range(200))
                                  if len(g.events[i]) == 4]), 2)

    def test_delay_pooling(self):
        g = PotentialGraph()
        for lag, mean in [(1,1), (3,3.5), (5,4), (7,7)]:
            g.rows[65,lag][66] = [4,.8,2,1,0,5,2,.4,1,mean,4]
            g.links += 1
        candidates = {(65,5,66): 4}
        consolidate(g, candidates)
        self.assertFalse(candidates)
        self.assertEqual(g.links, 3)
        self.assertEqual(set(g.rows), {(65,1),(65,3),(65,7)})
        a = g.rows[65,3][66]
        self.assertEqual(a[5:7], [10,4])
        self.assertEqual(a[9:11], [3.75,8.5])
        self.assertEqual(g.stats['timing_merged'], 1)

    def test_adaptive_decay(self):
        g = PotentialGraph(half_life=4)
        g.clock = 100
        g.activate(65)
        m = g.memory
        self.assertEqual(m.rates[m.slot[65]], m.decay)
        g.activation_use[65] = 2
        g.activate(65)
        m.compact(g)
        rate = m.rates[m.slot[65]]
        self.assertGreater(rate, m.decay)
        self.assertLess(rate, m.decay**.25)
        g.activate(66)
        self.assertAlmostEqual(m.activation[m.slot[65]], rate)
        self.assertEqual(g.stats['tail_extended'], 1)
