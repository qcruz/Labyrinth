"""Occurrence pooling and score bounding on small hand-checkable cases."""
import unittest
from scripts.graph_overlap_probe import distributed, bound


class OverlapTests(unittest.TestCase):
    def test_progressive_overlap(self):
        votes = [({1},3), ({1,2},5), ({1,2,3},9)]
        self.assertEqual(distributed(votes), 9)
        self.assertEqual(distributed(votes + [({4},5)]), 14)

    def test_rare_compound_is_not_diluted(self):
        rare = (set(range(100)), 11)
        self.assertAlmostEqual(distributed([rare]), 11)
        self.assertGreaterEqual(distributed([rare,({1},1)]), 11)

    def test_repeated_tokens_are_distinct_ticks(self):
        self.assertEqual(distributed([({1},5),({2},5)]), 10)
        self.assertEqual(distributed([({1},5)] * 100), 5)

    def test_partial_overlap_and_order(self):
        votes = [({1,2},6), ({2,3},4)]
        self.assertEqual(distributed(votes), 8)
        self.assertEqual(distributed(reversed(votes)), 8)

    def test_bound_preserves_order(self):
        x = [0,1,2,10,100,1000]
        y = list(map(bound,x))
        self.assertEqual(y[0],0)
        self.assertTrue(all(a < b < 1 for a,b in zip(y,y[1:])))
        self.assertEqual(bound(2.), 2/3)

    def test_nested_association_keeps_prior_occurrences(self):
        from unittest.mock import patch
        from src.world_model.potential import PotentialGraph
        from scripts.graph_overlap_probe import Origins
        g = PotentialGraph(half_life=45)
        chunk = g.next_id
        g.promote(b'AB', 'test')
        pair = g.next_id
        g.promote((chunk, 1, 65), 'test')
        nested = g.next_id
        g.promote((pair, 1, 67), 'test')
        origins = Origins(g)
        with patch.object(g, '_match_events', origins.match):
            for byte in b'ABAC':
                g.activate(byte)
        self.assertEqual(origins.ticks[65], {3})
        self.assertEqual(origins.ticks[chunk], {1, 2})
        self.assertEqual(origins.ticks[pair], {1, 2, 3})
        self.assertEqual(origins.ticks[nested], {1, 2, 3, 4})
