"""Disposable graph tests for observational compound nodes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import graph_run
from scripts.graph_metrics import graph_records
from src.world_model.potential import (PotentialGraph, SCAN, SUBMIT, CLEAR, STAGED_EMPTY,
    ACTIVE_CONTROLS, INACTIVE_CONTROLS, _TRIALS, _HITS, _EC, edge_usefulness)


def promote(g, key):
    node = g.next_id
    g.promote(key, 'test')
    return node


class Associations(unittest.TestCase):
    def test_hierarchy_supports_control_without_executing_it(self):
        g = PotentialGraph()
        chunk = promote(g, b'AB')
        event = promote(g, (SCAN, 1, chunk))
        outer = promote(g, (65, 1, event))
        sibling = promote(g, (65, 1, STAGED_EMPTY))
        g.connect(outer, 1, SUBMIT)
        g.fire(SCAN)
        g.activate(65)
        g.activate(66, state=(STAGED_EMPTY,))
        self.assertTrue({event, outer, sibling} <= set(g._tick_active))
        self.assertEqual(g.stats['actions'], 1)
        self.assertEqual(g.stats['submit'], 0)
        self.assertGreater(g.memory.forward[g.memory.slot[SUBMIT]], 0.)
        before = {}
        g.memory.candidates(g, (), INACTIVE_CONTROLS, ACTIVE_CONTROLS, before)
        self.assertGreater(before[SUBMIT], before[CLEAR])
        self.assertTrue(set(before).isdisjoint({chunk, event, outer, sibling}))
        g.fire(SUBMIT)
        self.assertEqual(g.rows[outer, 1][SUBMIT][_EC], 1)
        groups = graph_records(g)['groups']
        self.assertEqual(groups['Associations']['control_hits'], 1)

    def test_coactivation_does_not_replay_actions(self):
        g = PotentialGraph()
        node = promote(g, (SCAN, 1, CLEAR))
        g.fire(SCAN)
        g.fire(CLEAR)
        self.assertIn(node, g._tick_active)
        self.assertEqual(g.stats['actions'], 2)
        self.assertEqual((g.stats['scan'],g.stats['clear']), (1,1))

    def test_retire_constituent_independently_and_reload(self):
        g = PotentialGraph()
        child = promote(g, b'AB')
        parent = promote(g, (child, 1, CLEAR))
        outer = promote(g, (SCAN, 1, parent))
        g.use[parent] = g.use[outer] = 40
        g.sleep()
        self.assertNotIn(child, g.last)
        self.assertEqual(g.broken_events, {parent, outer})
        self.assertEqual(graph_records(g)['dormant'], 2)
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                graph_run, ROOT=Path(tmp), SAVE=Path(tmp)/'copy.gz'):
            graph_run.save(g, {})
            restored, _ = graph_run.load()
        self.assertEqual(restored.broken_events, {parent, outer})
        self.assertNotEqual(promote(restored, b'AB'), child)
        restored.activate(65)
        restored.activate(66)
        restored.fire(CLEAR)
        self.assertNotIn(parent, restored._tick_active)
        restored.sleep()
        self.assertEqual(len(restored.broken_events), 2)
        restored.sleep()
        self.assertLess(len(restored.broken_events), 2)

    def test_edge_reliability_and_node_ranking(self):
        g = PotentialGraph()
        good, poor = promote(g, b'AB'), promote(g, b'CD')
        for node, hits in [(good,9),(poor,1)]:
            g.use[node] = 20
            g.connect(node, 1, SUBMIT)
            g.rows[node,1][SUBMIT].extend([10,hits])
        self.assertGreater(edge_usefulness(g.rows[good,1][SUBMIT],1,0),
                           edge_usefulness(g.rows[poor,1][SUBMIT],1,0))
        g.sleep()
        self.assertIn(good, g.chunks)
        self.assertIn(SUBMIT, g.rows[good, 1])
        self.assertNotIn(poor, g.chunks)

    def test_misses_and_delayed_literal_confirmation(self):
        g = PotentialGraph()
        chunk = promote(g, b'AB')
        g.connect(SCAN, 1, chunk)
        g.connect(SCAN, 1, CLEAR)
        g.fire(SCAN)
        g.activate(65)
        miss = g.rows[SCAN,1][CLEAR]
        self.assertEqual((miss[_TRIALS],miss[_HITS]),(1,0))
        g.activate(66)
        hit = g.rows[SCAN,1][chunk]
        self.assertEqual((hit[_TRIALS],hit[_HITS]),(1,1))
