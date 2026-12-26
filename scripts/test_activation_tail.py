"""Isolated timing and decay checks for graph actions."""
import unittest
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT, BASE


class ActivationTests(unittest.TestCase):
    def graph(self, half_life=16):
        return PotentialGraph(half_life=half_life, exploration=0, spontaneous=0, seed=3)

    def test_offsets_align(self):
        g = self.graph()
        for src, lag in zip(b'ABC', (3, 2, 1)):
            g.connect(src, lag, ord('E'))
        for byte in b'AB':
            g.activate(byte)
            self.assertNotIn(69, g.memory._pending)
        g.activate(67)
        self.assertEqual({(src, lag) for src, lag, _ in g.memory._pending[69]},
                         {(65, 3), (66, 2), (67, 1)})
        g.activate(69)
        for src, lag in zip(b'ABC', (3, 2, 1)):
            self.assertEqual(g.rows[src, lag][69][2], 1)

    def test_control_and_byte_decay_together(self):
        g = self.graph()
        g.activate(65)
        g.fire(SCAN)
        for n in range(32):
            g.activate(66)
            if n in (15, 31):
                for node, age in [(65, n+2), (SCAN, n+1)]:
                    self.assertAlmostEqual(g.memory.activation[g.memory.slot[node]], 2**(-age/16))
        g.boundary()
        self.assertFalse(g.memory.slot)

    def test_control_predicts_next_control(self):
        g = self.graph()
        g.fire(SCAN)
        g.fire(SUBMIT)
        g.boundary()
        g.fire(SCAN)
        self.assertGreater(g.memory.forward[g.memory.slot[SUBMIT]], 0)
        g.fire(SUBMIT)
        self.assertEqual(g.rows[SCAN, 1][SUBMIT][2], 1)

    def test_sleep_and_repeated_sources(self):
        g = self.graph()
        for i in range(260):
            g.promote(i.to_bytes(2,'big'),'sleep_chunks')
            g.connect(SCAN,1,BASE+i)
        g.fire(SCAN)
        g.fire(SCAN)
        self.assertEqual(g.memory.activation[g.memory.slot[SCAN]], 1)
        self.assertGreater(g.memory.fire_freq[g.memory.slot[SCAN]], 1)
        g.sleep()
        self.assertNotIn(BASE,g.memory.slot)
        self.assertIn(SCAN,g.memory.slot)
        self.assertTrue(set(g.memory.slot)<=set(g.last))

    def test_zero_is_old_path(self):
        g=self.graph(0)
        g.connect(SCAN,1,69)
        g.fire(SCAN)
        self.assertEqual(g.select(),69)
        self.assertFalse(g.memory.slot)
