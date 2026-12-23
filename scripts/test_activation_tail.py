"""Isolated signal checks. No dashboard, corpus or trainer needed."""
from math import sqrt
import unittest
from unittest.mock import patch
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT, BASE


class ActivationTests(unittest.TestCase):
    def graph(self, half_life=16):
        return PotentialGraph(half_life=half_life, exploration=0, spontaneous=0, seed=3)

    def test_offsets_align(self):
        g = self.graph()
        for src,lag in zip(b'ABC',(3,2,1)):
            g.connect(src,lag,ord('E'))
        with patch.object(g,'connect'):
            g.activate(65)
            g.activate(66)
            self.assertNotIn(69,g.memory.slot)
            g.activate(67)
        self.assertAlmostEqual(g.memory.signal[g.memory.slot[69]],1+1/sqrt(2)+1/sqrt(3))
        self.assertEqual(g.select(),69)

    def test_control_and_byte_decay_together(self):
        g = self.graph()
        g.connect(SCAN,1,SUBMIT)
        g.connect(SCAN,1,69)
        with patch.object(g,'connect'):
            g.fire(SCAN)
            for n in range(32):
                g.activate(65)
                if n in (15,31):
                    expected = .5 if n==15 else .25
                    self.assertAlmostEqual(g.memory.activation[g.memory.slot[SCAN]],expected)
                    for dst in (SUBMIT,69):
                        self.assertAlmostEqual(g.memory.signal[g.memory.slot[dst]],expected/2)
                    self.assertNotIn(SUBMIT,g.potentials())
            self.assertEqual(g.select({SUBMIT}),69)
        g.boundary()
        self.assertFalse(g.memory.slot)

    def test_sleep_and_repeated_sources(self):
        g = self.graph()
        for i in range(260):
            g.promote(i.to_bytes(2,'big'),'sleep_chunks')
            g.connect(SCAN,1,BASE+i)
        g.fire(SCAN)
        g.fire(SCAN)
        self.assertAlmostEqual(g.memory.activation[g.memory.slot[SCAN]],1+2**(-1/16))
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
