"""Isolated graph settings and policy checks. No dashboard process is launched."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dashboard import graph_job
from scripts import graph_run
from src.world_model.activation_tail import alternative_pressure
from src.world_model.novelty import effective_novelty
from src.world_model.potential import PotentialGraph, SCAN


class Sliders(unittest.TestCase):
    def test_usefulness_per_confirmation(self):
        def scores(amount, discovery):
            g = PotentialGraph(discovery_use=amount)
            g.connect(65, 1, SCAN)
            g.rows[65,1][SCAN] = [20,1.,4,1.,0,6,4,discovery,2.]
            g.activate(65)
            return g.memory.utility[SCAN], g.memory.forward[g.memory.slot[SCAN]]
        low, raw = scores(1., .1)
        high, other = scores(1., .9)
        self.assertAlmostEqual(high, (.9*2/7)**.5)
        self.assertGreater(high, low)
        self.assertEqual(raw, other)
        self.assertEqual(scores(0., .9), scores(0., .1))

    def test_pressure_is_bounded_and_falls_with_discovery(self):
        self.assertEqual(alternative_pressure(0.,1.,1.,0.,0.),0.)
        self.assertEqual(alternative_pressure(1.,1.,1.,0.,0.),1.)
        self.assertEqual(alternative_pressure(1.,1.,1.,0.,1.),0.)
        self.assertGreater(alternative_pressure(.5,.8,.9,.1,.2),
                           alternative_pressure(.5,.8,.9,.9,.2))

    def test_reach_changes_upstream_only(self):
        def measure(amount):
            g = PotentialGraph(novelty_reach=amount)
            g.connect(65,1,66)
            g.connect(66,1,67)
            return effective_novelty(g)
        a,b = measure(0.),measure(1.)
        self.assertGreater(b[65],a[65])
        self.assertEqual(b[67],a[67])
        self.assertLessEqual(max(b.values()),1.)

    def test_validation(self):
        for name in ('discovery_use','loop_pressure','novelty_reach'):
            for value in (-1, 1.1, float('nan'), True):
                with self.assertRaises(ValueError):
                    graph_job.graph_settings({name:value}, {})

    def test_checkpoint_owns_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.multiple(graph_run, ROOT=root, SAVE=root/'graph.json.gz',
                                STATUS=root/'status.json', STOP=root/'stop'), \
                 patch.multiple(graph_job, ROOT=root, process=None), \
                 patch.object(graph_job.subprocess,'Popen') as launch:
                g=PotentialGraph(limit=8888,edge_cap=100,control_cap=222,sleep_every=700,
                                 discovery_use=.25,loop_pressure=.35,novelty_reach=.7)
                graph_run.save(g, dict(stage='control',curriculum_version=3))
                original=graph_run.checkpoint_settings(g)
                graph_job.handle(dict(action='save_config',limit=5555,sleep_every=300,loop_pressure=.9))
                info=graph_job.status()
                self.assertEqual(info['checkpoint_settings'], original)
                self.assertEqual(info['settings']['loop_pressure'],.9)
                graph_job.handle(dict(action='resume',stage='control',mode='training',actions=2))
                cfg=json.loads(launch.call_args.args[0][-1])
                self.assertEqual({k:cfg[k] for k in original},original)
                restored,_=graph_run.load()
                self.assertEqual(graph_run.checkpoint_settings(restored),original)
