"""Isolated worker tests. Never open the live sandbox or checkpoint."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dashboard import graph_job
from scripts.graph_stages import CONTROL_STAGES
from scripts import graph_run as worker, graph_schedule


class Stub:
    page='control'
    def read(self):
        return b'T'
    def skip(self):
        pass
    def move(self,*args):
        return None


class WorkerTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.cfg=dict(mode='training',limit=512,edge_cap=64,spontaneous=.15,exploration=.5,
                      stage='control',fresh=True,actions=2001)
        for mock in (patch.object(graph_job,'ROOT',self.root),
                     patch.multiple(worker,ROOT=self.root,SAVE=self.root/'graph.json.gz',
                                    STOP=self.root/'stop',STATUS=self.root/'status.json'),
                     patch.object(worker,'Factoids',return_value=Stub())):
            mock.start()
            self.addCleanup(mock.stop)

    def schedule(self, enabled=True):
        return graph_job.handle(dict(action='schedule', enabled=enabled,every=1000,duration=12))

    def qualify(self):
        def qualified(state):
            state.update(stage='copyAnswer',completed_controls=list(CONTROL_STAGES))
            return Stub()
        worker.Factoids.side_effect = qualified

    def test_independent_sleep_settings(self):
        settings = graph_job.status()['settings']
        self.assertEqual((settings['sleep_trim'], settings['edge_trim']), (10., 20.))
        graph_job.handle(dict(action='save_config', sleep_trim=4., edge_trim=0.))
        saved = graph_job.status()['settings']
        self.assertEqual((saved['sleep_trim'], saved['edge_trim']), (4., 0.))
        with self.assertRaises(ValueError):
            graph_job.graph_settings({'edge_trim': -1}, {})

    def test_worker_round_trip_settings(self):
        cfg = dict(self.cfg,actions=3,sleep_every=300,loop_pressure=.75,
                   discovery_use=.3,novelty_reach=.2,limit=1000)
        worker.run(cfg)
        graph_job.handle(dict(action='save_config',loop_pressure=.1,sleep_every=900))
        worker.run(dict(fresh=False,mode='training',actions=2))
        expected = worker.checkpoint_settings(worker.load()[0])
        for k in ('sleep_every','loop_pressure','discovery_use','novelty_reach','limit'):
            self.assertEqual(expected[k],cfg[k])
        self.assertEqual(graph_job.status()['checkpoint_settings'], expected)
        worker.run(dict(fresh=False,mode='training',actions=2,loop_pressure=0.,limit=1200))
        g,_=worker.load()
        self.assertEqual((g.loop_pressure,g.limit,g.sleep_every),(0.,1200,300))
        self.assertEqual(graph_job.status()['settings']['loop_pressure'],.1)

    def test_default_armed_but_gated(self):
        self.assertTrue(graph_schedule.read(self.root)['enabled'])
        self.schedule()
        with patch.object(worker,'SandboxReader') as sandbox:
            worker.run(self.cfg)
            sandbox.assert_not_called()
        report = graph_job.status()
        self.assertTrue(report['adaptive_thresholds'])
        run = report['run']
        self.assertEqual(run['actions'], sum(run.get(k,0) for k in
            ('deterministic_fires','noise_assisted_fires','end_of_input_fallbacks','below_threshold_fires')))
        self.assertTrue(report['schedule']['enabled'])
        self.assertIsNone(graph_job.status()['next_sandbox'])
        schedule = graph_schedule.Schedule(self.root,dict(stage='answer'))
        schedule.tick()
        self.assertIsNone(schedule.left())

    def test_independent_cadence_and_resume(self):
        self.qualify()
        self.schedule()
        with patch.object(worker,'SandboxReader',return_value=Stub()) as sandbox:
            worker.run(dict(self.cfg,actions=700))
            sandbox.assert_not_called()
            worker.run(dict(self.cfg,fresh=False,actions=1370))
            self.assertEqual(sandbox.call_count,2)
        g,state=worker.load()
        self.assertEqual(g.stats['actions'],2094)
        self.assertEqual(g.stats['auto_actions'],24)
        self.assertEqual(g.stats['sandbox_completed'],2)
        self.assertEqual(g.saved_scale, 'activation_use_v17_unified')
        self.assertTrue(10 <= state['since_sandbox'] <= 70)
        self.assertEqual([w['counts']['actions'] for w in state['windows']
                          if w['mode']=='sandbox'],[12,12])

    def test_toggle_during_run(self):
        self.qualify()
        self.schedule()
        graph_schedule.configure(self.root,dict(enabled=True,every=1000,duration=500))
        def disable():
            self.schedule(False)
            return Stub()
        with patch.object(worker,'SandboxReader',side_effect=disable) as sandbox:
            worker.run(self.cfg)
            sandbox.assert_called_once()
        g,state=worker.load()
        self.assertLessEqual(g.stats['auto_actions'],64)
        self.assertEqual(g.stats['sandbox_interrupted'],1)
        self.assertEqual(g.stats['actions']-g.stats['auto_actions'],2001)

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            self.schedule(False)
            graph_job.handle(dict(action='schedule', enabled=True,every=123,duration=100))
        self.assertFalse(graph_schedule.read(self.root)['enabled'])
