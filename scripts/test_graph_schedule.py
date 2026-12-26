"""Isolated worker tests. Never open the live sandbox or checkpoint."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dashboard import graph_job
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

    def test_default_off(self):
        with patch.object(worker,'SandboxReader') as sandbox:
            worker.run(self.cfg)
            sandbox.assert_not_called()
        self.assertFalse(graph_job.status()['schedule']['enabled'])

    def test_independent_cadence_and_resume(self):
        self.schedule()
        with patch.object(worker,'SandboxReader',return_value=Stub()) as sandbox:
            worker.run(dict(self.cfg,actions=700))
            sandbox.assert_not_called()
            worker.run(dict(self.cfg,fresh=False,actions=1301))
            self.assertEqual(sandbox.call_count,2)
        g,state=worker.load()
        self.assertEqual(g.stats['actions'],2025)
        self.assertEqual(g.stats['auto_actions'],24)
        self.assertEqual(g.stats['sandbox_completed'],2)
        self.assertEqual(state['since_sandbox'],1)
        self.assertEqual([w['counts']['actions'] for w in state['windows']
                          if w['mode']=='sandbox'],[12,12])

    def test_toggle_during_run(self):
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
