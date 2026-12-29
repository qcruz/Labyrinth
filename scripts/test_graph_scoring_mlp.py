"""Run only on disposable graphs and temporary worker folders."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from dashboard import graph_job
from scripts import graph_run as worker
from src.world_model.scoring_experiment import (
    ScoringExperiment, WINDOW, NAMES, PARAMS, adjust, network, performance, centered, VERSION)
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT


class ExperimentTests(unittest.TestCase):
    def test_identity_bounds_update_resume(self):
        e = ScoringExperiment()
        self.assertEqual((len(NAMES),PARAMS),(24,1345))
        x = np.random.default_rng(1).random((256,24))
        self.assertTrue((network(x,e.theta)==0).all())
        np.testing.assert_allclose(adjust(np.array([0.,1.]),np.array([2.,-2.])),[0.,1.])
        self.assertAlmostEqual(performance(5,30,75),120.)
        initial = e.theta.copy()
        positive = e.trial.copy()
        for k in range(WINDOW):
            e.tick(k==7,k==7,(k+1)%8==0)
        e = ScoringExperiment(e.save())
        np.testing.assert_allclose(e.trial+positive,2*initial,atol=1e-10)
        for k in range(WINDOW):
            e.tick(0,0,(k+1)%8==0)
        self.assertEqual((e.pairs,e.updates),(1,1))
        self.assertGreater((e.theta-initial)@(positive-initial),0)
        e.samples.extend(x.reshape(16,16,24).tolist())
        self.assertTrue(e.report()['approximation']['terms'])
        json.dumps(e.report(),allow_nan=False)

    def test_shared_scores_and_graph_boundaries(self):
        g = PotentialGraph(seed=1)
        e = g.memory.experiment = ScoringExperiment()
        for n in [66, SCAN, SUBMIT]:
            g.connect(65,1,n)
        g.activate(65,external=True)
        scores = g.potentials()
        self.assertEqual(scores[66],scores[SCAN])
        self.assertTrue(np.isfinite(list(scores.values())).all())
        self.assertEqual(len(e.votes),3)
        g.boundary()
        self.assertIs(g.memory.experiment,e)

    def test_centering_eligible_only(self):
        np.testing.assert_allclose(centered(np.array([-1.,-1.])),0)
        x = centered(np.array([-2.,2.,2.,2.]))
        self.assertAlmostEqual(x.mean(),0)
        self.assertLessEqual(abs(x).max(),2.)
        g = PotentialGraph(seed=10)
        e = g.memory.experiment = ScoringExperiment()
        for n in [66,67,SCAN,SUBMIT]:
            g.connect(65,1,n)
        g.use[67] = 99
        g.use[SCAN] = 99
        e.blocked = {SUBMIT}
        g.activate(65,external=True)
        g.potentials()
        values = lambda nodes: np.array([e.delta[g.memory.slot[n]] for n in nodes])
        np.testing.assert_allclose(values([SCAN,SUBMIT]),0)
        self.assertAlmostEqual(values([66,67]).sum(),0)
        self.assertGreater(abs(values([66])[0]),0)
        e.blocked = set()
        g.memory._base = None
        g.potentials()
        self.assertAlmostEqual(values([SCAN,SUBMIT]).sum(),0)
        self.assertGreater(abs(values([SCAN])[0]),0)

    def test_credit_and_round_boundaries(self):
        def trial(review=False,forced=False):
            e = ScoringExperiment()
            e.tick(1,1,1,tier='digit',review=review,forced=forced)
            for _ in range(WINDOW-1):
                e.tick(0,0,0,tier='digit')
            self.assertIsNone(e.first)
            e.tick(0,0,1,tier='digit')
            self.assertEqual(e.history[-1]['actions'], WINDOW+1)
            return e.first
        self.assertAlmostEqual(trial(True), .1*trial())
        self.assertAlmostEqual(trial(forced=True), .5*trial())

    def test_no_comparison_across_tiers_or_reviews_only(self):
        e = ScoringExperiment()
        for _ in range(WINDOW):
            e.tick(1,1,1,tier='digit',review=True)
        self.assertIsNone(e.first)
        e.tick(0,0,1,tier='digit')
        self.assertIsNotNone(e.first)
        for _ in range(WINDOW):
            e.tick(0,0,1,tier='letter')
        self.assertEqual(e.pairs,0)
        self.assertEqual(e.first,0.)

    def test_v1_migration_preserves_learning_only(self):
        e = ScoringExperiment()
        old = dict(e.save(),version='shared_mlp_v1',first=10.,counts=[13,4,5,6],
                   samples=[[0.]*24],pairs=9,updates=7)
        m = ScoringExperiment(old)
        np.testing.assert_equal(m.theta,e.theta)
        self.assertIsNone(m.first)
        self.assertEqual(m.pairs,0)
        self.assertEqual(m.status()['actions'],0)
        self.assertFalse(m.samples)

    def test_dashboard_flag(self):
        with tempfile.TemporaryDirectory() as d, patch.object(graph_job,'ROOT',Path(d)), \
                patch.object(graph_job,'process',None),patch.object(graph_job.subprocess,'Popen') as launch:
            req = dict(action='new', stage='digit', mode='training', limit=512,
                       actions=32, half_life=16, exploration=.5, spontaneous=0)
            graph_job.handle(req)
            self.assertFalse(json.loads(launch.call_args.args[0][-1])['mlp'])
            graph_job.process = None
            graph_job.handle(dict(req, mlp=True))
            self.assertTrue(json.loads(launch.call_args.args[0][-1])['mlp'])
            graph_job.process = None
            with self.assertRaises(ValueError):
                graph_job.handle(dict(req, mode='sandbox', mlp=True))

    def test_worker_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool = root/'questions.json'
            pool.write_text(json.dumps({'questions':[dict(id=str(j),context_tokens=['A'],answer='x')
                                                      for j in range(30)]}))
            cfg = dict(mlp=True,mode='training',limit=512,half_life=16,edge_cap=64,
                       exploration=.5,spontaneous=0,stage='answer',fresh=True,actions=130,
                       sleep_every=100)
            factoids = worker.Factoids
            with patch.multiple(worker,ROOT=root,SAVE=root/'graph.json.gz',
                                STOP=root/'stop',STATUS=root/'status.json'), \
                    patch.object(worker,'Factoids',side_effect=lambda state:factoids(state,pool)):
                worker.run(cfg)
                saved = json.loads((root/'scoring_mlp.json').read_text())
                self.assertEqual(saved['version'],VERSION)
                self.assertTrue(saved['history'])
                worker.run(dict(cfg,fresh=False,actions=126))
                _,state = worker.load()
                self.assertGreaterEqual(state['mlp_experiment']['pairs'],2)
                self.assertEqual(json.loads(worker.STATUS.read_text())['mlp']['pairs'],state['mlp_experiment']['pairs'])
                worker.run(dict(cfg,fresh=False,mlp=False,actions=2))
                self.assertIsNone(json.loads(worker.STATUS.read_text())['mlp'])
                self.assertEqual(worker.load()[1]['mlp_experiment'], state['mlp_experiment'])
