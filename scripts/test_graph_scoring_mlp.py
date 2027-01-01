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
    ScoringExperiment, WINDOW, NAMES, PARAMS, network, performance, VERSION, fixed_logit)
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT


class ExperimentTests(unittest.TestCase):
    def test_shared_wiring_bounds_update_resume(self):
        e = ScoringExperiment()
        self.assertEqual((len(NAMES),PARAMS),(36,1729))
        x = np.random.default_rng(1).random((256,36))
        scores = network(x,e.trial)
        self.assertTrue(((scores>0)&(scores<1)).all())
        np.testing.assert_allclose(network(x[::-1],e.trial),scores[::-1])
        np.testing.assert_allclose(network(x[:2],e.trial),scores[:2])
        x[:3,-1] = fixed_logit(np.array([0.,.5,1.]))
        self.assertTrue(np.all(np.diff(network(x[:3],e.theta))>0))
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
        e.samples.extend(x.reshape(16,16,36).tolist())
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

    def test_unseen_control_eligible_but_blocked_control_excluded(self):
        g = PotentialGraph(seed=10,exploration=0)
        e = g.memory.experiment = ScoringExperiment()
        e.blocked = {SUBMIT}
        g.activate(65,external=True)
        scores = g.potentials()
        self.assertEqual(scores[SUBMIT],0.)
        self.assertGreater(scores[SCAN],0.)
        self.assertEqual(g.memory.forward[g.memory.slot[SCAN]],0.)
        from src.world_model.potential import ACTIVE_CONTROLS
        self.assertEqual(g.select(set(ACTIVE_CONTROLS)-{SCAN},allow_wait=True), SCAN)

    def test_priority_and_passive_steps(self):
        metrics = dict(actions=32,byte_trials=10,byte_hits=9,compression_bytes=20,
                       compression_symbols=4,byte_trial_nodes=100000,byte_trial_edges=10000000)
        result = performance(metrics)
        self.assertAlmostEqual(result['score'], .9+.8+.3)
        self.assertEqual(performance(dict(actions=32,frontier_wins=1))['score'],100.)
        e = ScoringExperiment()
        e.tick(0,0,0,acted=False,measurements=[1,1,2,1,100,500])
        self.assertEqual(e.counts['actions'],0)
        self.assertEqual(e.counts['byte_hits'],1)
        e.tick(1,1,1,review=True,measurements=[1,1,2,1,100,500])
        self.assertEqual(e.counts['byte_hits'],1)
        self.assertEqual(e.counts['frontier_wins'],0)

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
        self.assertGreater(trial(), 0)
        self.assertEqual(trial(True), 0)
        self.assertEqual(trial(forced=True), 0)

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

    def test_legacy_residual_resets(self):
        e = ScoringExperiment()
        old = dict(e.save(),version='shared_mlp_v2',weights=[1.]*1345,first=10.,counts=[13,4,5,6],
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
            req = dict(action='new', stage='containsDigit', mode='training', limit=512,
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
                # Each arm closes at a round boundary. Allow four complete
                # arms even when each crosses the minimum by almost 64 actions.
                from src.environments.graph_reading import STEP_CAP
                worker.run(dict(cfg,fresh=False,actions=4*(WINDOW+STEP_CAP)))
                _,state = worker.load()
                self.assertGreaterEqual(state['mlp_experiment']['pairs'],2)
                self.assertEqual(json.loads(worker.STATUS.read_text())['mlp']['pairs'],state['mlp_experiment']['pairs'])
                worker.run(dict(cfg,fresh=False,mlp=False,actions=2))
                self.assertIsNone(json.loads(worker.STATUS.read_text())['mlp'])
                self.assertEqual(worker.load()[1]['mlp_experiment'], state['mlp_experiment'])
