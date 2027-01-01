"""Graph-only reverse use and exploration tests on isolated state."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts import graph_run
from src.world_model.activation_use import use_budget, reinforce_observed
from dashboard.graph_job import graph_settings
from src.world_model.activation_tail import score_features
from src.world_model.potential import (PotentialGraph, ACTIVE_CONTROLS, SCAN, SUBMIT,
                                       _USE, edge_usefulness, formation_priority)


def execute(g, node):
    selected = g.select(set(ACTIVE_CONTROLS)-{node})
    assert selected == node
    g.fire(selected)


class UseTests(unittest.TestCase):
    def test_exact_byte_credits_full_and_shared_routes(self):
        from src.world_model.potential import CONTROL_ID
        g = PotentialGraph()
        text = b'one\nN'
        for i, byte in enumerate(text, 1):
            g.activate(byte, external=True, prefix=text[:i])
        writer = CONTROL_ID['appendRecent']
        g.fire(writer, emitted=b'N')
        g.fire(SUBMIT)
        routes = []
        for literal in (text, b'\nN'):
            n = g.literal[literal]
            route = [n]
            for dst in (writer, 78, SUBMIT):
                n = g.pairs[n,1,dst]
                route.append(n)
            routes.extend(route)
        before = g.activation_use.copy()
        g.activate(90, external=True, prefix=b'Z')
        for node in routes:
            self.assertGreater(g.activation_use[node], before[node])

    def test_duplicate_and_overlapping_routes_do_not_inflate_budget(self):
        g = PotentialGraph()
        paths = []
        for src in (65, b'XY', b'XYZ'):
            if isinstance(src, bytes):
                g.promote(src, 'sleep_chunks')
                src = g.literal[src]
            g.connect(src, 1, 90)
            paths.append((.2, ((src,1,90,g.rows[src,1][90]),)))
        reinforce_observed(g, (), 90, paths + paths[:1], .5, 16)
        self.assertEqual(g.stats['use_routes'], 3)
        mass = .8 * (.05 + .95 * .5**2)
        self.assertAlmostEqual(g.stats['reverse_mass'], mass)
        self.assertAlmostEqual(g.activation_use[65], mass / 2)
        self.assertAlmostEqual(g.activation_use[g.literal[b'XY']], mass / 4)

    def test_first_external_byte_credits_new_control_chain_once(self):
        from src.world_model.potential import prediction_precision
        g = PotentialGraph()
        g.activate(65, external=True, prefix=b'A')
        g.activate(66, external=True, prefix=b'AB')
        question = g.literal[b'AB']
        g.fire(SCAN)
        g.fire(SUBMIT)
        first = g.pairs[question,1,SCAN]
        terminal = g.pairs[first,1,SUBMIT]
        self.assertEqual(g.activation_use[terminal], 0)
        g.activate(67, external=True, prefix=b'C')
        for src, dst in ((SUBMIT,67),(SCAN,SUBMIT),(terminal,67),
                         (first,SUBMIT),(question,SCAN)):
            edge = g.rows[src,1][dst]
            self.assertEqual(prediction_precision(edge), 1.)
            self.assertEqual(edge[5:7], [0,0])
            self.assertGreater(edge[_USE], 0)
        self.assertEqual(g.stats['byte_hits'], 0)
        self.assertEqual(g.stats['discovery_impulses'], 2)

    def test_path_use_can_change_a_close_choice_without_changing_precision(self):
        # Same prior and novelty. Only the weaker candidate has confirmed use.
        x = np.array([[.32,.4,0.,0.,.3,0.],[.30,.4,0.,0.,.3,.5]])
        old = score_features(np.column_stack((x[:,:5], np.zeros(2))), exploration=.5)
        new = score_features(x, exploration=.5)
        self.assertGreater(old[0],old[1])
        self.assertGreater(new[1],new[0])
        self.assertEqual(old[0],new[0])
        np.testing.assert_allclose(score_features(x,exploration=0),[.08,.1875])
        x[1,0] = 0.
        self.assertEqual(score_features(x,exploration=1)[1],0.)

    def test_node_use_transfers_only_to_supported_contexts(self):
        g = PotentialGraph(exploration=.5)
        for src in (65,66):
            g.connect(src,1,SCAN)
        # Edge use comes from the active source, node use from the same
        # destination's history as a source across both contexts.
        g.rows[65,1][SCAN].extend([0,0,0.,2.])
        g.use[SCAN] = 3
        g.activation_use[SCAN] = 4.
        for src, expected in ((65,.5**.5),(66,.125**.5),(67,0.)):
            g.boundary()
            g.activate(src)
            g.potentials()
            idx = g.memory.slot[SCAN]
            self.assertAlmostEqual(g.memory.features[idx,5],expected)
            self.assertAlmostEqual(g.memory.forward[idx],0.1 if src!=67 else 0.)
            g.memory.candidates(g,(),(),ACTIVE_CONTROLS)
            self.assertAlmostEqual(g.memory.last_decision[SCAN]['utility'],expected)

    def test_use_is_weighted_by_actual_votes_including_unused_paths(self):
        g = PotentialGraph()
        g.connect(65,2,SCAN)
        g.connect(66,1,SCAN)
        g.rows[65,2][SCAN].extend([0,0,0.,2.])
        g.activate(65)
        g.activate(66)
        self.assertAlmostEqual(g.memory.utility[SCAN],(.75*.5/2)**.5)
        self.assertAlmostEqual(g.memory.forward[g.memory.slot[SCAN]],.4/3)

    def test_self_forecast_requires_another_observation(self):
        g = PotentialGraph()
        with self.assertRaises(ValueError):
            g.connect(65,0,65)
        for _ in range(2):
            g.activate(65, external=True)
        self.assertIn(65, g.rows[65,1])
        birth = g.activation_use[65]
        self.assertGreater(birth, 0)
        self.assertEqual(g.rows[65,1][65][5:7], [0,0])
        g.activate(65, external=True)
        self.assertGreater(g.activation_use[65], birth)
        self.assertEqual(g.rows[65,1][65][5:7], [1,1])
        self.assertEqual(g.clock, 3)

    def test_discovery_modulates_use_without_changing_hit(self):
        for count in (1, 3, 99):
            g = PotentialGraph()
            g.connect(65,1,66)
            edge = g.rows[65,1][66]
            edge[0] = count
            g.activate(65,external=True)
            prior = .1
            g.activate(66,external=True)
            self.assertEqual(edge[5:7],[1,1])
            # Cold pair has no pre-existing literal. Edge count is pre-read.
            value = (1-prior + 1 + 1/(1+count)**.5)/3
            self.assertAlmostEqual(edge[7],.2*value)
            self.assertAlmostEqual(edge[_USE],.8*use_budget(value))
            self.assertAlmostEqual(g.activation_use[65],edge[_USE])
            self.assertIn(g.literal[b'AB'], g._tick_active)

    def test_surprise_uses_pre_observation_support_even_without_scoring(self):
        def observe(hits, scoring):
            g = PotentialGraph()
            g.connect(65,1,66)
            edge = g.rows[65,1][66]
            edge.extend([10,hits])
            g.activate(65,score_next=scoring)
            g.activate(66,external=True)
            self.assertEqual(edge[5:7],[11,hits+1])
            return edge[_USE]
        self.assertGreater(observe(0,True),observe(10,True))
        self.assertEqual(observe(10,True),observe(10,False))

    def test_discovery_is_bounded_and_falls_with_familiarity(self):
        from src.world_model.novelty import observation_value
        self.assertEqual(observation_value(0,1,0),1.)
        self.assertAlmostEqual(observation_value(1,2,3),1/3)
        self.assertGreater(observation_value(.1,2,3), observation_value(.9,2,3))
        self.assertGreater(observation_value(.5,1,3), observation_value(.5,4,3))
        self.assertGreater(observation_value(.5,2,3), observation_value(.5,2,99))

    def test_actual_predecessor_and_longest_known_literal(self):
        g = PotentialGraph()
        g.promote(b'ABC','sleep_chunks')
        g.connect(SCAN,1,65)
        g.fire(SCAN)
        with patch.object(g.memory,'discovery',wraps=g.memory.discovery) as observe:
            for b in b'ABC':
                g.activate(b,external=True)
            self.assertEqual([call.args for call in observe.call_args_list],
                             [(65,1,1.),(66,1,0.),(67,3,0.)])
            g.boundary()
            g.activate(65,external=True)
            self.assertEqual(observe.call_args.args,(65,1,0.))

    def test_literal_preserves_only_immediate_byte_context(self):
        g = PotentialGraph()
        for node in b"ABC":
            g.activate(node, external=True)
        self.assertIn(67, g.rows[66,1])
        self.assertNotIn(67, g.rows[65,2])
        self.assertIn(g.literal[b"BC"], g.rows[65,1])
        g.boundary()
        g.activate(67, external=True)
        self.assertNotIn(67, g.rows.get((67,1), {}))

    def test_direct_novelty_does_not_duplicate_recovery(self):
        from src.world_model.novelty import effective_novelty
        g = PotentialGraph()
        g.activate(65, external=True)
        initial = effective_novelty(g)[65]
        g.clock += 64
        self.assertEqual(effective_novelty(g)[65], initial)

    def test_historical_chain_and_no_synthetic_observation(self):
        g = PotentialGraph(exploration=0)
        g.connect(65,1,SCAN)
        g.connect(SCAN,1,SUBMIT)
        g.connect(SUBMIT,1,66)
        g.activate(65)
        execute(g,SCAN)
        execute(g,SUBMIT)
        self.assertFalse(g.activation_use)
        prior = .1
        # Isolate confirmed forecast history from fresh adjacent discoveries.
        with patch('src.world_model.activation_use.discovery_paths', return_value=[]):
            g.activate(66, external=True)
        first = .8*use_budget((1-prior+1+2**(-.5))/3)
        self.assertAlmostEqual(g.activation_use[SUBMIT],first)
        self.assertAlmostEqual(g.activation_use[SCAN],first*.8)
        self.assertAlmostEqual(g.activation_use[65],first*.8**2)
        self.assertEqual(g.use[65],1)
        self.assertAlmostEqual(g.rows[65,1][SCAN][_USE],first*.8**2)
        with tempfile.TemporaryDirectory() as folder, patch.object(graph_run,'SAVE',Path(folder)/'graph.json.gz'):
            graph_run.save(g,{})
            h,_=graph_run.load()
            self.assertEqual(h.activation_use,g.activation_use)
            self.assertAlmostEqual(h.rows[65,1][SCAN][_USE],first*.8**2)

    def test_extended_credit_requires_a_confirmed_chain_to_external_data(self):
        g=PotentialGraph()
        for n in range(65,85):
            g.connect(n,1,n+1)
        for n in range(65,85):
            g.activate(n)
        self.assertFalse(g.activation_use)
        g.activate(85,external=True)
        self.assertGreater(g.activation_use[69],0)
        self.assertEqual(g.activation_use[68],0)
        self.assertAlmostEqual(g.activation_use[69],g.activation_use[84]*.8**15)

    def test_overlapping_forecasts_share_one_budget(self):
        g=PotentialGraph()
        g.connect(65,2,67)
        g.connect(66,1,67)
        g.rows[65,2][67].extend([100,51])
        g.activate(65, external=True)
        g.activate(66, external=True)
        initial = g.activation_use[65]
        g.activate(67, external=True)
        self.assertEqual(g.rows[66,1][67][5:7],[1,1])
        self.assertEqual(g.rows[65,2][67][5:7],[101,52])
        support = (52/105 + .2)/3
        expected = .8*use_budget(((1-support)+1+2**(-.5))/3)
        left, right = g.activation_use[65]-initial, g.activation_use[66]
        self.assertGreater(left,right)
        self.assertGreater(right,0.)
        self.assertAlmostEqual(left+right,expected)
        self.assertEqual(g.stats['use_impulses'],2)

    def test_delayed_literal_gets_credit_only_on_completion(self):
        for final in (66,67):
            g=PotentialGraph()
            g.promote(b'AB','sleep_chunks')
            chunk=g.literal[b'AB']
            g.connect(SCAN,1,chunk)
            g.fire(SCAN)
            g.activate(65,external=True)
            first = g.activation_use[SCAN]
            self.assertGreater(first, 0)
            with patch('src.world_model.activation_use.discovery_paths', return_value=[]):
                g.activate(final,external=True)
            self.assertAlmostEqual(g.activation_use[SCAN]-first,.8*use_budget(5/6) if final==66 else 0.)

    def test_lagged_hit_uses_original_source_and_skips_replacements(self):
        g=PotentialGraph()
        g.connect(65,1,SCAN)
        g.connect(SCAN,1,66)
        g.activate(65)
        execute(g,SCAN)
        g.rows[65,1][SCAN]=list(g.rows[65,1][SCAN])
        prior = .1
        # Isolate confirmed forecast history from fresh adjacent discoveries.
        with patch('src.world_model.activation_use.discovery_paths', return_value=[]):
            g.activate(66, external=True)
        self.assertEqual(g.activation_use[65],0.)
        self.assertAlmostEqual(g.activation_use[SCAN],.8*use_budget((1-prior+1+2**(-.5))/3))

    def test_uncertainty_increases_competing_spike(self):
        from src.world_model.activation_tail import prediction_uncertainty
        self.assertEqual(prediction_uncertainty(np.array([0.,0.])),1.)
        self.assertEqual(prediction_uncertainty(np.array([1.,0.])),0.)
        self.assertGreater(prediction_uncertainty(np.array([.9,.8])),
                           prediction_uncertainty(np.array([.9,.1])))
        g = PotentialGraph(exploration=.5)
        g.connect(65,1,SCAN)
        g.activate(65,external=True)
        limits = {SCAN:.1,SUBMIT:.1}
        blocked = set(ACTIVE_CONTROLS)-limits.keys()
        with patch.object(g.random,'random',return_value=.9):
            self.assertEqual(g.select(blocked,thresholds=limits),SCAN)
        with patch.object(g.random,'random',return_value=0.), patch.object(
                g.random,'uniform',return_value=1.5), patch('numpy.random.random',
                return_value=np.array([.5])):
            # Both pulse. The unsupported control competes without inventing an edge.
            before = {}
            scores = g.memory.candidates(g,blocked,(),ACTIVE_CONTROLS,before,thresholds=limits)
            self.assertGreater(scores[SUBMIT],0.)
            self.assertEqual(before[SUBMIT],0.)
            self.assertNotIn(SUBMIT,g.rows[65,1])
        draws = [0. if node == SUBMIT else .9 for node in sorted(limits)]
        with patch('src.world_model.activation_tail.sample_powers',return_value=(1.,1.,1.)), \
                patch.object(g.random,'random',side_effect=draws), \
                patch.object(g.random,'uniform',return_value=1.9):
            self.assertEqual(g.select(blocked,thresholds=limits),SUBMIT)
            self.assertEqual(g.before_noise,SCAN)
            self.assertGreater(g.memory.last_decision[SUBMIT]['explored'],0.)
        g.exploration=0
        self.assertEqual(g.select(blocked,thresholds=limits),SCAN)

    def test_use_changes_retention_and_promotion(self):
        a = [8.,1.,3.,1.,0,5,3,0.,0.]
        b = a[:-1]+[2.]
        self.assertGreater(edge_usefulness(b,2,100),edge_usefulness(a,2,100))
        self.assertGreater(formation_priority(b,2,100,.02),formation_priority(a,2,100,.02))
        g = PotentialGraph(edge_cap=1)
        g.connect(65,1,SCAN)
        g.rows[65,1][SCAN]=b
        g.connect(66,1,SCAN)
        self.assertIn(SCAN,g.rows[65,1])

    def test_exploration_blends_without_altering_forecast(self):
        x=np.array([[.8,0.,0.,0.,.8],[.4,1.,0.,0.,0.]])
        a,b=[score_features(x,exploration=w) for w in (0.,1.)]
        self.assertGreater(a[0],a[1])
        self.assertLess(b[0],b[1])
        np.testing.assert_allclose(score_features(x,exploration=.25),.75*a+.25*b)
        self.assertEqual(graph_settings({},dict(exploration=0))['exploration'],0)
        with self.assertRaises(ValueError):
            graph_settings(dict(exploration=1.01),{})

    def test_zero_noise_and_unsupported_control(self):
        g=PotentialGraph(exploration=0)
        g.activate(65)
        with patch.object(g.random,'random',side_effect=AssertionError('unexpected noise')):
            execute(g,SCAN)
        self.assertEqual(g.activation_use[65],0.)
        self.assertEqual(g.activation_use[SCAN],0.)

    def test_separate_control_capacity(self):
        g=PotentialGraph(edge_cap=1,control_cap=2)
        for src in (65,66):
            g.connect(src,1,SCAN)
            g.connect(src,1,67)
        self.assertEqual(g.in_count[SCAN],2)
        self.assertEqual(g.in_count[67],1)
        self.assertEqual(graph_settings({},dict(edge_cap=448))['control_cap'],896)

    def test_use_protects_compound_and_promotes_reliable_pair(self):
        g=PotentialGraph(exploration=0)
        for raw in (b'AB',b'BC'):
            g.promote(raw,'sleep_chunks')
        good,poor=g.literal[b'AB'],g.literal[b'BC']
        g.activation_use[good]=1.
        g.sleep()
        self.assertIn(good,g.last)
        self.assertNotIn(poor,g.last)
        g.connect(65,1,SCAN)
        g.connect(66,1,SCAN)
        g.form_threshold=1
        g.rows[66,1][SCAN].extend([1,1,0.,3.])
        g.limit=len(g.last)
        g.sleep()
        self.assertIn((66,1,SCAN),g.pairs)
