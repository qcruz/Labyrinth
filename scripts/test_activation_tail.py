"""Isolated timing and decay checks for graph actions."""
import unittest
from src.world_model.potential import PotentialGraph, SCAN, SUBMIT, BASE, CLEAR, ACTIVE_CONTROLS


class ActivationTests(unittest.TestCase):
    def graph(self, half_life=16):
        return PotentialGraph(half_life=half_life, exploration=0, spontaneous=0, seed=3)

    def test_wait_discount_expires_on_progress_and_boundary(self):
        g = self.graph()
        m = g.memory
        self.assertEqual(m.wait_factor(g.clock), 1.)
        m.record_wait(g.clock)
        self.assertEqual(m.wait_factor(g.clock), .5)
        m.record_wait(g.clock)
        self.assertAlmostEqual(m.wait_factor(g.clock), 1/3)
        g.activate(65)
        self.assertEqual(m.wait_factor(g.clock), 1.)
        m.record_wait(g.clock)
        g.boundary()
        self.assertEqual(m.wait_factor(g.clock), 1.)

    def test_repetition_pressure(self):
        import numpy as np
        from src.world_model.activation_tail import repetition_pressure
        rows = np.array([[3., .2, .5, 0.], [1., 0., 0., 0.], [99., 0., 0., 0.]])
        eligible = [(0, SCAN), (1, CLEAR)]
        self.assertAlmostEqual(repetition_pressure(rows, eligible, 0), .3)
        for row in ([3., 1., 1., 0.], [3., 0., 0., 0.], [0., 0., 1., 0.]):
            rows[0] = row
            self.assertEqual(repetition_pressure(rows, eligible, 0), 0.)
        rows[:] = 0.
        self.assertEqual(repetition_pressure(rows, eligible, 0), 0.)

    def test_adaptive_spike_only_boosts_competitors(self):
        from unittest.mock import patch
        g = self.graph()
        g.activate(65)
        g.potentials()
        g.memory.forward[g.memory.slot[SCAN]] = 1.
        g.memory.forward[g.memory.slot[CLEAR]] = .01
        g.memory.activation[g.memory.slot[SCAN]] = 1.
        g.memory._base = None
        g.exploration = .5
        thresholds = {SCAN: .7, CLEAR: .7}
        blocked = set(ACTIVE_CONTROLS) - thresholds.keys()
        with patch('src.world_model.activation_tail.effective_novelty', return_value={}), \
                patch.object(g.random, 'random', return_value=.005), \
                patch.object(g.random, 'uniform', return_value=1.5):
            self.assertEqual(g.select(blocked, thresholds=thresholds, allow_wait=True), CLEAR)
            self.assertEqual(g.before_noise, SCAN)
            self.assertEqual(g.stats['adaptive_spikes'], 1)
            self.assertEqual(g.stats['control_spikes'], 1)
            g.exploration = 0
            self.assertEqual(g.select(blocked, thresholds=thresholds, allow_wait=True), SCAN)
            self.assertEqual(g.stats['pressure_checks'], 1)

    def test_precision_and_uncertainty_are_separate(self):
        from src.world_model.potential import prediction_precision, prediction_strength, trial_uncertainty
        for trials,hits in ((0,0),(1,1),(8,0),(9,2),(100,90)):
            e = [1.,1.,0.,1.,0,trials,hits]
            self.assertAlmostEqual(prediction_precision(e,.02),(hits+1)/(trials+1))
            self.assertAlmostEqual(trial_uncertainty(e),4/(trials+5))
            self.assertAlmostEqual(prediction_strength(e),(hits+1)/(trials+5))

    def test_overlap_and_informative_votes(self):
        g = self.graph()
        g.clock = 999
        g.use[SCAN] = 5
        for i in range(8):
            g.connect(i,1,SCAN)
        g.rows[0,1][SCAN].extend([8,0])
        g.fire(SUBMIT,recall=dict.fromkeys(range(8),1.))
        m = g.memory
        b = (5+32/(256+len(ACTIVE_CONTROLS)))/1032
        self.assertAlmostEqual(g.chance_rate(SCAN),b)
        self.assertAlmostEqual(m.forward[m.slot[SCAN]], (7*.2+1/13)/9)
        self.assertAlmostEqual(m.uncertainty[SCAN],(7*.8+4/13)/9)
        self.assertGreater(m.improvement[SCAN],0)
        self.assertFalse(m._pending)
        g.boundary()
        self.assertFalse(m.uncertainty)
        g.rows[0,1][SCAN][6]=3
        g.activate(0)
        self.assertGreater(m.improvement[SCAN],0)
        self.assertAlmostEqual(m.uncertainty[SCAN],2/13)

    def test_uncertainty_protects_developing_paths(self):
        from src.world_model.activation_tail import score_features
        import numpy as np
        rows=np.array([[.02,.6,0.,0.,.02,0.,u] for u in (0.,.8)])
        np.testing.assert_allclose(score_features(rows,exploration=0),[.005,.017])
        a,b=score_features(rows,exploration=1)
        self.assertGreater(b,a)
        self.assertAlmostEqual(b,.3*(.02+.98*.8)**.5)

    def test_sparse_vote_shrinkage(self):
        g = self.graph()
        for src in range(20):
            g.connect(src, 1, SCAN)
        g.connect(0, 1, CLEAR)
        g.fire(SUBMIT, recall=dict.fromkeys(range(20),1.))
        m = g.memory
        self.assertAlmostEqual(m.forward[m.slot[SCAN]], 4/21)
        self.assertAlmostEqual(m.forward[m.slot[CLEAR]], .1)

    def test_stream_scales_are_bounded(self):
        from src.environments.graph_reading import control_thresholds
        import numpy as np
        g = self.graph()
        g.exploration = 1.
        for byte in b'abcabcabc':
            g.activate(byte,external=True)
            thresholds = control_thresholds(g)
            scores = g.memory.candidates(g, (), (), ACTIVE_CONTROLS, {}, thresholds=thresholds)
            self.assertTrue(all(0 <= v <= 1 for v in (*scores.values(), *thresholds.values())))
            x = g.memory.features
            self.assertTrue(np.all((0 <= x) & (x <= 1)))

    def test_adaptive_threshold_has_no_fixed_minimum(self):
        from src.environments.graph_reading import control_thresholds
        g = self.graph()
        g.activate(65)
        g.threshold_history[SCAN] = (3, .1, .005)
        g.threshold_history[CLEAR] = (4, 0., 0.)
        g.threshold_history[SUBMIT] = (3, .6, .02)
        limits = control_thresholds(g)
        self.assertAlmostEqual(limits[SCAN], .25)
        self.assertEqual(limits[CLEAR], 0.)
        self.assertAlmostEqual(limits[SUBMIT], .9)
        self.assertEqual(g.threshold_history[SCAN][0],4)

    def test_threshold_categories_are_exclusive(self):
        from unittest.mock import patch
        g = self.graph()
        g.activate(65)
        blocked = set(ACTIVE_CONTROLS) - {SCAN}
        def choose(base, noisy, reading=True):
            def scores(graph, mask, inactive, controls, before, thresholds, include_content=False):
                before[SCAN] = base
                return {SCAN:noisy}
            with patch.object(g.memory, 'candidates', scores):
                return g.select(blocked, thresholds={SCAN:.15}, allow_wait=reading)
        self.assertEqual(choose(.15,.15),SCAN)
        self.assertEqual(choose(.2,.18),SCAN)
        self.assertEqual(choose(.14,.16),SCAN)
        self.assertEqual(choose(.18,.14,False),SCAN)
        for key in ('deterministic_fires','noise_assisted_fires','end_of_input_fallbacks','below_threshold_fires'):
            self.assertEqual(g.stats[key],1)

    def test_offsets_align(self):
        g = self.graph()
        for src, lag in zip(b'ABC', (3, 2, 1)):
            g.connect(src, lag, ord('E'))
        for byte in b'AB':
            g.activate(byte)
            self.assertNotIn(69, g.memory._pending)
        g.activate(67)
        self.assertEqual({(src, lag) for src, lag, *_ in g.memory._pending[69]},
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
        self.assertIn(g.select(), ACTIVE_CONTROLS)
        self.assertFalse(g.memory.slot)

    def test_adjacency_stays_exact_as_other_delays_learn(self):
        from src.world_model.potential import lag_center, lag_spread
        g = self.graph()
        for lag in (4, 3, 2, 1, 5):
            g.connect(65, lag, SUBMIT)
        self.assertEqual(g.rows[65,1][SUBMIT][0], 1)
        edge = g.rows[65,4][SUBMIT]
        self.assertEqual(edge[0], 4)
        self.assertEqual(lag_center(edge, 4), 3.5)
        self.assertAlmostEqual(lag_spread(edge), 1.25**.5)
        for lag, byte in enumerate(b'ABCDE',1):
            g.activate(byte)
            self.assertEqual([p[1] for p in g.memory._pending[SUBMIT] if p[0]==65],
                             [1 if lag == 1 else 4])

    def test_soft_support_preserves_strict_trials(self):
        from src.world_model.activation_tail import timing_match
        from src.world_model.potential import _EAC
        g = self.graph()
        g.connect(65, 5, SUBMIT)
        for byte in b'ABCD':
            g.activate(byte)
        self.assertNotIn(SUBMIT, g.memory._pending)
        self.assertNotIn(SUBMIT, g.timed_edges(65, 4))
        # At the exact lag a mismatch in activation still gives a soft vote.
        g.rows[65,5][SUBMIT][_EAC] *= g.memory.decay
        g.activate(69)
        self.assertNotIn(SUBMIT, g.memory._pending)
        vote = g.memory.forward[g.memory.slot[SUBMIT]]
        match = timing_match(1 / g.memory.decay - 1)
        self.assertAlmostEqual(vote, .2*match/(1+match))
        self.assertGreater(vote, 0.)
        g.boundary()
        g.rows[65,5][SUBMIT][_EAC] = g.memory.decay ** 4
        for byte in b'ABCDE':
            g.activate(byte)
        self.assertAlmostEqual(g.memory.forward[g.memory.slot[SUBMIT]], .1)
        self.assertIn(SUBMIT, g.memory._pending)

    def test_age_normalized_over_all_lags_and_shared_by_bytes(self):
        from math import exp
        from src.world_model.novelty import DISCOUNT, NORMALIZER, LAG_TICKS
        g = self.graph()
        for node in (SUBMIT, 66):
            g.connect(65, 1, node)
            g.connect(node, 1, 67)
            g.connect(node, 4, 68)
        g.clock = 127
        g.last[67] = 128
        g.activate(65)
        scores = g.potentials()
        for node in (SUBMIT, 66):
            values = g.memory.features[g.memory.slot[node]]
            a, b = exp(-1/LAG_TICKS), exp(-4/LAG_TICKS)
            mixed = .5 * ((a+b)/2 + ((a**3+b**3)/2)**(1/3))
            self.assertAlmostEqual(values[1], .5 + .5 * DISCOUNT * mixed / NORMALIZER)
        self.assertEqual(scores[SUBMIT], scores[66])

    def test_evidence_and_recovery(self):
        import numpy as np
        from src.world_model.activation_tail import score_features, RECOVERY_FLOOR
        from src.world_model.potential import edge_weight
        self.assertEqual(edge_weight([1,1,0,1,0]), .2)
        self.assertLess(edge_weight([1,1,0,1,0,10,0]), .5)
        self.assertGreater(edge_weight([1,1,0,1,0,100,50]), .5)
        old, recent, unsupported = score_features(np.array([[2,0,0,0],[2,0,1,0],[0,1,0,0]]))
        self.assertAlmostEqual(recent, old * RECOVERY_FLOOR)
        self.assertEqual(unsupported, 0.)

    def test_cold_control_can_escape_a_strong_byte_loop(self):
        from unittest.mock import patch
        import numpy as np
        g = self.graph()
        g.exploration = .5
        g.activate(65)
        g.potentials()
        base = np.zeros(len(g.memory.ids))
        base[g.memory.slot[65]] = 120.
        base[g.memory.slot[SCAN]] = 12.
        draws = np.zeros(len(ACTIVE_CONTROLS))
        draws[sorted(ACTIVE_CONTROLS).index(SUBMIT)] = .9
        with patch.object(g.memory, 'base_scores', return_value=base), \
                patch('numpy.random.random', return_value=draws), \
                patch.object(g.random, 'choice', return_value=SUBMIT), \
                patch.object(g.random, 'random', return_value=.8):
            self.assertEqual(g.select(), SUBMIT)
            self.assertEqual(g.before_noise, SCAN)
            self.assertEqual(g.potentials()[65], 120.)
            g.exploration = 0
            self.assertEqual(g.select(), SCAN)

    def test_stream_skips_only_unread_scores(self):
        full, streamed = self.graph(), self.graph()
        for g in (full, streamed):
            g.max_edges = 12
            for i, byte in enumerate(b'ABC ABC ABC ABC ABC'):
                g.activate(byte, external=True, score_next=g is full or i == 18)
        self.assertEqual(full.rows, streamed.rows)
        self.assertEqual(full.stats, streamed.stats)
        self.assertEqual(full.memory._pending, streamed.memory._pending)
        self.assertEqual(full.potentials(), streamed.potentials())
        for g in (full, streamed):
            for cycle in range(2):
                from src.world_model.novelty import reachable_novelty
                self.assertTrue(set(reachable_novelty(g)) <= set(g.last))
                self.assertEqual(len(g.novelty_paths.src), sum(
                    1 for (src, _), row in g.rows.items() for dst in row
                    if src not in g.broken_events and dst not in g.broken_events))
                g.sleep()

    def test_independent_factor_draws(self):
        from unittest.mock import Mock
        import numpy as np
        from src.world_model.activation_tail import score_features, sample_powers
        rng = Mock()
        rng.random.side_effect = [0., .5, .01]
        rng.uniform.side_effect = [-4., 4.]
        self.assertEqual(sample_powers(rng), (1/16, 1, 16))
        x = np.array([[.7,.6,.8,0.],[0.,.4,.2,0.]])
        original = score_features(x)
        for j in range(3):
            p = [1.,1.,1.]
            p[j] = 16.
            scores = score_features(x, p)
            self.assertNotEqual(scores[0], original[0])
            self.assertEqual(scores[1], 0.)
        np.testing.assert_array_equal(original, score_features(x))

    def test_uniform_escape_keeps_baseline_and_respects_mask(self):
        from unittest.mock import patch
        g = self.graph()
        g.exploration = .5
        g.connect(65, 1, SCAN)
        g.connect(65, 1, CLEAR)
        g.rows[65,1][CLEAR].extend([10,0])
        g.activate(65)
        baseline = g.potentials()
        def choose(seq):
            if isinstance(seq[0], tuple):
                self.assertNotIn(SUBMIT, dict(seq).values())
                self.assertTrue(all(node in ACTIVE_CONTROLS for _, node in seq))
                return next(pair for pair in seq if pair[1] == CLEAR)
            return SCAN
        with patch.object(g.random, 'choice', side_effect=choose), \
                patch.object(g.random, 'random', return_value=0.):
            self.assertEqual(g.select({SUBMIT}), CLEAR)
            self.assertEqual(g.before_noise, SCAN)
        self.assertEqual(g.potentials(), baseline)

    def test_future_control_inhibition_releases_at_expected_lag(self):
        g = self.graph()
        g.connect(65, 12, SUBMIT)
        edge = g.rows[65, 12][SUBMIT]
        g.activate(65)
        inhibition = lambda: g.memory.temporal_inhibition(g, SUBMIT)
        self.assertEqual(inhibition(), 0.)
        edge.extend([10, 9])
        early = inhibition()
        self.assertGreater(early, 0.)
        for _ in range(9):
            g.activate(66)
        self.assertGreater(inhibition(), 0.)
        self.assertLess(inhibition(), early)
        for _ in range(2):
            g.activate(66)
        self.assertEqual(inhibition(), 0.)
        g.activate(66)
        self.assertEqual(inhibition(), 0.)

    def test_alternative_timings_and_current_matches(self):
        g = self.graph()
        for lag in (10, 20):
            g.connect(65, lag, SUBMIT)
            g.rows[65, lag][SUBMIT].extend([12, 10])
        g.activate(65)
        self.assertEqual(g.memory.temporal_inhibition(g, SUBMIT), 0.)
        g.rows[65, 20][SUBMIT][0] = 10.
        self.assertGreater(g.memory.temporal_inhibition(g, SUBMIT), 0.)
        g.connect(65, 1, SUBMIT)
        self.assertEqual(g.memory.temporal_inhibition(g, SUBMIT), 0.)

    def test_inhibition_only_reduces_supported_scores(self):
        import numpy as np
        from src.world_model.activation_tail import score_features
        base, suppressed, cold = score_features(np.array([
            [.4,.3,.1,0.], [.4,.3,.1,.6], [0.,.3,.1,1.]]))
        self.assertAlmostEqual(suppressed, base * .7)
        self.assertEqual(cold, 0.)

    def test_relative_support_and_balance(self):
        import numpy as np
        from src.world_model.activation_tail import score_features
        fresh, usual, inhibited, absent = score_features(np.array([
            [.7,0,0,0,0], [.7,0,0,0,.7], [.7,0,0,1,0], [0.,1,0,0,0]]))
        self.assertGreater(fresh, usual)
        self.assertAlmostEqual(inhibited, fresh / 2)
        self.assertEqual(absent, 0.)

    def test_support_baseline_only_counts_scored_ticks_once(self):
        g = self.graph()
        g.connect(65,1,SUBMIT)
        g.activate(65)
        g.potentials()
        m = g.memory
        i = m.slot[SUBMIT]
        self.assertEqual(m.features[i,4], 0.)
        expected = m.expected[i]
        self.assertGreater(expected, 0.)
        m._base = None
        g.potentials()
        self.assertEqual(m.expected[i],expected)
        g.activate(65)
        g.potentials()
        self.assertEqual(m.features[i,4],expected)

    def test_observation_credit_and_expiry(self):
        from src.world_model.potential import _REALIZED, prediction_precision
        from src.world_model.activation_tail import CREDIT_WINDOW
        for delay in (1,CREDIT_WINDOW,CREDIT_WINDOW+1):
            g = self.graph()
            g.connect(65,1,SCAN)
            g.activate(65, external=True)
            g.fire(SCAN, recall=(66,))
            edge = g.rows[65,1][SCAN]
            precision = prediction_precision(edge, .02)
            for _ in range(delay-1):
                g.fire(SUBMIT)
            g.activate(67,external=True)
            g.fire(CLEAR)  # finish any partial read window
            self.assertEqual(edge[_REALIZED] > 0.,delay <= CREDIT_WINDOW)
            self.assertEqual(prediction_precision(edge, .02),precision)

    def test_internal_discovery_is_one_average_per_hit(self):
        from unittest.mock import patch
        from src.world_model.potential import _REALIZED
        for delay, values in [(1,[.4]),(1,[.4]*4),(1,[0.,.2,.6,1.]),
                              (2,[.1,.9]),(3,[.3,.7]),(4,[.5])]:
            g = self.graph()
            g.connect(65,1,SCAN)
            g.activate(65,external=True)
            g.fire(SCAN)
            edge = g.rows[65,1][SCAN]
            for _ in range(delay-1):
                g.fire(SUBMIT)
            with patch.object(g.memory,'discovery',side_effect=values):
                for i in range(len(values)):
                    g.activate(70+i,external=True)
            g.fire(CLEAR)
            expected = .2 * sum(values)/len(values) * .8**delay
            self.assertAlmostEqual(edge[_REALIZED],expected)
            g.activate(89,external=True)
            self.assertAlmostEqual(edge[_REALIZED],expected)

    def test_direct_credit_only_when_confirmed(self):
        from src.world_model.potential import _REALIZED
        g = self.graph()
        g.connect(65,1,66)
        g.connect(65,1,67)
        g.activate(65,external=True)
        g.activate(66,external=True)
        self.assertGreater(g.rows[65,1][66][_REALIZED],0.)
        self.assertEqual(len(g.rows[65,1][67]),_REALIZED)
        self.assertEqual(g.stats['novelty_direct'],1)

    def test_normalized_score_including_factor_noise(self):
        import numpy as np
        from src.world_model.activation_tail import score_features
        x = np.array([[0.,0.,0.,0.],[.2,.1,.2,.3],[1.,.8,0.,0.]])
        for powers in (None, (2., .5, 1.)):
            actual = score_features(x, powers)
            self.assertEqual(actual[0],0.)
            self.assertTrue(np.all((actual >= 0.) & (actual <= 1.)))

    def test_only_global_winner_can_interrupt(self):
        import numpy as np
        from unittest.mock import patch
        g = self.graph()
        g.promote(b'cd','sleep_chunks')
        chunk = g.literal[b'cd']
        g.promote((65,1,SCAN),'sleep_events')
        event = g.next_id-1
        for dst in (66,chunk,event,SCAN,SUBMIT,CLEAR):
            g.connect(65,1,dst)
        g.activate(65, external=True)
        m = g.memory
        base = np.zeros_like(m.base_scores(g,(),ACTIVE_CONTROLS))
        base[m.slot[SCAN]] = .6
        base[m.slot[SUBMIT]] = .4
        base[m.slot[CLEAR]] = .95
        limits = dict.fromkeys(ACTIVE_CONTROLS,.1)
        limits[SCAN] = .9
        with patch.object(m,'base_scores',return_value=base):
            for n in (66,chunk,event):
                m.wait_tick = None  # independent first decision for each content type
                base[m.slot[n]] = .8
                self.assertIsNone(g.select({CLEAR},thresholds=limits,allow_wait=True))
                self.assertEqual(g.use[n],0)
                self.assertNotIn(n,g._sources)
                self.assertEqual(g.select({CLEAR},thresholds=limits,allow_wait=False),SCAN)
                base[m.slot[n]] = 0.
            self.assertEqual(g.select({CLEAR},thresholds=limits,allow_wait=True),SCAN)
            self.assertEqual(g.stats['below_threshold_fires'],1)
            self.assertEqual(g.clock,1)
            self.assertFalse(g.activation_use)

    def test_wrong_prediction_reads_actual_next_byte(self):
        from src.environments.graph_reading import Reader
        class Page:
            page='library'
            def read(self):
                return b'AZ'
        g = self.graph()
        g.connect(65,1,66)
        g.connect(65,1,SCAN)
        g.rows[65,1][66].extend([10,10])
        reader=Reader(g,Page(),streaming=True)
        reader.step()
        self.assertEqual(reader.raw,b'A')
        self.assertEqual(g.stats['content_wins'],1)
        self.assertEqual(g.stats['actions'],0)
        # Isolate observation from a writer selected after Z.
        from unittest.mock import patch
        with patch.object(g, 'select', return_value=None):
            reader.step()
        self.assertEqual(reader.raw,b'AZ')
        self.assertEqual(g.use[90],1)
        self.assertEqual(g.use[66],0)
        self.assertEqual(g.stats['external_bytes'],2)
