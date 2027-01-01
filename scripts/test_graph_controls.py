"""Exercise graph-only controls without a live worker or training writes."""
import unittest
from unittest.mock import patch

from src.environments.graph_reading import Reader
from src.world_model.potential import CONTROLS, CONTROL_ID, PotentialGraph, SUBMIT, SCAN, ACTIVE_CONTROLS, INACTIVE_CONTROLS


class Page:
    def __init__(self, name):
        self.page = name
        self.sent = []

    def read(self):
        return b'Submit X.'

    def skip(self):
        pass

    def move(self, action, data):
        if action == SUBMIT:
            self.sent.append(data)


class GraphControls(unittest.TestCase):
    def reader(self, page='N'):
        graph = PotentialGraph(seed=12)
        graph.promote(Page(page).read(), 'sleep_chunks')
        return Reader(graph, Page(page))

    def run_controls(self, r, *names):
        with patch.object(r.graph, 'select', side_effect=[CONTROL_ID[n] for n in names]):
            for _ in names:
                r.step()

    def test_stream_compression_counts_only_preexisting_spans(self):
        g = PotentialGraph(seed=4)
        page = Page('upper')
        page.read = lambda: b'ABCD'
        r = Reader(g, page, streaming=True)
        def frame():
            with patch.object(g,'select',return_value=None):
                for _ in range(4):
                    r.step()
        frame()
        self.assertEqual((g.stats['compression_bytes'],g.stats['compression_symbols']),(4,4))
        g.fire(CONTROL_ID['appendCompound'],emitted=b'ABCD')
        self.assertEqual((g.stats['compression_bytes'],g.stats['compression_symbols']),(4,4))
        r.observe()
        frame()
        self.assertEqual((g.stats['compression_bytes'],g.stats['compression_symbols']),(8,5))

    def test_compression_handles_overlap_and_missing_subspans(self):
        g = PotentialGraph()
        g.promote(b'AB','test')
        g.promote(b'BCD','test')
        costs = [0]
        for n,byte in enumerate(b'ABCD',1):
            g.activate(byte,external=True,prefix=b'ABCD'[:n],symbol_costs=costs)
        self.assertEqual(costs,[0,1,1,2,2])
        self.assertEqual(g.stats['compression_symbols'],2)

    def test_scan_is_one_recall_even_for_long_input(self):
        r = self.reader()
        r.raw = b'AB' * 72
        g = r.graph
        g.promote(b'AB', 'sleep_chunks')
        start, seen = g.clock, g.stats['external_bytes']
        self.run_controls(r, 'scan')
        self.assertFalse(r.buffer)
        self.assertNotIn(g.literal[b'AB'], g._sources)
        self.run_controls(r, 'scan', 'scan')
        self.assertEqual(g.clock-start, 3)
        self.assertEqual(g.stats['external_bytes'], seen)
        self.assertEqual(g.impulse_state(SCAN)[0], 1.)
        self.assertGreater(g.impulse_state(SCAN)[1], 2.)
        g.potentials()
        idx = g.memory.slot[SCAN]
        self.assertTrue(0 < g.memory.features[idx, 3] <= 1.)

    def test_internal_bytes_do_not_age_impulses(self):
        r = self.reader()
        g = r.graph
        self.run_controls(r, 'scan')
        r.feed(b'x'*144)
        g.potentials()
        self.assertEqual(g.memory.features[g.memory.slot[SCAN], 2], 1.)
        g.activate(65, external=True)
        self.assertAlmostEqual(g.impulse_state(SCAN)[0], g.memory.decay)
        g.boundary()
        self.assertEqual(g.impulse_state(SCAN), (0.,0.))

    def test_no_external_scratch_state(self):
        r = self.reader()
        for attr in ('staged','tape','head','center','width','phase','wave'):
            self.assertFalse(hasattr(r,attr))
        for name in ('moveLeft','moveRight','storeByte','incrementByte','stageActive','appendText'):
            self.assertIn(CONTROL_ID[name],INACTIVE_CONTROLS)
            with self.assertRaises(ValueError):
                r.apply(CONTROL_ID[name])
        self.assertNotIn(0,r.graph.induced)
        r.feed(bytes([0]),external=True)
        self.run_controls(r,'appendActive','submit')
        self.assertEqual(r.env.sent,[bytes([0])])

    def test_repeated_impulses_reduce_equal_support(self):
        r = self.reader()
        g = r.graph
        scores = []
        for _ in range(4):
            self.run_controls(r, 'scan')
            g.memory.forward[g.memory.slot[SCAN]] = 1.
            # Hold the development allowance constant when isolating fatigue.
            g.memory.uncertainty[SCAN] = 0.
            g.memory._base = None
            with patch('src.world_model.activation_tail.effective_novelty', return_value={}):
                scores.append(g.potentials()[SCAN])
        self.assertTrue(all(a > b for a,b in zip(scores, scores[1:])), scores)

    def test_direct_write_and_submit(self):
        for page in ('N','library'):
            r = self.reader(page)
            self.run_controls(r, 'appendActiveCompound','decompose')
            self.assertEqual(r.buffer,r.raw)
            self.assertEqual(set(r.graph.induced),set(r.raw))
            self.assertIn(r.graph.literal[r.raw],r.graph._sources)
            with patch.object(r.graph.random,'choice',return_value=ord('X')):
                self.run_controls(r,'clear','appendRandom')
            self.assertEqual(r.buffer,b'X')
            self.run_controls(r,'submit')
            self.assertEqual(r.env.sent,[b'X'])
            self.assertFalse(r.buffer)

    def test_oldest_writer_rotates_after_compound_recall(self):
        r = self.reader()
        g = r.graph
        g.promote(b'rol', 'sleep_chunks')
        node = g.literal[b'rol']
        g.use[node] = 1
        g.last[node] = 0
        self.assertNotEqual(r._write('appendOldest'), node)
        g.induced[node] = (.5, g.clock)
        before = g.clock
        self.run_controls(r, 'appendOldest')
        self.assertEqual(r.buffer, b'rol')
        self.assertEqual(g.clock, before + 4)
        self.assertEqual(g.last_recall[node], (before+1, CONTROL_ID['appendOldest']))
        self.assertEqual(g.last[node], g.clock)
        self.assertEqual(g.use[node], 2)
        self.assertEqual(g.activation_use[node], 0)
        self.assertIn(node, g._sources)
        self.assertIn(f"write #{node} b'rol'", r.activation_log)
        self.assertNotEqual(r._oldest(literals=True), node)
        g.boundary()
        self.assertNotEqual(r._oldest(literals=True), node)

    def test_novel_writer_uses_live_access_even_with_cached_novelty(self):
        from src.world_model.novelty import retrieval_novelty
        r = self.reader()
        g = r.graph
        g.promote(b'pea', 'sleep_chunks')
        pea = g.literal[b'pea']
        cache = {pea: 1., 90: .4}
        with (patch.object(g, 'potentials', return_value={pea: 1., 90: .1}),
             patch('src.world_model.novelty.effective_novelty', return_value=cache)):
            self.run_controls(r, 'appendNovel', 'appendNovel')
            self.assertEqual(r.buffer, b'peaZ')
            self.assertEqual(g.use[pea], 1)
            self.assertEqual(cache[pea], 1.)
            g.clock = g.last_access(pea) + g.memory.half_life
            rate = g.memory.rates[g.memory.slot[pea]]
            self.assertAlmostEqual(retrieval_novelty(g, pea, 1.), 1.-rate**g.memory.half_life)
            self.assertEqual(r.apply(CONTROL_ID['appendNovel']), b'pea')

    def test_writer_cannot_sustain_its_own_recall(self):
        r = self.reader()
        g = r.graph
        writer = CONTROL_ID['appendPotential']
        g.fire(writer, recall={0: 1.})
        g.fire(writer, recall={0: 1.})
        self.assertLess(g.induced[0][0], 1.)
        self.assertEqual(g.last_access(0), g.clock)
        self.assertEqual(g.use[0], 0)
        self.assertNotIn(0, g._sources)

    def test_emission_is_internal_and_does_not_retroactively_confirm(self):
        r = self.reader()
        g = r.graph
        g.connect(65,1,66)
        g.activate(65, external=True)
        before = g.stats['external_bytes']
        self.run_controls(r,'appendPotential')
        self.assertEqual(r.buffer,b'B')
        self.assertEqual(g.rows[65,1][66][5:], [1,0])
        self.assertEqual(g.use[66],1)
        self.assertEqual(g.activity(66),1.)
        self.assertIn(66,g.rows[CONTROL_ID['appendPotential'],1])
        self.assertEqual(g.stats['external_bytes'],before)
        self.assertEqual(g.stats['output_ticks'],1)

    def test_emitted_sequence_preserves_order_and_only_external_input_earns_credit(self):
        for page in ('upper','library'):
            g = PotentialGraph(seed=13)
            r = Reader(g, Page(page), streaming=True)
            writer = CONTROL_ID['appendCompound']
            g.promote(b'ABB', 'sleep_chunks')
            g.connect(writer,1,65)
            g.connect(65,1,66)
            g.connect(66,1,66)
            with patch.object(r,'_write',return_value=g.literal[b'ABB']):
                self.run_controls(r,'appendCompound')
            self.assertEqual(r.raw,b'S')
            self.assertEqual(r.buffer,b'ABB')
            self.assertEqual(g.stats['actions'],1)
            self.assertEqual(g.stats['external_bytes'],1)
            self.assertEqual(g.stats['output_ticks'],3)
            self.assertEqual(g.stats['byte_trials'],0)
            self.assertEqual(g.stats['reverse_mass'],0)
            self.assertEqual(g.stats['novelty_direct'],0)
            self.assertEqual(g.use[66],2)
            self.assertEqual(g.use[g.literal[b'ABB']],1)
            self.assertEqual(g.rows[writer,1][65][6],1)
            self.assertEqual(g.rows[66,1][66][6],1)
            self.assertEqual(g.impulse_clock,2)
            self.assertIn(b'BB',g.literal)
            self.run_controls(r,'submit')
            self.assertIn(SUBMIT,g.rows[66,1])

    def test_different_written_bytes_learn_distinct_submit_paths(self):
        for b in (68,120):
            r = self.reader()
            g = r.graph
            prior_mass = g.stats['reverse_mass']
            with patch.object(r,'_write',return_value=b):
                self.run_controls(r,'appendRandom')
            self.assertEqual(g.stats['reverse_mass'],prior_mass)
            self.run_controls(r,'submit')
            self.assertIn(b,g.rows[CONTROL_ID['appendRandom'],1])
            self.assertIn(SUBMIT,g.rows[b,1])

    def test_last_byte_never_reads_context(self):
        r = self.reader()
        self.assertIn(CONTROL_ID['keepLast'],r.blocked())
        r.apply(CONTROL_ID['keepLast'])
        self.assertFalse(r.buffer)
        for n in ('writeText','writeByte','writeTop','focusSpan','selectRandom'):
            self.assertIn(CONTROL_ID[n],INACTIVE_CONTROLS)

    def test_link_focus_does_not_execute_or_recall_controls(self):
        r = self.reader()
        g = r.graph
        r.buffer.extend(b'A')
        g.connect(65,1,SUBMIT)
        before = g.use[SUBMIT]
        self.run_controls(r, 'spreadForward')
        self.assertGreater(g.focus[SUBMIT], 0)
        self.assertNotIn(SUBMIT, g.induced)
        self.assertEqual(g.use[SUBMIT], before)
        self.assertFalse(r.env.sent)
        self.assertEqual(r.buffer, b'A')

    def test_recent_and_binary_edits(self):
        r = self.reader()
        g = r.graph
        g.activate(0, external=True)
        g.induced[65] = (1., g.clock)
        g.attenuation[0] = 1.
        self.assertEqual(r.apply(CONTROL_ID['appendRecent']), b'\x00')
        r.buffer.extend(b'\xffA\x00')
        self.run_controls(r, 'reverse', 'removeFirst')
        self.assertEqual(r.buffer, b'A\xff')
        self.run_controls(r, 'removeFirst')
        for name in ('removeFirst','reverse'):
            self.assertIn(CONTROL_ID[name], r.blocked())

    def test_empty_retrieval_is_counted(self):
        r = self.reader()
        r.graph.boundary()
        self.assertEqual(r.apply(CONTROL_ID['appendActive']), b'')
        self.assertEqual(r.graph.stats['no_effect_appendActive'], 1)

    def test_binary(self):
        r = self.reader()
        r.buffer.extend(bytes([255,122,0]))
        self.run_controls(r,'keepFirst')
        self.assertEqual(r.buffer,bytes([255]))
        r.buffer.extend(bytes([122,0]))
        self.run_controls(r,'keepLast')
        self.assertEqual(r.buffer,bytes([0]))
        self.run_controls(r,'backspace')
        self.assertFalse(r.buffer)

    def test_association_never_executes_or_overrides_byte(self):
        from scripts.graph_stages import INSTRUCTIONS
        for page, expected in [('digit', b'9'), ('letter', b'z'), ('upper', b'Z')]:
            r = self.reader(page)
            g = r.graph
            g.promote((32,1,expected[0]), 'sleep_events')
            r.feed(INSTRUCTIONS[page].encode(), external=True)
            self.assertIn(g.next_id-1, g._tick_active)
            r.raw = b'decoy'
            self.run_controls(r,'appendActive','submit')
            self.assertEqual(r.env.sent,[expected])

    def test_recall_does_not_confirm_forecasts(self):
        r = self.reader()
        g = r.graph
        g.connect(65,1,66)
        g.activate(65, external=True)
        g.fire(SCAN, recall=(66,))
        self.assertEqual(g.rows[65,1][66][5:], [1,0])
        self.assertEqual(g.use[66], 0)
        self.assertEqual(g.activity(66),1.)
        self.assertNotIn(66, g._tick_active)
        self.assertNotIn(66, g._sources)

    def test_dispatch(self):
        for action in (CONTROLS[i] for i in ACTIVE_CONTROLS):
            with self.subTest(action=action):
                r = self.reader()
                r.buffer.extend(b'Abc')
                r.options=b'bookaxz'
                self.run_controls(r, action)
                self.assertEqual(r.graph.stats[action],1)

    def test_compact_selection(self):
        g = PotentialGraph(seed=9, spontaneous=1)
        self.assertEqual(len(set(ACTIVE_CONTROLS)),len(ACTIVE_CONTROLS))
        g.clock = 1000
        with patch.object(g, 'potentials', side_effect=lambda: {CONTROL_ID['probe']:10000, 65:1}):
            for _ in range(100):
                self.assertIn(g.select(), ACTIVE_CONTROLS)
            g.spontaneous = 0
            self.assertIn(g.select(), ACTIVE_CONTROLS)

    def test_noise_exploration(self):
        """Controls with forward signal fire organically; noise breaks ties."""
        g = PotentialGraph(seed=1, spontaneous=0.15, half_life=16)
        # Train: text -> scan -> submit pattern.
        for _ in range(20):
            g.boundary()
            for byte in b'hello world':
                g.activate(byte, external=True)
            g.fire(SCAN)
            g.fire(SUBMIT)
        g.boundary()
        for byte in b'hello world':
            g.activate(byte, external=True)
        fired = set()
        for _ in range(100):
            i = g.select()
            g.fire(i)
            if i in CONTROLS:
                fired.add(i)
        # Controls with trained edges fire organically.
        self.assertGreater(len(fired), 0)

    def test_directed_staging(self):
        r = self.reader()
        g = r.graph
        g.connect(65,1,66)
        r.buffer.extend(b'A')
        self.run_controls(r,'appendConnected')
        self.assertEqual(r.buffer,b'AB')
        self.run_controls(r,'keepLast','appendPrevious')
        self.assertEqual(r.buffer,b'BA')

    def test_wave_and_band(self):
        r = self.reader()
        g = r.graph
        self.run_controls(r,'scanNewer')
        self.assertTrue(g.induced)
        self.assertLessEqual(len(g.induced),32)
        for name in ('pulsePairs','pulseWave'):
            self.assertIn(CONTROL_ID[name], INACTIVE_CONTROLS)
            with self.assertRaises(ValueError):
                r.apply(CONTROL_ID[name])

    def test_sleep_trim_rates(self):
        g = PotentialGraph()
        for i in range(400):
            g.promote(i.to_bytes(2, 'big'), 'sleep_chunks')
        for i in range(1, 200):  # start at 1 to avoid self-edge 0->0
            g.connect(0, 1, i)
        g.sleep()
        self.assertEqual(g.stats['removed'], 40)
        self.assertEqual(g.stats['edges_trimmed'], 40)
        self.assertEqual(g.links, 159)
        # Verify stale edges get trimmed: weakest edge is removed each cycle.
        for i in range(200, 210):
            g.rows[0, 1][i] = [0.01, 0.01, 0.0, 0.0]  # already stale
            g.links += 1
        g.sleep()
        self.assertEqual(g.stats['edges_trimmed'], 74)

    def test_sleep_preserves_controls(self):
        r = self.reader()
        for _ in range(300):
            r.step()
        r.graph.sleep()
        self.assertTrue(set(ACTIVE_CONTROLS).issubset(r.graph.last))
        self.assertTrue(INACTIVE_CONTROLS.isdisjoint(r.graph.last))
        self.assertEqual(r.graph.stats['actions'],300)


class IntegratedControls(unittest.TestCase):
    def setUp(self):
        from scripts.graph_metrics import SelectionMetrics
        self.g = PotentialGraph(seed=7)
        self.reader = Reader(self.g, Page('N'), SelectionMetrics({}, 'training'))

    def step(self, name):
        with patch.object(self.g, 'select', return_value=CONTROL_ID[name]):
            self.reader.step()

    def test_no_synthetic_state_nodes(self):
        from src.world_model.potential import STATE_NODES
        self.step('appendActive')
        self.assertEqual(self.reader.buffer,b'.')
        self.assertTrue(STATE_NODES.keys().isdisjoint(self.g.last))
        self.assertTrue(STATE_NODES.keys().isdisjoint(self.g._sources))

    def test_activation_manipulation(self):
        g = self.g
        self.reader.buffer.extend(b'AB')
        tick = g.clock
        self.step('decompose')
        self.assertEqual(g.clock, tick+1)
        for byte in b'AB':
            self.assertEqual(g.activity(byte),1.)
        self.reader.buffer[:] = b'A'
        self.step('isolate')
        self.assertLess(g.activity(66),g.activity(65))
        self.assertEqual(self.reader.buffer,b'A')

    def test_spread_and_boost_are_induced(self):
        g = self.g
        g.boundary()
        g.connect(65, 1, 66)
        g.connect(65, 2, 67)
        g.activate(65)
        self.step('spread')
        self.assertEqual(g.activity(66), 1.)
        self.assertAlmostEqual(g.activity(67), 7/13)
        old = g._sources[65]
        with patch.object(g.random, 'choice', return_value=65):
            self.step('boostRandom')
        self.assertEqual(g._sources[65], old)
        self.assertEqual(g.activity(65), 1.)

    def test_writers_share_scores_and_random_byte_is_one_byte(self):
        g = self.g
        g.promote(b'abc', 'sleep_chunks')
        seq = g.next_id-1
        g.activate(seq)
        g.activate(122)
        before = {}
        g.memory.candidates(g, (), INACTIVE_CONTROLS, ACTIVE_CONTROLS, before)
        with patch('numpy.random.random', side_effect=AssertionError('unexpected noise')):
            scores = g.potentials()
            self.assertTrue(all(scores[n] == v for n,v in before.items()))
            with patch.object(g,'potentials',return_value={seq:.9, 65:1., 66:.2}):
                self.assertEqual(self.reader.apply(CONTROL_ID['appendCompound']),b'abc')
                self.assertEqual(self.reader.apply(CONTROL_ID['appendPotential']),b'A')
                self.assertEqual(len(self.reader.apply(CONTROL_ID['appendRandom'])), 1)
