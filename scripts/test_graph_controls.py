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

    def test_stage_and_submit(self):
        for page in ('N','library'):
            r = self.reader(page)
            self.run_controls(r, 'writeText','decompose')
            self.assertEqual(r.staged,r.raw)
            self.assertEqual(set(r.graph.focus),set(r.raw))
            with patch.object(r.graph.random,'choice',return_value=ord('X')):
                self.run_controls(r,'isolate')
            self.assertEqual(r.staged,b'X')
            self.assertFalse(r.buffer)
            self.run_controls(r,'appendText','submit')
            self.assertEqual(r.env.sent,[b'X'])
            self.assertFalse(r.buffer or r.staged or r.undo)

    def test_binary(self):
        r = self.reader()
        r.staged = b'\xffz\x00'
        self.run_controls(r,'firstByte','writeByte')
        r.staged = b'\xffz\x00'
        self.run_controls(r,'lastByte','appendText')
        self.assertEqual(r.buffer,b'\xff\x00')
        self.run_controls(r,'clearText','rewind','backspace','space','lineBreak')
        self.assertEqual(r.buffer,b'\xff \n')

    def test_event_is_data(self):
        r = self.reader()
        g = r.graph
        g.promote((65,1,SUBMIT),'sleep_events')
        g.promote((g.next_id-1,2,66),'sleep_events')
        g.fire(g.next_id-1)
        self.run_controls(r,'decompose')
        self.assertEqual(r.staged,b'AB')
        self.assertFalse(r.env.sent or r.buffer)
        self.assertEqual(g.stats['submit'],0)

    def test_rephrase_with_compound_neighbor(self):
        r = self.reader()
        g = r.graph
        compound = g.literal[r.raw]
        self.assertGreater(compound, 255)
        r.buffer.extend(b'AB')
        for src in r.buffer:
            g.connect(src, 1, compound)
            g.connect(src, 1, ord('A'))
        self.run_controls(r, 'rephrase')
        self.assertIn(compound, g.focus)
        self.assertNotIn(ord('A'), g.focus)

    def test_dispatch(self):
        for action in CONTROLS.values():
            with self.subTest(action=action):
                r = self.reader()
                r.staged=b'ABC'
                r.buffer.extend(b'Abc')
                r.options=b'bookaxz'
                self.run_controls(r, action)
                self.assertEqual(r.graph.stats[action],1)

    def test_compact_selection(self):
        g = PotentialGraph(seed=9, spontaneous=1)
        self.assertEqual(len(set(ACTIVE_CONTROLS)),20)
        g.clock = 1000
        with patch.object(g, 'potentials', side_effect=lambda: {CONTROL_ID['probe']:10000, 65:1}):
            for _ in range(100):
                self.assertNotIn(g.select(), INACTIVE_CONTROLS)
            g.spontaneous = 0
            self.assertEqual(g.select(),65)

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

    def test_focus_earlier_span(self):
        r = self.reader('containsN')
        with patch.object(r.graph.random,'randrange',return_value=3):
            self.run_controls(r,'focusSpan')
        self.assertEqual(r.staged,b'ub')
        self.assertFalse(r.buffer)
        self.run_controls(r,'lastByte','appendText','submit')
        self.assertEqual(r.env.sent,[b'b'])
        from scripts.graph_stages import accepts
        self.assertEqual(r.graph.stats['submit_attempts'],1)
        self.assertFalse(accepts(r.env.page, r.env.sent[-1], b''))
        r.staged = b'AN'
        self.run_controls(r,'appendText','submit')
        self.assertEqual(r.env.sent[-1], b'AN')
        self.assertTrue(accepts(r.env.page, r.env.sent[-1], b''))
        self.assertFalse(accepts('N', r.env.sent[-1], b''))

    def test_sleep_trim_rates(self):
        g = PotentialGraph()
        for i in range(400):
            g.promote(i.to_bytes(2, 'big'), 'sleep_chunks')
        for i in range(1, 200):  # start at 1 to avoid self-edge 0->0
            g.connect(0, 1, i)
        g.sleep()
        self.assertEqual(g.stats['removed'], 2)
        # 0.5% of 199 rounds to one edge (the weakest).
        self.assertEqual(g.stats['edges_trimmed'], 1)
        self.assertEqual(g.links, 198)
        # Verify stale edges get trimmed: weakest edge is removed each cycle.
        for i in range(200, 210):
            g.rows[0, 1][i] = [0.01, 0.01, 0.0, 0.0]  # already stale
            g.links += 1
        g.sleep()
        # Stale edge is the weakest, so it gets trimmed first (1 per cycle).
        self.assertGreater(g.stats['edges_trimmed'], 1)

    def test_sleep_preserves_controls(self):
        r = self.reader()
        for _ in range(300):
            r.step()
        r.graph.sleep()
        self.assertTrue(set(CONTROLS).issubset(r.graph.last))
        self.assertEqual(r.graph.stats['actions'],300)


class IntegratedControls(unittest.TestCase):
    def setUp(self):
        from scripts.graph_metrics import SelectionMetrics
        self.g = PotentialGraph(seed=7)
        self.reader = Reader(self.g, Page('N'), SelectionMetrics({}, 'training'))

    def step(self, name):
        with patch.object(self.g, 'select', return_value=CONTROL_ID[name]):
            self.reader.step()

    def test_state_is_context_only(self):
        from src.world_model.potential import (STATE_NODES, BUFFER_EMPTY, STAGED_EMPTY,
                                               BUFFER_NONEMPTY, STAGED_NONEMPTY)
        g = self.g
        self.assertEqual(set(g._sources) & STATE_NODES.keys(), {BUFFER_EMPTY, STAGED_EMPTY})
        tick = g.clock
        self.step('lastByte')
        self.assertEqual(g.clock, tick+1)
        self.assertEqual(set(g._sources) & STATE_NODES.keys(), {BUFFER_EMPTY, STAGED_NONEMPTY})
        self.assertIn(CONTROL_ID['lastByte'], g.rows[STAGED_EMPTY, 1])
        self.step('appendText')
        self.assertEqual(bytes(self.reader.buffer), b'.')
        self.assertEqual(set(g._sources) & STATE_NODES.keys(), {BUFFER_NONEMPTY, STAGED_EMPTY})
        self.assertEqual(g.stats['external_bytes'], len(self.reader.raw))
        before = {}
        g.memory.candidates(g, (), INACTIVE_CONTROLS, ACTIVE_CONTROLS, before)
        self.assertFalse(set(before) & STATE_NODES.keys())
        g.sleep()
        self.assertTrue(STATE_NODES.keys() <= g.last.keys())

    def test_activation_manipulation(self):
        g = self.g
        self.step('gate')
        self.assertNotIn(ord('S'), g._sources)
        self.assertIn(ord('.'), g._sources)
        self.reader.staged = b'AB'
        tick = g.clock
        self.step('decompose')
        self.assertEqual(g.clock, tick+1)
        for byte in b'AB':
            self.assertEqual(g.memory.activation[g.memory.slot[byte]], 1.)
        with patch.object(g.random, 'choice', return_value=65):
            self.step('isolate')
        self.assertEqual(g.memory.activation[g.memory.slot[66]], 0.)
        self.assertEqual(g.memory.activation[g.memory.slot[65]], 1.)
        self.assertEqual(self.reader.staged, b'A')
        self.assertFalse(self.reader.buffer)

    def test_spread_and_promote_are_observable(self):
        g = self.g
        g.connect(65, 1, 66)
        g.activate(65)
        self.step('spread')
        self.assertIn(66, g._tick_active)
        self.assertEqual(g.memory.activation[g.memory.slot[66]], 1.)
        with patch.object(g.random, 'choice', return_value=65):
            self.step('promoteRandom')
        self.assertEqual(g._sources[65], g.clock)
        self.assertEqual(g.memory.activation[g.memory.slot[65]], 1.)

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
                self.assertEqual(self.reader.apply(CONTROL_ID['writeSequence']), b'abc')
                self.assertEqual(self.reader.apply(CONTROL_ID['writeTop']), b'A')
                self.assertEqual(len(self.reader.apply(CONTROL_ID['selectRandom'])), 1)
