"""Exercise graph-only controls without a live worker or training writes."""
import unittest
from unittest.mock import patch

from src.environments.graph_reading import Reader
from src.world_model.potential import CONTROLS, CONTROL_ID, PotentialGraph, SUBMIT, ACTIVE_CONTROLS, INACTIVE_CONTROLS


class Page:
    def __init__(self, name):
        self.page = name
        self.sent = []

    def read(self):
        return b'Submit X.'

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

    def test_spike_attribution(self):
        g = PotentialGraph(seed=1, spontaneous=1)
        g.clock=1000
        with patch.object(g, 'potentials', side_effect=lambda: {65:1}):
            for _ in range(100):
                g.fire(g.select())
        assisted=sum(g.stats['assisted_'+name] for name in CONTROLS.values())
        self.assertGreater(assisted,0)
        self.assertEqual(assisted,g.stats['spike_changes'])
        total_ctrl=sum(g.stats[k] for k in CONTROLS.values())
        self.assertLessEqual(assisted,total_ctrl)
        # After boundary, potentials path is used (no _sources).
        # One organic submit selection adds 1 to submit count.
        g.spontaneous=0
        g.boundary()
        pre_submit = g.stats['submit']
        pre_assisted = g.stats.get('assisted_submit', 0)
        with patch.object(g,'potentials',return_value={SUBMIT:1}):
            g.fire(g.select())
        self.assertEqual(g.stats['submit'], pre_submit + 1)
        self.assertEqual(g.stats.get('assisted_submit', 0), pre_assisted)

    def test_focus_earlier_span(self):
        r = self.reader('containsN')
        with patch.object(r.graph.random,'randrange',return_value=3):
            self.run_controls(r,'focusSpan')
        self.assertEqual(r.staged,b'ub')
        self.assertFalse(r.buffer)
        self.run_controls(r,'lastByte','appendText','submit')
        self.assertEqual(r.env.sent,[b'b'])
        self.assertEqual(r.graph.stats['containsn_submitted'],1)
        r.staged = b'AN'
        self.run_controls(r,'appendText','submit')
        self.assertEqual(r.graph.stats['containsn_contains'],1)
        self.assertEqual(r.graph.stats['containsn_correct'],0)

    def test_sleep_trim_rates(self):
        g = PotentialGraph()
        for i in range(400):
            g.promote(i.to_bytes(2, 'big'), 'sleep_chunks')
        for i in range(1, 200):  # start at 1 to avoid self-edge 0->0
            g.connect(0, 1, i)
        g.sleep()
        self.assertEqual(g.stats['removed'], 2)
        # Per-node trim removes at least 1 edge per source (the weakest).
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
