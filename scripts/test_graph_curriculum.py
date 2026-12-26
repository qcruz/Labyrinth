"""Scripted control checks for the tiered curriculum system."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import CONTROL_ID, PotentialGraph, SUBMIT
from scripts.graph_stages import TIERS, SLOTS_PER_TIER, accepts


class Walkthrough(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'tiny.json'
        self.path.write_text(json.dumps({'questions':[
            dict(id=str(i),context_tokens='what is 14 times 9'.split(),answer='126')
            for i in range(50)]}))

    def make(self, stage='control'):
        e = Factoids(dict(stage=stage), self.path)
        e.rng.seed(5)
        return Reader(PotentialGraph(seed=7), e)

    def steps(self, r, *names):
        for name in names:
            i = CONTROL_ID[name]
            with patch.object(r.graph, 'select', return_value=i):
                r.step()

    def copy_visible(self, r, data):
        start = r.raw.index(data)
        for offset in range(len(data)):
            with patch.object(r.graph.random, 'randrange', return_value=start+offset+1):
                self.steps(r, 'focusSpan')
            self.steps(r, 'lastByte', 'appendText')

    def test_tier_init(self):
        env = self.make().env
        self.assertEqual(env.page, 'control')
        self.assertEqual(env.state['seen'], [('control', 0)])
        self.assertEqual(env.state['wins'], 0)

    def test_correct_answer_new_question(self):
        r = self.make()
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['current'], ['control', 1])
        self.assertEqual(r.env.state['wins'], 1)

    def test_wrong_answer_returns_to_seen(self):
        r = self.make('NEXT')
        r.env.move(SUBMIT, b'NEXT')
        self.steps(r, 'submit')
        self.assertEqual(r.env.state['current'], ['NEXT', 0])
        # A JSON round trip turns tuple entries into lists.
        restored = Factoids(json.loads(json.dumps(r.env.state)), self.path)
        restored.skip()
        self.assertEqual(restored.state['current'], ['NEXT', 1])

    def test_unique_passes_survive_resume_and_reviews(self):
        env = self.make().env
        first = env.state['current']
        env.move(SUBMIT, b'')
        restored = Factoids(json.loads(json.dumps(env.state)), self.path)
        second = restored.state['current']
        restored.state['current'] = first
        restored.move(SUBMIT, b'')
        self.assertEqual(len(restored.state['passed_ids']), 1)
        restored.state['current'] = second
        restored.move(SUBMIT, b'')
        self.assertEqual(len(restored.state['passed_ids']), 2)

    def test_tier_advancement(self):
        env = self.make().env
        for _ in range(SLOTS_PER_TIER):
            env.move(SUBMIT, b'x')
        self.assertEqual(env.page, 'submit')
        self.assertEqual(env.state['wins'], 0)

    def test_review_correct_no_advance(self):
        env = self.make().env
        for _ in range(SLOTS_PER_TIER):
            env.move(SUBMIT, b'x')
        env.skip()
        self.assertEqual(env.page, 'control')
        self.assertEqual(env.move(SUBMIT, b'x'), 'passes')
        self.assertEqual(env.state['wins'], 0)
        self.assertEqual(env.page, 'submit')

    def test_byte_escape_skips(self):
        """Non-control activation triggers skip to next question."""
        r = self.make()
        r.env.move(SUBMIT, b'N')
        r.observe()
        s = r.env.state
        old_current = s['current']
        # Force a raw byte selection.
        with patch.object(r.graph, 'select', return_value=65):  # 'A'
            r.step()
        self.assertNotEqual(s['current'], old_current)
        self.assertEqual(r.graph.stats['byte_answers'], 1)

    def test_step_cap_forces_submit(self):
        """After STEP_CAP controls, a forced submit occurs."""
        from src.environments.graph_reading import STEP_CAP
        r = self.make(stage='N')
        r.env.move(SUBMIT, b'N')
        r.observe()
        s = r.env.state
        old_current = s['current']
        # Fire STEP_CAP controls (scan is harmless).
        for _ in range(STEP_CAP):
            with patch.object(r.graph, 'select', return_value=CONTROL_ID['scan']):
                r.step()
        # Should have forced a submit and moved on.
        self.assertNotEqual(s['current'], old_current)
        self.assertEqual(r.graph.stats['forced_submits'], 1)

    def test_no_blocked_controls(self):
        """All controls are always selectable (never blocked)."""
        r = self.make()
        self.assertEqual(r.blocked(), set())

    def test_accepts(self):
        """Acceptance logic for each stage type."""
        self.assertTrue(accepts('control', b'', b''))
        self.assertTrue(accepts('submit', b'', b''))
        self.assertTrue(accepts('write', b'x', b''))
        self.assertFalse(accepts('write', b'', b''))
        self.assertTrue(accepts('nonempty', b'x', b''))
        self.assertFalse(accepts('nonempty', b'', b''))
        self.assertTrue(accepts('byte', b'x', b''))
        self.assertFalse(accepts('byte', b'xx', b''))
        self.assertTrue(accepts('multibyte', b'xx', b''))
        self.assertFalse(accepts('multibyte', b'x', b''))
        self.assertTrue(accepts('digit', b'5', b''))
        self.assertFalse(accepts('digit', b'a', b''))
        self.assertTrue(accepts('letter', b'a', b''))
        self.assertFalse(accepts('letter', b'5', b''))
        self.assertTrue(accepts('upper', b'A', b''))
        self.assertFalse(accepts('upper', b'a', b''))
        self.assertTrue(accepts('containsUpper', b'xAy', b''))
        self.assertFalse(accepts('containsUpper', b'xy', b''))
        self.assertTrue(accepts('containsN', b'xNy', b''))
        self.assertFalse(accepts('containsN', b'xy', b''))
        self.assertTrue(accepts('N', b'N', b''))
        self.assertTrue(accepts('NE', b'NE', b''))
        self.assertTrue(accepts('NEX', b'NEX', b''))
        self.assertTrue(accepts('NEXT', b'NEXT', b''))
        self.assertFalse(accepts('NEXT', b'NEX', b''))
        # Copy and hidden stages.
        self.assertTrue(accepts('copy1', b'1', b'126'))
        self.assertTrue(accepts('copy2', b'12', b'126'))
        self.assertTrue(accepts('copyAnswer', b'126', b'126'))
        self.assertTrue(accepts('predict1', b'1', b'126'))
        self.assertFalse(accepts('answer', b'\xc3', 'é'.encode()))

    def test_short_and_binary_prefix(self):
        for stage in ('copy2', 'predict2', 'answer'):
            self.assertTrue(accepts(stage, b'B', b'B'))
        self.assertTrue(accepts('predict1', b'\xc3', 'é'.encode()))
        self.assertFalse(accepts('answer', b'\xc3', 'é'.encode()))

    def test_seen_pool_grows(self):
        """Seen pool grows as new slots are created."""
        r = self.make()
        s = r.env.state
        initial_seen = len(s['seen'])
        # Pass a slot — creates a new one which enters seen.
        self.steps(r, 'submit')
        self.assertEqual(len(s['seen']), initial_seen + 1)

    def test_full_tier_progression(self):
        """Can advance through multiple tiers."""
        r = self.make()
        s = r.env.state
        for stage in TIERS[:3]:
            self.assertEqual(r.env.page, stage)
            for _ in range(SLOTS_PER_TIER):
                r.env.move(SUBMIT, b'x')
        self.assertEqual(s['stage'], 'nonempty')

    def test_ranges(self):
        env = self.make('upper').env
        for stage, first, last, bad, following in [
                ('upper', b'A', b'Z', b'a', 'A-N'),
                ('A-N', b'A', b'N', b'O', 'M-Z'),
                ('M-Z', b'M', b'Z', b'L', 'N')]:
            self.assertEqual(env.page, stage)
            self.assertTrue(accepts(stage, first, b''))
            self.assertTrue(accepts(stage, last, b''))
            for invalid in (b'', bad, b'n', b'NN', b'N '):
                self.assertFalse(accepts(stage, invalid, b''))
            for _ in range(SLOTS_PER_TIER):
                self.assertEqual(env.move(SUBMIT, b'N'), 'passes')
            self.assertEqual(env.page, following)

    def test_exact_n_and_review_results(self):
        r = self.make('N')
        self.steps(r, 'scan')
        self.assertIsNone(r.last_submit)
        self.assertEqual(r.env.state['wins'], 0)
        r.buffer.extend(b'N ')
        self.steps(r, 'submit')
        self.assertIn('miss', r.last_result)
        self.assertEqual(r.env.state['wins'], 0)
        r.buffer.extend(b'N')
        self.steps(r, 'submit')
        self.assertIn('tier win', r.last_result)
        r.env.state['current'] = ['upper', 2]
        r.observe()
        r.buffer.extend(b'N')
        self.steps(r, 'submit')
        self.assertIn('review pass', r.last_result)
        self.assertEqual(r.graph.stats['submit_correct'], 2)
        self.assertEqual(r.env.state['wins'], 1)

    def test_resume_past_ranges(self):
        from scripts.graph_stages import curriculum
        s = dict(stage='N', wins=2, legacy_ranges=True)
        env = Factoids(s, self.path)
        self.assertEqual(curriculum(s).index(s['stage'])*10+s['wins'], 72)
        for _ in range(8):
            env.move(SUBMIT, b'N')
        self.assertEqual(env.page, 'NE')
