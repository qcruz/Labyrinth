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
        """First tier starts with 10 seen slots."""
        r = self.make()
        s = r.env.state
        self.assertEqual(s['stage'], 'control')
        self.assertEqual(len(s['slots']), SLOTS_PER_TIER)
        self.assertEqual(len(s['seen']), SLOTS_PER_TIER)
        self.assertEqual(len(s['passed']), 0)

    def test_correct_answer_new_slot(self):
        """Correct answer creates a new slot with fresh text."""
        r = self.make()
        s = r.env.state
        old_current = s['current']
        old_slot_count = len(s['slots'])
        # Control stage: any submit passes.
        self.steps(r, 'submit')
        self.assertIn(old_current, s['passed'])
        self.assertEqual(len(s['slots']), old_slot_count + 1)
        self.assertNotEqual(s['current'], old_current)

    def test_wrong_answer_returns_to_seen(self):
        """Wrong answer jumps to a random seen slot."""
        r = self.make(stage='NEXT')
        s = r.env.state
        seen_before = list(s['seen'])
        # Submit empty — wrong for NEXT stage (needs b'NEXT').
        self.steps(r, 'submit')
        # Current should be in the seen pool.
        self.assertIn(s['current'], seen_before)

    def test_tier_advancement(self):
        """Passing all 10 required slots advances to next tier."""
        r = self.make()
        s = r.env.state
        self.assertEqual(s['stage'], 'control')
        # Pass all 10 required slots.
        required = [sl['id'] for sl in s['slots'] if sl.get('required')]
        self.assertEqual(len(required), SLOTS_PER_TIER)
        for sid in required:
            s['current'] = sid
            r.env.move(SUBMIT, b'x')
        self.assertEqual(s['stage'], 'submit')
        self.assertEqual(s['wins'], 0)
        # New tier's required slots should exist.
        new_required = [sl['id'] for sl in s['slots']
                        if sl['tier'] == 'submit' and sl.get('required')]
        self.assertEqual(len(new_required), SLOTS_PER_TIER)

    def test_review_correct_no_advance(self):
        """Correct answer on already-passed slot doesn't count toward advancement."""
        r = self.make()
        s = r.env.state
        # Pass one slot.
        first = s['current']
        r.env.move(SUBMIT, b'x')
        self.assertEqual(s['wins'], 1)
        # Re-answer the same slot (now passed).
        s['current'] = first
        r.env.move(SUBMIT, b'x')
        # Wins should NOT increase.
        self.assertEqual(s['wins'], 1)
        # But a new slot with fresh text should be created.
        self.assertNotEqual(s['current'], first)

    def test_byte_escape_skips(self):
        """Non-control activation triggers skip to next question."""
        r = self.make()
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
        for tier_idx in range(3):  # control -> submit -> write
            required = [sl['id'] for sl in s['slots']
                        if sl['tier'] == s['stage'] and sl.get('required')]
            for sid in required:
                s['current'] = sid
                r.env.move(SUBMIT, b'x')
        self.assertEqual(s['stage'], 'nonempty')
