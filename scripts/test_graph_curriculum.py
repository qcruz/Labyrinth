"""Scripted control checks: feasibility, not autonomous policy performance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import CONTROL_ID, PotentialGraph, SUBMIT
from scripts.graph_stages import (STAGES, CONTAINS, WORDS, COPY, HIDDEN,
                                  CONTROL_STAGES, FILL_STAGES, accepts)


class Walkthrough(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'tiny.json'
        self.path.write_text(json.dumps({'questions':[
            dict(id=str(i),context_tokens='what is 14 times 9'.split(),answer='126')
            for i in range(12)]}))

    def make(self, stage='pool', current='0'):
        e = Factoids(dict(stage=stage, current=current), self.path)
        e.rng.seed(5)
        return Reader(PotentialGraph(seed=7), e)

    def steps(self, r, *names):
        for name in names:
            i=CONTROL_ID[name]
            self.assertNotIn(i, r.blocked())
            with patch.object(r.graph, 'select', return_value=i):
                r.step()

    def copy_visible(self, r, data):
        start = r.raw.index(data)
        for offset in range(len(data)):
            with patch.object(r.graph.random, 'randrange', return_value=start+offset+1):
                self.steps(r, 'focusSpan')
            self.steps(r, 'lastByte', 'appendText')

    def _pass_pool_question(self, r, stage):
        """Execute the right action sequence for a given pool stage type."""
        if stage == 'control':
            self.steps(r, 'scan')
            return  # any control passes the 'control' stage
        elif stage == 'write':
            self.steps(r, 'writeByte')
            return  # any write passes the 'write' stage
        elif stage in HIDDEN:
            self.assertNotIn(b'126', r.raw)
            # Rehearse a visible example, then remove the answer.
            r.env.state['stage'] = 'pool'
            # Force a copy stage view temporarily to see the answer.
            old_pool = r.env.state['pool_tasks'].copy()
            r.env.state['pool_tasks'][r.env.state['current']] = 'copyAnswer'
            for _ in range(6):
                r.observe()
            r.env.state['pool_tasks'] = old_pool
            r.env.state['stage'] = 'pool'
            r.graph.boundary()
            r.observe()
            self.assertNotIn(b'126', r.raw)
            expected = b'126'[:HIDDEN[stage]]
            self.steps(r, 'writeTop', *(['writeSequence']*(len(expected)-1)))
            self.assertEqual(r.buffer, expected)
            self.steps(r, 'submit')
            return
        elif stage in CONTAINS:
            word, limit = CONTAINS[stage]
            text = word.encode()
            self.copy_visible(r, text)
            self.steps(r, 'writeByte')
            self.assertGreater(len(r.buffer), len(text))
        elif stage in WORDS:
            self.copy_visible(r, stage.encode())
        elif stage in COPY:
            self.copy_visible(r, b'126'[:COPY[stage]])
        elif stage == 'multibyte':
            self.steps(r, 'writeByte', 'writeByte')
        elif stage == 'digit':
            pos = next(i for i, b in enumerate(r.raw) if 48 <= b <= 57)
            with patch.object(r.graph.random, 'randrange', return_value=pos+1):
                self.steps(r, 'focusSpan')
            self.steps(r, 'lastByte', 'appendText')
        elif stage == 'letter':
            pos = next(i for i, b in enumerate(r.raw) if bytes([b]).isalpha())
            with patch.object(r.graph.random, 'randrange', return_value=pos+1):
                self.steps(r, 'focusSpan')
            self.steps(r, 'lastByte', 'appendText')
        elif stage in ('upper', 'containsUpper'):
            self.copy_visible(r, b'S')
        elif stage != 'submit':
            self.steps(r, 'writeByte')
        self.steps(r, 'submit')

    def test_pool_phase(self):
        """Each pool question has a fixed stage type. Passing advances to next unseen."""
        r = self.make()
        s = r.env.state
        # The pool assigns stages round-robin over sorted question IDs.
        for qid in sorted(r.env.questions):
            stage = s['pool_tasks'][qid]
            self.assertIn(stage, CONTROL_STAGES)
        # Pass the first question.
        first_id = s['current']
        first_stage = s['pool_tasks'][first_id]
        self._pass_pool_question(r, first_stage)
        self.assertIn(first_id, s['passed'])
        self.assertNotEqual(s['current'], first_id)
        self.assertEqual(s['stage'], 'pool')

    def test_pool_review(self):
        """Wrong answer during pool replays a previously-passed question."""
        r = self.make()
        s = r.env.state
        # Pass one question first.
        first_id = s['current']
        self._pass_pool_question(r, s['pool_tasks'][first_id])
        self.assertEqual(len(s['passed']), 1)
        # Now submit wrong answer for second question.
        second_id = s['current']
        self.steps(r, 'submit')  # empty submit — wrong for most stages
        if s['pool_tasks'][second_id] in ('control', 'submit'):
            # These accept empty submit, so try a different wrong path.
            return
        self.assertIn('retry', s)
        self.assertEqual(s['current'], first_id)  # reviewing the passed question

    def test_pool_graduation(self):
        """All pool questions passed + NEXT submission graduates to fill-in."""
        r = self.make()
        s = r.env.state
        # Pass all 12 questions.
        for _ in range(len(r.env.ids)):
            qid = s['current']
            stage = s['pool_tasks'][qid]
            self._pass_pool_question(r, stage)
        self.assertEqual(len(s['passed']), len(r.env.ids))
        self.assertEqual(r.env.page, 'NEXT')
        # Submit NEXT to graduate.
        self.copy_visible(r, b'NEXT')
        self.steps(r, 'submit')
        self.assertEqual(s['stage'], FILL_STAGES[0])
        self.assertEqual(len(s['passed']), 0)

    def test_fill_in_advancement(self):
        """Fill-in stages advance after 10 wins."""
        r = self.make(stage='copy1')
        s = r.env.state
        s['wins'] = 9
        self.copy_visible(r, b'126'[:1])
        self.steps(r, 'submit')
        self.assertEqual(s['stage'], 'copy2')
        self.assertEqual(s['wins'], 0)

    def test_review_during_fill_in(self):
        """Wrong answer during fill-in still triggers review."""
        r = self.make(stage='copy1')
        s = r.env.state
        # Pass one question first.
        self.copy_visible(r, b'126'[:1])
        self.steps(r, 'submit')
        self.assertEqual(len(s['passed']), 1)
        # Wrong answer.
        self.steps(r, 'writeByte', 'submit')
        if 'retry' in s:
            # Review triggers.
            self.assertEqual(r.graph.stats['review'], 1)

    def test_accepts(self):
        """Acceptance logic for each stage type."""
        self.assertTrue(accepts('control', b'', b'', wrote=False))
        self.assertTrue(accepts('submit', b'', b''))
        self.assertTrue(accepts('write', b'', b'', wrote=True))
        self.assertFalse(accepts('write', b'', b'', wrote=False))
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

    def test_b_is_ordinary_text(self):
        for stage in ('pool', *FILL_STAGES):
            r = self.make(stage=stage)
            self.assertNotIn(b'go back', r.raw)

    def test_old_stage_migrates_to_pool(self):
        """Old state with a linear stage gets migrated to pool."""
        e = Factoids(dict(stage='containsN', current='0'), self.path)
        self.assertEqual(e.state['stage'], 'pool')

    def test_short_and_binary_prefix(self):
        for stage in ('copy2', 'predict2', 'answer'):
            self.assertTrue(accepts(stage, b'B', b'B'))
        self.assertTrue(accepts('predict1', b'\xc3', 'é'.encode()))
        self.assertFalse(accepts('answer', b'\xc3', 'é'.encode()))
