"""Scripted control checks: feasibility, not autonomous policy performance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import CONTROL_ID, PotentialGraph, SUBMIT
from scripts.graph_stages import STAGES, CONTAINS, WORDS, COPY, HIDDEN, accepts


class Walkthrough(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'tiny.json'
        self.path.write_text(json.dumps({'questions':[
            dict(id=str(i),context_tokens='what is 14 times 9'.split(),answer='126')
            for i in range(12)]}))

    def make(self,stage):
        Factoids._passages = []  # Disable diverse passages in tests.
        e = Factoids(dict(stage=stage,current='0'), self.path)
        e.rng.seed(5)
        return Reader(PotentialGraph(seed=7),e)

    def steps(self,r,*names):
        for name in names:
            i=CONTROL_ID[name]
            self.assertNotIn(i,r.blocked())
            with patch.object(r.graph,'select',return_value=i):
                r.step()

    def copy_visible(self,r,data):
        # Aim focusSpan at a visible endpoint, then invoke the real controls.
        start = r.raw.index(data)
        for offset in range(len(data)):
            with patch.object(r.graph.random, 'randrange', return_value=start+offset+1):
                self.steps(r,'focusSpan')
            self.steps(r,'lastByte','appendText')

    def test_all_stages(self):
        for index, stage in enumerate(STAGES):
            with self.subTest(stage=stage):
                r=self.make(stage)
                r.env.state['wins']=9
                if stage=='control':
                    self.steps(r,'scan')
                elif stage=='write':
                    self.steps(r,'writeByte')
                elif stage in HIDDEN:
                    self.assertNotIn(b'126',r.raw)
                    # Rehearse a visible example, then remove the answer.
                    r.env.state['stage']='copyAnswer'
                    for _ in range(6):
                        r.observe()
                    r.env.state['stage']=stage
                    r.graph.boundary()
                    r.observe()
                    self.assertNotIn(b'126',r.raw)
                    expected=b'126'[:HIDDEN[stage]]
                    self.steps(r,'writeTop', *(['writeSequence']*(len(expected)-1)))
                    self.assertEqual(r.buffer,expected)
                    self.steps(r,'submit')
                else:
                    if stage in CONTAINS:
                        word,limit=CONTAINS[stage]
                        text=word.encode()
                        self.copy_visible(r,text)
                        self.steps(r,'writeByte')
                        self.assertGreater(len(r.buffer),len(text))
                    elif stage in WORDS:
                        self.copy_visible(r,stage.encode())
                    elif stage in COPY:
                        self.copy_visible(r,b'126'[:COPY[stage]])
                    elif stage=='multibyte':
                        self.steps(r,'writeByte','writeByte')
                    elif stage=='digit':
                        # Find a digit in the visible prompt.
                        pos = next(i for i,b in enumerate(r.raw) if 48<=b<=57)
                        with patch.object(r.graph.random,'randrange',return_value=pos+1):
                            self.steps(r,'focusSpan')
                        self.steps(r,'lastByte','appendText')
                    elif stage=='letter':
                        # Find a letter in the visible prompt.
                        pos = next(i for i,b in enumerate(r.raw) if bytes([b]).isalpha())
                        with patch.object(r.graph.random,'randrange',return_value=pos+1):
                            self.steps(r,'focusSpan')
                        self.steps(r,'lastByte','appendText')
                    elif stage in ('upper','containsUpper'):
                        # Copy a visible uppercase letter from the instruction.
                        self.copy_visible(r,b'S')
                    elif stage!='submit':
                        self.steps(r,'writeByte')
                    self.steps(r,'submit')
                self.assertEqual(r.graph.stats['passes'],1)
                self.assertEqual(r.env.page,STAGES[min(index+1,len(STAGES)-1)])

    def test_limits_and_failures(self):
        for stage,(word,limit) in CONTAINS.items():
            if limit:
                exact=word.encode().ljust(limit,b' ')
                self.assertTrue(accepts(stage,exact,b''))
                self.assertFalse(accepts(stage,exact+b' ',b''))
                self.assertFalse(accepts(stage,b'',b''))
        r=self.make('N2')
        self.copy_visible(r,b'N')
        self.steps(r,'submit')
        self.assertNotEqual(r.env.state['current'],'0')
        self.steps(r,'submit')
        self.assertEqual(r.env.state['current'],'0')
        self.assertEqual(r.env.state['wins'],1)
        self.assertEqual(r.graph.stats['review'],1)

    def test_review_restores_original_task_and_retry(self):
        r=self.make('byte')
        s=r.env.state
        s['wins']=9
        self.steps(r,'writeByte','submit')
        challenge=s['current']
        self.assertEqual(s['stage'],STAGES[STAGES.index('byte')+1])
        self.steps(r,'submit')
        self.assertEqual(r.env.page,'byte')
        self.assertIn(b'Submit one byte.',r.raw)
        self.steps(r,'submit')
        r=Reader(r.graph,Factoids(json.loads(json.dumps(s)),self.path))
        self.assertEqual(r.env.page,'byte')
        self.steps(r,'writeByte','submit')
        self.assertEqual(r.env.state['current'],challenge)
        self.assertEqual(r.env.page,STAGES[STAGES.index('byte')+1])
        self.assertEqual(r.env.state['wins'],0)
        self.assertEqual(r.graph.stats['review_passes'],1)

    def test_b_is_ordinary_text(self):
        for stage in STAGES:
            self.assertNotIn(b'go back', self.make(stage).raw)
        r=self.make('byte')
        self.assertEqual(r.env.move(SUBMIT,b'B'),'passes')
        r.env.state['stage']='N'
        self.assertEqual(r.env.move(SUBMIT,b'B'),'review')
        self.assertEqual(r.env.page,'byte')

    def test_short_and_binary_prefix(self):
        for stage in ('copy2','predict2','answer'):
            self.assertTrue(accepts(stage,b'B',b'B'))
        self.assertTrue(accepts('predict1',b'\xc3','é'.encode()))
        self.assertFalse(accepts('answer',b'\xc3','é'.encode()))
