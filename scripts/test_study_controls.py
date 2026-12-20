import unittest
from types import SimpleNamespace

from scripts.study_controls import successors, sample
from scripts.probe_suffix import recall_suffix, suppress_context


class StudyTests(unittest.TestCase):
    def test_ordered_lookup_uses_contiguous_positions(self):
        wm = SimpleNamespace(vocab={'a':0,'b':1,'c':2,'d':3},
                             reverse_vocab=dict(enumerate('abcd')),
                             _token_pos_sequences={(0,0):{1,4},(1,1):{1,2,3},
                                                   (2,2):{1,4},(3,2):{2,3}})
        index = successors(wm,[['a','b'],['b'],['a']])
        self.assertEqual(recall_suffix(wm,['a','b'],index),(2,{2:1.}))
        self.assertEqual(recall_suffix(wm,['missing','b'],index),(1,{2:.5,3:1.}))
        self.assertEqual(recall_suffix(wm,['a'],index),(1,{1:1.}))
        self.assertEqual(recall_suffix(wm,['b','missing'],index),(0,{}))

    def test_suppression_is_independent(self):
        wm = SimpleNamespace(reverse_vocab={0:'blue',1:'sky'})
        scores = {0:1.,1:.3}
        self.assertEqual(suppress_context(wm,['Blue'],scores),{1:.3})
        self.assertEqual(scores,{0:1.,1:.3})

    def test_unique_prompts(self):
        rows = [dict(context_tokens=[t],answer='ok') for t in ('blue','Blue','green')]
        panel = sample(rows,42,2)
        self.assertEqual(len({q['context_tokens'][0].lower() for q in panel}),2)
