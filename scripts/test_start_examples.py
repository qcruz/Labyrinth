import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import start_examples as ex
from scripts.new_checkpoint import new_state
from scripts.test_dashboard_experience import request
from scripts.train_focused import build_an
from src.world_model import TokenGraphWorldModel


class StartExamples(unittest.TestCase):
    def setUp(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ex,'PATH',root/'examples.sqlite3'))
        self.q=dict(context_tokens=['red'],answer='blue')
        self.plan=['«writePivot»','«submit»']
        self.info=dict(exact_match=True)
        self.w=TokenGraphWorldModel()
        self.w.input_mode='direct_v1'
        self.w.register_control_tokens(self.plan)
        self.ctx,self.opts=self.w.get_compact_state_activated([[a] for a in self.plan])

    def test_eligibility(self):
        self.assertTrue(ex.eligible(self.q,self.plan,self.info))
        self.assertFalse(ex.eligible(dict(self.q,answer='RED'),self.plan,self.info))
        self.assertFalse(ex.eligible(self.q,self.plan,dict(self.info,forced_submit=True)))
        self.assertFalse(ex.eligible(self.q,self.plan,dict(exact_match=False)))

    def test_capture_then_start(self):
        env=SimpleNamespace()
        old=dict(mode='learned',tier=2,epochs=45)
        ex.begin(old,env)
        self.assertTrue(env.exact_only)
        self.assertIsNone(env.replay_state)
        for _ in range(2):
            ex.collect(env,'direct_v1',self.q,self.plan,self.info,[self.ctx]*2,[self.opts]*2,[0,1])
        self.assertEqual(ex.summarize('direct_v1')['prompts'],1)
        self.assertEqual(ex.summarize('bands')['prompts'],0)
        metrics=ex.finish(old,env)
        self.assertEqual(metrics['examples_saved'],1)
        self.assertEqual(metrics['question_sampling'],'uniform_active')
        self.assertNotIn('curriculum_tier',metrics)
        old.update(epochs=49,streak=1,tested=100,solved=100)
        ex.finish(old,env)
        self.assertEqual(old['tier'],2)
        state=new_state(direct_pack=True, feed_sources={})
        before=copy.deepcopy(state['an_state'])
        self.assertEqual(ex.initialize(state,passes=1)['steps'],2)
        self.assertTrue(any(not torch.equal(v,state['an_state'][k]) for k,v in before.items()))
        self.assertFalse(state['opt_state']['state'])
        self.assertEqual(state['epoch'],0)
        with self.assertRaises(ValueError):
            ex.initialize(state)

    def test_blank_fallback_is_explicit(self):
        with self.assertRaises(ValueError):
            ex.initialize(new_state(direct_pack=True, feed_sources={}))
        with self.assertRaises(ValueError):
            ex.initialize(dict(epoch=1))

    def test_dashboard_choice(self):
        with patch('dashboard.serve._new_checkpoint',return_value={'ok':True}) as start:
            for mode in ['direct_v1','pretrained_direct_v1']:
                self.assertTrue(request('POST','/new-direct-checkpoint',dict(mode=mode))['ok'])
                start.assert_called_with(direct_pack=True,pretrain=mode.startswith('pretrained'))

    def test_rotation(self):
        from scripts import example_retention as retention
        rows = [(self.ctx, self.opts, 0)]*2
        def add(word,mode=retention.CURRENT):
            q=dict(self.q,context_tokens=[word])
            ex.save(mode,q,self.plan,rows)
            return ex.prompt_id(q)
        def keys():
            return [k for k,_,_ in ex.compatible_examples('encoded_v1')]
        with patch.object(retention,'MAX_PROMPTS',2):
            a,b=add('a'),add('b')
            add('a')
            c=add('c')
            self.assertEqual(keys(),[c,a])
            add('d','direct_v1')
            self.assertEqual(keys(),[c,a])
            with ex.closing(ex.sqlite3.connect(ex.PATH)) as db:
                stats=retention.inventory(db,ex.PATH.parent)
                self.assertEqual(stats['current'],2)
                self.assertEqual(db.execute('SELECT count(*) FROM examples').fetchone()[0],2)
            with patch.object(retention,'MAX_BYTES',stats['payload']//2):
                self.assertEqual(keys(),[c])
                d=add('d')
                self.assertEqual(keys(),[d])

    def test_version_priority_and_retirement(self):
        from scripts import example_retention as retention
        rows = [(self.ctx,self.opts,0)]*2
        for mode in ('direct_v1','encoded_v1',retention.CURRENT):
            ex.save(mode,self.q,self.plan,rows)
        with ex.closing(ex.sqlite3.connect(ex.PATH)) as db:
            self.assertEqual(db.execute('SELECT mode FROM examples').fetchall(),[(retention.CURRENT,)])
            (ex.PATH.parent/'textprod_db.json').write_text(ex.json.dumps(
                {'stats':{'retired_labels':[ex.label_key(self.q)]}}))
            self.assertEqual(retention.inventory(db,ex.PATH.parent)['prompts'],0)
            self.assertFalse(list(ex.compatible_examples('encoded_v1')))
