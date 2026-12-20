import copy
import random
import unittest
from unittest.mock import patch

import torch
from scripts import continual as c, internal_replay as ir
from scripts.sandbox_eval import ProbeEnv
from scripts.train_focused import build_an, collect_episodes
from src.data_generators.replay_labels import prompt_id
from scripts.curate_textprod import audit
from src.world_model import TokenGraphWorldModel
from src.world_model.internal_observations import interpolate,record


class InternalTest(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.w.input_mode = 'direct_v1'
        self.w.observe_sequence(['red','blue','yellow'])
        self.env = ProbeEnv(max_rounds=1)
        self.env.question = dict(context_tokens=['red'],answer='blue')
        self.s = {}
        self.change('learned')

    def change(self,mode):
        ir.configure(self.s,self.w,{'internal_replay':mode})
        c.begin(self.s,self.env)

    def test_labels(self):
        rows = [dict(id=i,context_tokens=['8','*','4','='],answer=a)
                for i,a in enumerate(['8','46','32'])]
        rows += [dict(id=3,context_tokens=['which'],masked_tokens=['red']),
                 dict(id=4,context_tokens=['Which'],answer='green')]
        self.assertEqual(audit(rows)[0],{0,1,3,4})
        q = dict(context_tokens=['red'],masked_tokens=['blue'])
        self.env.on_answer(q,['«writePivot»','«submit»'],{'exact_match':True})
        self.assertEqual(self.s['experiment']['policy'][prompt_id(q)]['answer'],'blue')

    def test_graph(self):
        self.assertEqual(interpolate('value',.75),{'«value_high»':.5,'«value_very_high»':.5})
        t = dict(action='«writePivot»',activation=[('red',1.)],reward=.25,
                 prediction=.1,confidence=.3,novelty=.7,value=.2)
        record(self.w,'p',[t]*255)
        graph = self.w.internal_observations
        self.assertNotIn('realized_rate',graph['events'][1]['signals'])
        record(self.w,'q',[dict(t,reward=1.25)])
        self.assertAlmostEqual(graph['events'][1]['signals']['realized_rate'],.25+1/512)
        self.assertFalse(set(graph['nodes']) & set(self.w.vocab))
        copywm = TokenGraphWorldModel()
        copywm.load_state_dict(copy.deepcopy(self.w.state_dict()))
        self.assertEqual(copywm.internal_observations,graph)
        self.change('off')
        self.assertFalse(graph['pending'])
        self.assertFalse(hasattr(self.env,"audit_labels"))

    def test_context_credit_uses_observed_return(self):
        t = dict(action='«writePivot»',activation=[('red',1.)],reward=-.1,
                 prediction=20.,confidence=.8,novelty=.7,value=5.)
        record(self.w,'p',[t,dict(t,action='«submit»',reward=-1.)])
        g = self.w.internal_observations
        self.assertLess(ir.recall(g,[('red',1.)],t['action']),0)
        self.assertEqual(ir.recall(g,[('blue',1.)],t['action']),0)
        self.assertEqual(ir.recall(g,[('red',1.)],'«probe»'),0)

    def test_selection(self):
        x = {hex(i):[float(i%2)]+[0.]*9 for i in range(12)}
        self.s['selector']={'policy':[0.]*10}
        ir.update_selector(self.s,'policy',x,x,dict(before=1.,after=.99,accepted=True))
        self.assertGreater(self.s['selector']['policy'][0],0.)
        self.assertEqual(self.s['selector']['policy'][1],0.)

    def test_safety(self):
        for i,plan in enumerate([['«writePivot»'],['«runPython»'],['«absorb»','«writeTop»']]):
            q=dict(context_tokens=[str(i)],answer='blue')
            self.env.on_answer(q,plan+['«submit»'],{'exact_match':True})
        old=copy.deepcopy(self.w._edges)
        with patch('scripts.internal_replay.Path.exists',return_value=False):
            r=c.reflect(self.s,self.w,build_an(self.w),build_an(self.w),50)
        self.assertEqual(r['policy']['recorded_only'],1)
        self.assertEqual(self.w._edges,old)

    def test_recorded_tool_never_executes(self):
        from scripts.experience_library import Replay
        replay=Replay(self.w,build_an(self.w),build_an(self.w))
        replay.allowed=ir.LOCAL
        plan=['«runPython»','«submit»']
        q=dict(self.env.question,experience={'tools':{0:([],['ok','blue'])}})
        with patch('src.tools.python_runner.run_python',side_effect=AssertionError):
            self.assertIsNotNone(replay.run(q,plan,True))
            q['experience']['tools'][0]=(['different'],['ok','blue'])
            self.assertIsNone(replay.run(q,plan,True))

    def test_collection_and_correction(self):
        an=build_an(self.w)
        self.env.set_tools(self.w,an=an,teach_controls=False)
        self.env._enabled_controls={'«submit»','«writeTop»'}
        torch.manual_seed(12)
        random.seed(12)
        collect_episodes(self.w,an,self.env,batch_size=2)
        self.assertGreater(self.w.internal_observations['count'],0)
        ctx,opts=self.w.get_compact_state_activated(self.env.get_option_tokens())
        for i in range(1060):
            ir.capture(self.w,self.env,self.env.question,
                dict(outcome='miss'),'«submit»',-1.,.1,.2,.3,.4,[],ctx,opts,0)
        self.assertLessEqual(len(self.s['corrections']),240)
        with torch.no_grad():
            report=ir.correction(self.s,self.w,an.eval())
        self.assertIn('after',report)
        if report['accepted']:
            self.assertTrue(all(a<=b for a,b in zip(report['after'],report['before'])))

    def test_observation_only(self):
        self.change('observe')
        self.assertFalse(hasattr(self.env,"audit_labels"))
        self.env.on_answer(self.env.question,['«writePivot»','«submit»'],dict(exact_match=True))
        self.assertFalse(self.s.get('policy'))
        self.assertNotIn('experiment',self.s)
        self.assertEqual(self.s['audit']['restricted'],1)

    def test_modes_restore_curriculum(self):
        self.s.update(tier=4,epochs=80,streak=1)
        self.change('off')
        self.assertEqual(self.s['tier'],1)
        self.s.update(tier=2,epochs=30)
        self.change('priority')
        self.assertEqual((self.s['tier'],self.s['epochs']),(4,80))
        self.change('observe')
        self.assertEqual((self.s['tier'],self.s['epochs']),(2,30))

    def test_memory_bounds_and_selection(self):
        row = dict(action='«writeTop»', reward=0., prediction=0., value=0.,
                   confidence=.5,novelty=0.,activation=[])
        for i in range(2060):
            record(self.w,'p',[row])
        graph=self.w.internal_observations
        self.assertEqual(len(graph['events']),2048)
        self.assertEqual(len(graph['pending']),255)
        bank={hex(i):dict(context_tokens=['red']*i) for i in range(1,81)}
        chosen,x=ir.choose(self.s,self.w,'ranking',bank,16,50)
        self.assertEqual(len(set(chosen)),16)
        self.assertEqual(sum(int(k,16)%4==0 for k in chosen),4)
        self.assertEqual(len(self.s['selector']['ranking']),len(x[chosen[0]]))

    def test_legacy_graph(self):
        state=self.w.state_dict()
        del state['internal_observations']
        self.w.load_state_dict(state)
        self.assertFalse(self.w.internal_observations)

    def test_integrated_sleep_keeps_progress_and_prevents_duplicate_updates(self):
        q = dict(context_tokens=['red'], answer='blue', distractors=['yellow'])
        key = prompt_id(q)
        state = dict(tier=3, epochs=2775, last_sleep_replay=2755, ranking={key:q})
        c.prepare_sleepstate(state,self.w)
        self.assertEqual(state['mode'],'learned')
        self.assertTrue(state['library_enabled'])
        self.assertEqual(state['tier'],3)
        self.assertEqual(state['experiment']['ranking'][key],q)
        self.assertFalse(c.reflection_due(state))
        self.assertTrue(c.reflection_due(state,manual=True))
        state['epochs'] = 2805
        with patch.object(ir,'reflect',return_value={'epoch':2805}) as run:
            self.assertEqual(c.sleep_reflection(state,self.w,None,None,2805),{'epoch':2805})
            self.assertIsNone(c.sleep_reflection(state,self.w,None,None,2805,manual=True))
            run.assert_called_once()
