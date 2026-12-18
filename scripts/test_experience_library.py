import copy
import unittest

import torch

from scripts.experience_library import Replay, SUB, eligible, key
from scripts.pretrain_experience import batches, examples, fit
from scripts.train_focused import build_an
from src.world_model import TokenGraphWorldModel


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.wm=TokenGraphWorldModel()
        self.wm.input_mode='direct_v1'
        self.wm.observe_sequence(['red','blue','yellow'])
        self.an=build_an(self.wm).eval()
        self.replay=Replay(self.wm,self.an,build_an(self.wm).eval())
        self.q=dict(id='a',context_tokens=['blue'],answer='blue',correct_count=1,
                    distractors=['yellow','red','Blue'])

    def test_reset_and_shortening(self):
        base=copy.deepcopy(self.replay.base)
        record=self.replay.collect(self.q,42)
        self.assertTrue(record['policy']['exact'])
        self.assertEqual([s['action'] for s in record['policy']['steps']],['«writeTop»',SUB])
        self.assertTrue(any(len(r['plan'])==3 and r['exact'] for r in record['alternatives']))
        self.assertEqual(base,self.replay.base)
        self.assertIsNone(self.replay.run(self.q,('«runPython»',SUB)))
        repeat=self.replay.run(self.q,('«writeTop»',SUB),True)
        for s,t in zip(record['policy']['steps'],repeat['steps']):
            self.assertEqual(s['controls'][s['target']],s['action'])
            self.assertTrue(torch.equal(s['ctx'],t['ctx']))
            self.assertEqual(tuple(s['ctx'].shape),(472,))
            self.assertEqual(s['opts'].shape[1],474)
            self.assertEqual(s['activation_delta'],t['activation_delta'])

    def test_retrieval(self):
        from scripts.retrieval_experience import targets, collect
        # A query control has its own posting and can otherwise become the anchor.
        for _ in range(3):
            self.wm.observe_sequence(['red','blue','yellow'])
            self.wm.observe_sequence(['«query_forward»','next'])
            self.wm.observe_sequence(['previous','«query_backward»'])
        q=next(q for q in targets(self.wm,42)
               if q['context_tokens']==['next','blue'])
        self.assertNotIn(q['answer'],q['context_tokens'])
        item=collect(self.replay,q,42)
        self.assertEqual(item['policy']['output'],'yellow')
        self.assertEqual(sum(x['exact'] for x in item['alternatives']),1)
        self.assertEqual(len(item['policy']['steps']),4)

    def test_ranking(self):
        data=self.replay.ranking(self.q,42)
        self.assertEqual(len(data['candidates']),3)
        self.assertEqual(data['candidates'][data['target']],'blue')
        self.assertNotEqual(data['hard_negative'],data['target'])
        self.assertIsNone(self.replay.ranking(dict(self.q,answer='unknown'),42))
        self.assertIsNone(self.replay.ranking(dict(self.q,distractors=['blue']),42))

    def test_group_and_labels(self):
        dup=dict(self.q,id='b',context_tokens=['BLUE'])
        self.assertEqual(key(self.q),key(dup))
        self.assertEqual(len(list(eligible([self.q,dup],42))),1)
        self.assertEqual(list(eligible([dict(self.q,correct_count=0)],42)),[])
        rec=self.replay.collect(self.q,42)
        rec['policy']['exact']=False
        self.assertFalse(list(examples([rec],'policy')))
        self.assertEqual(len(list(examples([rec],'policy',True))),2)

    def test_retention_update(self):
        record=self.replay.collect(self.q,42)
        rows=list(examples([dict(record,split='train')],'policy'))
        result=fit(self.an,rows,self.wm._control_token_ids,1,42,.0003,
                   retain=[step for _,step in rows])
        self.assertEqual(result['retention_rows'],2)

    def test_offline_update(self):
        record=self.replay.collect(self.q,42)
        rows=list(examples([dict(record,split='train')],'policy'))
        ids=self.wm._control_token_ids
        for ctx,opts,target,aux in batches([rows[0][1]],ids,1,42):
            self.assertEqual(opts[0,target[0],-2],torch.tensor(ids['«writeTop»']))
            self.assertEqual(aux.shape,(1,2))
        before=self.an.policy_head.weight.detach().clone()
        result=fit(self.an,rows,ids,1,42,.0003)
        self.assertEqual(result['training_rows'],2)
        self.assertFalse(torch.equal(before,self.an.policy_head.weight))


if __name__=='__main__':
    unittest.main()
