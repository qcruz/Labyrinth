"""Control semantics and calibration checks independent of live state."""
from unittest import TestCase
from unittest.mock import patch
import random
import torch

from src.environments.control_env import novelty_skill
from src.environments.sandbox import SandboxEnv, WRITING
from src.world_model import TokenGraphWorldModel
from src.world_model.direct_pack import candidate
from scripts.audit_actions import coverage_reader
from scripts.sandbox_eval import ProbeEnv, precision_check, SandboxLearner
from scripts.train_incremental import build_an
from scripts.value_rate import rate_batch


class OptimizationTests(TestCase):
    def test_multiword_suppression(self):
        for action in ("suppress","sweep"):
            e = ProbeEnv(max_rounds=1)
            w = TokenGraphWorldModel()
            w.observe_sequence(["New","York","Paris"])
            e.set_tools(w, teach_controls=False)
            e.question = dict(context_tokens=["city"],answer="London")
            e.reset()
            e.string_buffer = ["New", "York"]
            e.step(e.options.index("«optionState»"))
            self.assertTrue(all(w.vocab[t] in w._ctx_activation for t in ("New","York")))
            e.step(e.options.index("«"+action+"»"))
            self.assertFalse(any(w.vocab[t] in w._ctx_activation for t in ("New","York")))
            self.assertEqual(e.option_slots,("New York",))
            self.assertEqual(e._tool_input(),["New","York"])

    def test_forced_learning(self):
        with patch("src.environments.sandbox.refresh_news_cache"):
            e = SandboxEnv(max_rounds=2)
            e._page_sequence = [WRITING]
            w = TokenGraphWorldModel()
            w.input_mode = "direct_v1"
            an = build_an(w)
            e.set_tools(w,an=an,teach_controls=False)
            e.reset()
        e._steps_this_round = e.max_steps_per_round-1
        requested = e.options.index("«gate»")
        _,actual,_,flags = e.resolve_control(requested)
        self.assertEqual(actual,"«submit»")
        self.assertTrue(flags["round_cap_forced"])
        idx = e.options.index(actual)
        ctx, opts = w.get_compact_state_activated(e.get_option_tokens())
        self.assertEqual(e.step(requested)[3]["control"],actual)
        with torch.no_grad():
            logits, v = an((ctx,opts))
        learner = SandboxLearner(an)
        orig = an.policy_head.weight.detach().clone()
        rw = an.reward_head[-1].weight.detach().clone()
        learner.record(ctx,opts,idx,logits.log_softmax(-1)[idx].item(),an.last_value_input,
                       v.item(),.2,dict(net_reward=-1.,conf_target=.4,nov_target=.25,substituted=True))
        self.assertFalse(learner.steps[0][-1])
        learner.flush()
        self.assertTrue(torch.equal(orig,an.policy_head.weight))
        self.assertFalse(torch.equal(rw,an.reward_head[-1].weight))

    def test_predictive_skill(self):
        self.assertEqual(novelty_skill(.2,.2,.6),0.)
        self.assertGreater(novelty_skill(.3,.8,.3),0.)
        self.assertLess(novelty_skill(.8,.3,.3),0.)

    def test_panel_specificity(self):
        qs=[dict(id='a',answer='4',q_type='x'),dict(id='b',answer='5',q_type='x'),
            dict(id='c',answer='15',q_type='x'),dict(id='d',answer='4',q_type='y')]
        empty={k:[] for k in "abcd"}
        all_digits={k:list("12345") for k in empty}
        r=precision_check(qs,empty,all_digits)
        self.assertEqual(r["after"]["eligible"],2)
        self.assertEqual(r["adjusted_delta_pp"],0)
        self.assertEqual(r["after"]["distinct_digits"],5)
        precise={q['id']:[q['answer']] for q in qs}
        self.assertEqual(precision_check(qs,empty,precise)["adjusted_delta_pp"],100)
        self.assertIsNone(precision_check(qs[:1],{'a':[]},{'a':[]})["adjusted_delta_pp"])

    def test_neighbor_shortcut(self):
        w=TokenGraphWorldModel()
        for i in range(201):
            w._get_or_create(str(i))
        w._neighbors[0]=set(range(1,201))
        w._ctx_activation={i:i%5/5 for i in range(60)}
        fast=candidate(w,0,{})
        from heapq import nlargest
        def reference(n, pool, key):
            return nlargest(n,w._neighbors[0],key=key)
        with patch("src.world_model.direct_pack.nlargest",reference):
            self.assertEqual(fast,candidate(w,0,{}))

    def test_diversity_budget(self):
        select,_=coverage_reader()
        rows=[(1/i,-i,-i-1,-(i%2),[1]) for i in range(1,70)]
        result=select(rows)
        self.assertEqual(len(set(r[1:4] for r in result)),32)
        self.assertGreaterEqual(sum(bool(r[3]) for r in result),8)

    def test_value_windows(self):
        rng=random.Random(41)
        rewards=[rng.uniform(-2,4) for _ in range(930)]
        state,measures={},{}
        for i in range(0,len(rewards),73):
            steps=[(None,)*7+((torch.ones(2),0.),None,v) for v in rewards[i:i+73]]
            rate_batch(steps,state,measures)
        for i,(target,_,base) in enumerate(measures['results']):
            ref=(sum(rewards[i:i+64])/64+sum(rewards[i:i+256])/256)/2
            self.assertAlmostEqual(target,ref,places=11)
            if i>=256:
                self.assertAlmostEqual(base,sum(rewards[i-256:i])/256,places=11)

    def test_combination_order(self):
        from itertools import combinations
        from src.environments.control_env import _sample_combinations
        self.addCleanup(random.setstate, random.getstate())
        for limit, triples in [(10,False),(15,False),(15,True)]:
            for n in range(1,40):
                tokens = [str(i%13) for i in range(n)]
                full = list(combinations(tokens,2))
                if triples:
                    full.extend(combinations(tokens,3))
                random.seed(1000+n)
                want = random.sample(full,limit) if len(full)>limit else full
                state = random.getstate()
                random.seed(1000+n)
                self.assertEqual(_sample_combinations(tokens,limit,triples=triples),want)
                self.assertEqual(random.getstate(),state)
        self.assertEqual(len(_sample_combinations(range(10000),15,triples=True)),15)
