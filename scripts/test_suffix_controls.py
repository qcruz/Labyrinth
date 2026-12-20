import unittest

from scripts.sandbox_eval import ProbeEnv
from scripts.train_incremental import ENABLED_CONTROLS
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.world_model import TokenGraphWorldModel
from src.world_model.capacity import compact


class SuffixControls(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.e = ProbeEnv(max_rounds=1)
        self.e.set_tools(self.w, teach_controls=False)
        self.e._enabled_controls = ENABLED_CONTROLS
        self.e.exact_only = True
        self.e.question = dict(context_tokens=['one','two'],answer='three')
        self.e.reset()

    def act(self, name):
        return self.e.step(self.e.options.index('«'+name+'»'))[-1]

    def test_optional_suppression(self):
        for t in ['one','one','three']:
            self.w.observe_sequence(['one','two',t])
        self.assertEqual(self.act('recallSuffix')['suffix_length'],2)
        self.assertEqual(self.e._tool_input(),[])
        self.assertEqual(self.act('writeTop')['write_top_token'],'one')
        self.e.reset()
        self.act('recallSuffix')
        self.assertEqual(self.act('suppressContext')['context_suppressed'],1)
        self.assertEqual(self.act('writeTop')['write_top_token'],'three')
        self.assertTrue(self.act('submit')['exact_match'])
        self.assertEqual(self.e.get_initial_context(),['one','two'])

    def test_index_updates_and_compaction(self):
        w = self.w
        w.observe_sequence(['old','gap','three'])
        self.assertEqual(w.recall_suffix(['one','two']),0)
        w.observe_sequence(['two','next'])
        self.assertEqual(w.recall_suffix(['one','two']),1)
        w.observe_sequence(['one','two','three'])
        self.assertEqual(w.recall_suffix(['one','two']),2)
        saved = w.state_dict()
        compact(w,set(w.vocab.values())-{w.vocab['gap']},set())
        self.assertEqual(w.recall_suffix(['old']),0)
        self.assertEqual(w.recall_suffix(['one','two']),2)
        self.assertEqual(w._ctx_activation,{w.vocab['three']:1.0})
        w.load_state_dict(saved)
        self.assertEqual(w.recall_suffix(['old']),1)
        self.assertEqual(w._ctx_activation,{w.vocab['gap']:1.0})

    def test_full_checkpoint(self):
        w = TokenGraphWorldModel()
        w.register_control_tokens(ALL_CONTROL_TOKENS[:-2])
        w.observe_sequence(['a','b','c','d'])
        w.node_limit = len(w.vocab)
        before = set(w.vocab)
        w.register_control_tokens(ALL_CONTROL_TOKENS)
        self.assertEqual(len(before-set(w.vocab)),2)
        self.assertTrue(set(ALL_CONTROL_TOKENS).issubset(w.vocab))
        self.assertEqual(w.node_limit,len(w.vocab))
        self.assertEqual(len(set(w._control_token_ids.values())),len(w._control_token_ids))

    def test_longest_limit_and_empty_result(self):
        self.w.observe_sequence(['different','a','b','c','d','ok'])
        self.assertEqual(self.w.recall_suffix(['prefix','a','b','c','d']),4)
        self.assertEqual(self.w.recall_suffix(['a','missing']),0)
        self.assertFalse(self.w._ctx_activation)

    def test_filter_does_not_delete_draft_or_graph(self):
        self.w.observe_sequence(['one','two','three'])
        self.w.activate_context(['one','two','three'])
        self.e.string_buffer = ['one']
        self.act('suppressContext')
        self.assertEqual(self.e._tool_input(),['one'])
        self.assertNotIn(self.w.vocab['one'],self.w._ctx_activation)
        self.assertIn(self.w.vocab['three'],self.w._ctx_activation)
