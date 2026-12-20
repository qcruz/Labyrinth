import unittest

import torch

from scripts.new_checkpoint import new_state
from scripts.sandbox_eval import ProbeEnv
from scripts.train_incremental import build_an, ENABLED_CONTROLS
from src.environments import text_edits as edits
from src.environments.control_env import ALL_CONTROL_TOKENS, CTRL_DISPLAY_NAMES
from src.world_model import TokenGraphWorldModel
from src.world_model.shutter import label


class TextEdits(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.env = ProbeEnv(max_rounds=1)
        self.env._enabled_controls = ENABLED_CONTROLS
        self.env.set_tools(self.wm, teach_controls=False)
        self.env.question = dict(context_tokens=['prompt'],answer='grateful')
        self.env.exact_only = True
        self.env.reset()

    def act(self, name, piece=None):
        if piece is not None:
            self.wm.register_prompt_tokens([piece])
            self.wm.clear_context_activation()
            self.wm._ctx_activation[self.wm.vocab[piece]] = 1.
        return self.env.step(self.env.options.index('«'+name+'»'))[-1]

    def test_staged_and_direct(self):
        self.assertFalse(set(self.env.options).intersection(edits.EDITS))
        self.act('writeTop','gr')
        self.assertNotIn(edits.JOIN, self.env.options)
        self.act('writeText','ate')
        self.act('joinText')
        self.assertEqual(self.env._tool_input(),['grate'])
        self.assertFalse(self.env.token_buffer)
        self.act('joinTop','ful')
        self.assertTrue(self.act('submit')['exact_match'])

    def test_prepend_and_undo(self):
        self.act('writeTop','17')
        self.act('writeText','-')
        self.act('prependText')
        self.assertEqual(self.env._tool_input(),['-17'])
        self.act('rewind')
        self.assertEqual(self.env._tool_input(),['17'])
        self.assertEqual(self.env.token_buffer,'-')
        self.act('appendText')
        self.assertEqual(self.env._tool_input(),['17','-'])

    def test_case_and_layout(self):
        self.act('writeTop','abc!')
        self.act('backspace')
        self.act('upperText')
        self.assertEqual(self.env._tool_input(),['ABC'])
        self.act('lowerText')
        self.act('capitalizeText')
        self.act('lineBreak')
        self.act('space')
        self.act('joinTop','x')
        self.assertEqual(self.env._tool_input(),['Abc\n x'])

    def test_utf8(self):
        self.act('writeTop','x')
        self.act('joinTop',label(b'\xe2\x82'))
        self.act('joinTop',label(b'\x86'))
        self.assertEqual(self.env._tool_input(),['x₆'])
        self.act('backspace')
        self.assertEqual(self.env._tool_input(),['x'])

    def test_direct_checkpoint(self):
        state = new_state(direct_pack=True, feed_sources={})
        w = TokenGraphWorldModel()
        w.load_state_dict(state['wm_state'])
        model = build_an(w)
        model.load_state_dict(state['an_state'])
        self.env.set_tools(w, an=model, teach_controls=False)
        self.env.string_buffer = ['abc']
        self.env.token_buffer = '!'
        self.env._refresh_options()
        self.assertTrue(set(edits.EDITS)-{edits.LOWER} <= set(self.env.options))
        self.assertTrue(set(edits.EDITS) <= set(CTRL_DISPLAY_NAMES))
        self.assertTrue(set(ALL_CONTROL_TOKENS) <= set(w._control_token_ids))
        self.assertEqual(len(set(model.transition_ids.tolist())),len(model.transition_ids))
        logits, _ = model(w.get_compact_state_activated(self.env.get_option_tokens()))
        self.assertEqual(len(logits),len(self.env.options))
        self.assertTrue(torch.isfinite(logits).all())
