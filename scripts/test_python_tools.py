import unittest
from unittest.mock import patch, Mock
import tempfile
from pathlib import Path
import torch

from scripts.test_option_slots import act, probe
from scripts.train_focused import build_an
from src.environments.control_env import (CTRL_GENERATE, CTRL_GENERATE_CONSTRAINED,
    CTRL_RUN_PYTHON, CTRL_SUBMIT, CTRL_SKIP, CTRL_CLEAR_TEXT, CTRL_APPEND_TEXT)
from src.environments.sandbox import SandboxEnv, PYTHON, WRITING
from src.tools.python_runner import run_python
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators.textprod_db import TextProdDB


class Tools(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(run_python("s=0\nfor i in range(7):\n    s=s+i\nprint(s)"), ("ok","21"))
        for code in ["import os", "while True: pass", "open('file')", "if False: import sys"]:
            self.assertEqual(run_python(code)[0], "denied")
        for code in ["print('a'*1024)", "2**256", "for i in range(257): print(i)",
                     "x"*1025, "1\n"*33, "1+"*18+"1", "for x in range(20):\n for y in range(20): pass"]:
            if 'pass' in code:
                code = code.replace('pass', 'y')
            self.assertEqual(run_python(code)[0], "limit", code)

    def test_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp)/'stall.py'
            worker.write_text('import time\ntime.sleep(5)')
            with patch('src.tools.python_runner._WORKER', str(worker)):
                self.assertEqual(run_python('1')[0], 'timeout')
                worker.unlink()
                self.assertEqual(run_python('1')[0], 'unavailable')

    def test_training(self):
        env = probe()
        wm = TokenGraphWorldModel()
        tg = Mock(_trained=True)
        tg.generate.side_effect = lambda prompt, **kw: prompt+['secret', 'other', CTRL_SUBMIT]
        env.set_tools(wm, tg, teach_controls=False)
        env._refresh_options()
        wm.register_prompt_tokens(['secret'])
        env.string_buffer = ['print(6*7)']
        for token, expected in [(CTRL_GENERATE_CONSTRAINED, 'secret'), (CTRL_GENERATE, 'other'),
                                (CTRL_RUN_PYTHON, '42')]:
            info = act(env, token)
            self.assertNotIn(expected, str(info))
            self.assertEqual(wm._ctx_activation[wm.vocab[expected]], 1)
            self.assertEqual(env.string_buffer, ['print(6*7)'])
            self.assertEqual(env.option_slots, ())
            self.assertFalse(env.submitted)
            self.assertFalse(wm._edges)
            if token == CTRL_GENERATE_CONSTRAINED:
                self.assertNotIn('other', wm.vocab)

    @patch("src.environments.sandbox.refresh_news_cache")
    @patch("src.environments.sandbox._load_library_books", return_value=[])
    def test_editor(self, *_):
        wm = TokenGraphWorldModel()
        env = SandboxEnv(max_rounds=2)
        env.set_tools(wm, teach_controls=False)
        env._page_sequence = [PYTHON, WRITING]
        env.reset()
        env.string_buffer = ['1//0']
        self.assertEqual(act(env, CTRL_SUBMIT)['tool_status'], 'error')
        self.assertEqual(env.string_buffer, ['1//0'])
        act(env, CTRL_CLEAR_TEXT)
        env.token_buffer = 'print(6*7)'
        act(env, CTRL_APPEND_TEXT)
        result = act(env, CTRL_SUBMIT)
        self.assertEqual(result['tool_status'], 'ok')
        self.assertEqual(result['visit']['io']['request'], 'print(6*7)')
        self.assertEqual(result['visit']['io']['response'].strip(), '42')
        self.assertEqual(wm._ctx_activation[wm.vocab['42']], 1)
        self.assertNotIn('42', str(env.action_log))
        env._steps_this_round = env.max_steps_per_round-1
        with patch('src.tools.python_runner.run_python') as runner:
            act(env, CTRL_RUN_PYTHON)
            runner.assert_not_called()
        self.assertEqual(env._current_page, WRITING)
        self.assertEqual(env.string_buffer, [])

    def test_upgrade(self):
        an = build_an(TokenGraphWorldModel())
        ids = an.transition_ids
        keep = ids != 0.612
        old = torch.randn_like(an.transition_offset)[:-1]
        state = dict(transition_ids=ids[keep], transition_offset=old)
        opt = dict(param_groups=[{},dict(params=[3])],state={3:dict(exp_avg=old)})
        an.upgrade_controls(state, opt)
        new = state['transition_offset']
        self.assertTrue(torch.equal(new, opt['state'][3]['exp_avg']))
        self.assertTrue(torch.equal(new[:len(ids)][keep], old[:len(ids)-1]))
        self.assertFalse(new[:len(ids)][~keep].any())
        self.assertTrue(torch.equal(new[len(ids):], old[len(ids)-1:]))

    def test_import(self):
        db = TextProdDB()
        self.assertGreater(db._import_python(), 0)
        db.questions[0]['retired'] = True
        self.assertEqual(db._import_python(), 0)
        self.assertTrue(db.questions[0]['retired'])
