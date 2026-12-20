import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
from scripts import train_incremental as trainer
from scripts.new_checkpoint import new_state
from scripts.sandbox_eval import ProbeEnv, probe
from scripts.train_focused import build_an
from src.world_model import TokenGraphWorldModel
from src.world_model.shutter import raw_bytes


class LiveShutter(unittest.TestCase):
    def test_checkpoint_activation(self):
        wm = TokenGraphWorldModel()
        wm.load_state_dict(new_state(byte_shutter=True, feed_sources={})["wm_state"])
        self.assertFalse(wm.vocab)
        for _ in range(10):
            wm.byte_shutter.learn(wm, ["blue", "sky"])
        wm._apply_decay(1000)  # control setup does not count as byte exposure
        wm.sleepstate(consolidate=False, forget=False)
        self.assertIn("bl", wm._compound_tokens)
        self.assertNotIn("lb", wm._compound_tokens)
        copy = TokenGraphWorldModel()
        copy.load_state_dict(wm.state_dict())
        self.assertEqual(copy.byte_shutter.counts, wm.byte_shutter.counts)
        for text in ["blue sky", "a"*511+"🙂\n¼", "λ * 7", "«submit»", "\ue000"]:
            chunks = copy.byte_shutter.segment([text])
            self.assertEqual(b''.join(raw_bytes(c) for frame in chunks for c in frame), text.encode())
        env = ProbeEnv(max_rounds=1)
        env.set_tools(copy, teach_controls=False)
        env.question = dict(context_tokens=["blue", "sky"], answer="sky")
        env.reset()
        copy.register_prompt_tokens(env.get_initial_context())
        copy.activate_context(env.get_initial_context())
        self.assertTrue(any(copy.vocab[c] in copy._ctx_activation for c in copy._compound_tokens))
        env.step(env.options.index("«readActivation»"))
        self.assertEqual(env.step(env.options.index("«submit»"))[3]["correct"], True)
        copy.load_state_dict(TokenGraphWorldModel().state_dict())
        self.assertIsNone(copy.byte_shutter)

    def test_benchmark(self):
        wm = TokenGraphWorldModel()
        wm.enable_shutter()
        wm.byte_shutter.learn(wm, ['context'])
        counts = wm.byte_shutter.counts.copy()
        edges = {k:list(e) for k,e in wm._edges.items()}
        result = probe(wm,build_an(wm),None,trainer.ENABLED_CONTROLS,
                       [dict(id='q',context_tokens=['unseen'],answer='target')])
        self.assertIn('q', result)
        self.assertEqual(wm.byte_shutter.counts, counts)
        self.assertEqual(wm._edges, edges)
        self.assertNotIn('target', wm.vocab)

    def test_growth(self):
        with tempfile.TemporaryDirectory() as root, patch.object(trainer, 'HISTORY_PATH', str(Path(root)/'h')):
            trainer.append_history(1, {}, {}, {}, wm_nodes=30, shutter=dict(bytes=500,symbols=500,created=30))
            trainer.append_history(2, {}, {}, {}, wm_nodes=31, shutter=dict(bytes=600,symbols=550,created=34))
            row = json.loads(Path(trainer.HISTORY_PATH).read_text())[-1]['byte_shutter']
            self.assertEqual((row['new_nodes'],row['removed_nodes'],row['epoch_bytes_per_symbol']), (4,3,2))
