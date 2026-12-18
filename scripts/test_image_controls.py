import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch, Mock
from PIL import Image
from scripts.sandbox_eval import ProbeEnv
from scripts.train_incremental import ENABLED_CONTROLS
from src.environments.sandbox import SandboxEnv, HOME
from src.environments.text_production import TextProductionEnv
from src.tools.image_gen import encode, generate, render
from src.world_model import TokenGraphWorldModel
from src.world_model.shutter import label, raw_bytes

FRAME = bytes.fromhex("8040201008040201")


def act(env, name):
    return env.step(env.options.index("«" + name + "»"))[3]


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.wm.enable_shutter()
        self.wm.input_mode = "direct_v1"
        self.env = ProbeEnv(max_rounds=1)
        self.env._enabled_controls = ENABLED_CONTROLS
        self.env.question = dict(context_tokens=["draw"], answer="secret")
        self.env.set_tools(self.wm, teach_controls=False)
        self.env.reset()

    def test_all_bytes(self):
        for i in range(0,256,8):
            rows = bytes(range(i,i+8))
            _,png = generate([label(bytes([x])) for x in rows])
            self.assertEqual(encode(png), rows)
            self.assertEqual(b"".join(raw_bytes(x) for frame in self.wm.byte_shutter.segment(rows)
                                      for x in frame), rows)
        with Image.open(BytesIO(render(FRAME))) as image:
            self.assertEqual(image.size,(8,8))
            for y in range(8):
                for x in range(8):
                    self.assertEqual(bool(image.getpixel((x,y))), x==y)
        self.assertEqual(generate(["a"])[0], b"a"+bytes(7))
        self.assertEqual(generate(["123456789"])[0], b"12345678")
        self.assertEqual(encode(Image.new("RGBA",(32,16),(255,255,255,0))),bytes(8))
        for invalid in ([1], [256]*8, b"", b"abc"):
            with self.assertRaises((ValueError,OSError)):
                encode(invalid)

    def test_frame(self):
        e = self.env
        self.assertNotIn("«imageState»",e.options)
        e.question["image"] = list(FRAME)
        e.reset()
        self.assertEqual(e.image_buffer,FRAME)
        self.assertFalse(e.string_buffer or e.option_slots)
        self.assertNotIn("secret",self.wm.vocab)
        self.assertEqual(len(self.wm._ctx_activation),8)
        self.wm.clear_context_activation()
        act(e,"imageRow")
        self.assertEqual(self.wm._ctx_activation[self.wm.vocab[label(FRAME[:1])]],1)
        act(e,"imageRow")
        self.assertEqual(self.wm._ctx_activation[self.wm.vocab[label(FRAME[1:2])]],1)
        act(e,"imageState")
        self.assertEqual(e._image_row,0)
        self.assertEqual(e.string_buffer,[])
        act(e,"submit")
        self.assertIsNone(e.image_buffer)

    def test_generate(self):
        e = self.env
        self.assertNotIn("«imageGen»",e.options)
        e.present_image(bytes(8))
        draft = [label(bytes([x])) for x in FRAME]
        e.string_buffer = draft.copy()
        e._refresh_options()
        before = len(self.wm._edges)
        with tempfile.TemporaryDirectory() as tmp:
            e.image_path = Path(tmp)/"latest.png"
            self.assertEqual(act(e,"imageGen")["tool_status"],"image_generated")
            self.assertEqual(encode(e.image_path.read_bytes()),FRAME)
            self.assertEqual(e.image_path.read_bytes(),e.image_output)
        self.assertEqual(e.image_buffer,bytes(8))
        self.assertEqual(e.string_buffer,draft)
        self.assertEqual(len(self.wm._edges),before)
        self.assertTrue(all(self.wm.vocab[t] in self.wm._ctx_activation for t in draft))

    def test_training_step(self):
        from scripts.train_focused import build_an, collect_episodes
        e = TextProductionEnv(max_rounds=1, max_steps_per_round=2)
        e._db = Mock()
        e._db.sample_question.return_value = dict(id="trial", context_tokens=["draw"],
                                                   answer="secret", image=list(FRAME))
        e._enabled_controls = {"«imageRow»"}
        an = build_an(self.wm)
        e.set_tools(self.wm, an=an, teach_controls=False)
        steps, _, counts, *_ = collect_episodes(self.wm, an, e, batch_size=1)
        self.assertEqual(len(steps),2)
        self.assertEqual(counts["«imageRow»"],2)
        self.assertEqual(self.wm.byte_shutter.counts["bytes"],8 + len(" ".join(e.get_initial_context()).encode()))
        self.assertNotIn("secret",self.wm.vocab)

    def test_rounds(self):
        e = TextProductionEnv(max_rounds=2,max_steps_per_round=1)
        e.set_tools(self.wm, teach_controls=False)
        q = dict(id="id",answer="secret",context_tokens=["draw"])
        e._db = Mock()
        e._db.sample_question.side_effect = [dict(q,image=list(FRAME)),q]
        e.reset()
        self.assertEqual(e.image_buffer,FRAME)
        self.assertTrue(act(e,"imageRow")["forced_submit"])
        self.assertIsNone(e.image_buffer)
        self.assertNotIn("«imageRow»",e.options)

    def test_sandbox(self):
        with patch("src.environments.sandbox.refresh_news_cache"):
            e = SandboxEnv(max_rounds=2)
            e.page_images[HOME] = render(FRAME)
            e.set_tools(self.wm, teach_controls=False)
            e.reset()
            self.assertEqual(e.image_buffer,FRAME)
            self.wm.reset_memory()
            e.activate_frame(learn=True)
            self.assertEqual(self.wm.byte_shutter.counts["bytes"],8)
            self.assertTrue(self.wm._ctx_activation)
            act(e,"imageState")
            act(e,"submit")
            self.assertIsNone(e.image_buffer)

    def test_direction(self):
        w,e = self.wm,self.env
        w.observe_sequence(["before", "pivot", "after"])
        e.string_buffer = ["pivot"]
        w.clear_context_activation()
        act(e,"query_sequence")
        self.assertIn(w.vocab["before"],w._ctx_activation)
        self.assertIn(w.vocab["after"],w._ctx_activation)
        e.string_buffer = ["pivot"]
        for direction,hit,miss in [("forward","after","before"),("backward","before","after")]:
            w.clear_context_activation()
            self.assertEqual(act(e,"query_"+direction)["navigation_hits"],1)
            self.assertIn(w.vocab[hit],w._ctx_activation)
            self.assertNotIn(w.vocab[miss],w._ctx_activation)
            self.assertEqual(e.string_buffer,["pivot"])
