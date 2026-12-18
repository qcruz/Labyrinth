import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scripts.build_audio_questions import build
from scripts.sandbox_eval import ProbeEnv
from scripts.train_incremental import ENABLED_CONTROLS
from src.environments.sandbox import SandboxEnv, WEB, LISTENING
from src.tools import audio_gen as sound
from src.tools import web_encoder as web
from src.world_model import TokenGraphWorldModel
from src.world_model.shutter import raw_bytes


def act(env, token):
    return env.step(env.options.index("«"+token+"»"))[3]


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.wm = TokenGraphWorldModel()
        self.wm.enable_shutter()
        self.wm.input_mode="direct_v1"
        self.env=ProbeEnv(max_rounds=1)
        self.env.set_tools(self.wm,teach_controls=False)
        self.env._enabled_controls=ENABLED_CONTROLS
        self.env.question=dict(context_tokens=["Sound","pitch","="],answer="low")
        self.env.reset()

    def test_codec(self):
        self.assertEqual(sound.encode(sound.wav(np.zeros(8000))),bytes(64))
        low = sound.encode(sound.wav(.4*np.sin(2*np.pi*256*np.arange(8000)/8000)))
        self.assertEqual(low.index(max(low)),1)
        for invalid in (b'broken',[],[256]*64,[1]*65):
            with self.assertRaises(ValueError):
                sound.encode(invalid)
        with self.assertRaises(ValueError):
            sound.generate([])

    def test_separation(self):
        bank=build()
        states=set()
        for rows in bank.values():
            self.assertEqual(len(rows),55)
            for q in rows:
                self.wm.clear_context_activation()
                self.wm.activate_bytes(sound.stream_bytes(q['audio']))
                states.add(tuple(sorted(self.wm._ctx_activation.items())))
        self.assertEqual(len(states),110)

    def test_controls(self):
        e=self.env
        self.assertNotIn("«audioState»",e.options)
        e.question["audio"] = list(range(64))
        e.reset()
        self.assertFalse(e.string_buffer or e.option_slots)
        self.assertNotIn("low",self.wm.vocab)
        e.activate_frame(learn=True)
        self.assertEqual(self.wm.byte_shutter.counts['bytes'],64)
        act(e,'audioSlice')
        self.assertEqual(e._audio_slice,1)
        act(e,'audioState')
        self.assertEqual(e._audio_slice,0)
        before=e.audio_buffer
        e.string_buffer=["hello"]
        e._refresh_options()
        with tempfile.TemporaryDirectory() as tmp:
            e.audio_path=Path(tmp)/'out.wav'
            self.assertEqual(act(e,'audioGen')['tool_status'],'audio_generated')
            self.assertEqual(e.audio_path.read_bytes(),e.audio_output)
            self.assertTrue(any(sound.encode(e.audio_output)))
        self.assertEqual(e.audio_buffer,before)
        self.assertEqual(e.string_buffer,["hello"])
        self.assertEqual(self.wm.byte_shutter.counts['bytes'],64)
        e.string_buffer=['low','high']
        self.assertFalse(act(e,'submit')['correct'])
        self.assertIsNone(e.audio_buffer)
        e.reset()
        e.string_buffer=['LOW']
        self.assertTrue(act(e,'submit')['exact_match'])

    def test_web(self):
        e=self.env
        src=b'<p>'+bytes(range(80))+b'</p>'
        e.present_web(src)
        e.activate_frame(learn=True)
        self.assertEqual(self.wm.byte_shutter.counts['bytes'],len(src))
        self.assertEqual(b''.join(raw_bytes(t) for chunk in self.wm.byte_shutter.segment(src) for t in chunk),src)
        act(e,'webNext')
        self.assertEqual(e._web_position,32)
        act(e,'webState')
        self.assertEqual(e._web_position,0)
        self.assertFalse(e.string_buffer)
        self.assertEqual(len(web.encode(b'x'*8000)),4096)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            web.capture(0,src,root)
            self.assertEqual(web.seed(self.wm,root),0)
            (root/'dashboard').mkdir()
            (root/'dashboard/config.json').write_text(json.dumps(dict(wm_feed_sources=dict(web_pages=True))))
            self.assertEqual(web.seed(self.wm,root),len(src))

    def test_pages(self):
        with patch("src.environments.sandbox.refresh_news_cache"):
            env=SandboxEnv(max_rounds=3)
            env.set_tools(self.wm,teach_controls=False)
            env._page_sequence=[LISTENING,WEB]
            env.reset()
            self.assertIsNotNone(env.audio_buffer)
            first = act(env,'audioSlice')['visit']
            self.assertEqual(first["page"], LISTENING)
            self.assertEqual(len(first["io"]["audio"]), 128)
            env.string_buffer = ["draft"]
            end = act(env,'submit')['visit']
            self.assertEqual(end["page"], LISTENING)
            self.assertEqual(end["io"]["before"], "draft")
            self.assertIsNone(env.audio_buffer)
            self.assertIsNotNone(env.web_buffer)
            visit = act(env,'webNext')['visit']
            self.assertEqual(visit['page'],WEB)
            self.assertEqual(visit['round'],1)
            self.assertEqual(visit['io']['offset'],32)
            self.assertIn('HTML',visit['io']['context'])
            json.dumps(visit)
            act(env,'submit')
            self.assertIsNone(env.web_buffer)

    def test_pilot_import_and_tracking(self):
        from src.data_generators.textprod_db import TextProdDB
        db = TextProdDB()
        self.assertEqual(db._import_audio(),55)
        self.assertEqual(db._import_audio(),0)
        self.assertTrue(all(q["source"]=="tones_train" for q in db.questions))
        row = db.questions[0]
        db.record_attempt(row["id"],True)
        self.assertEqual(row["label_hits"],1)
        self.assertEqual(row["label_attempts"],1)

    def test_seed_new_checkpoint(self):
        from scripts.new_checkpoint import new_state
        with patch("src.utils.run_io.read_json_retry",return_value={"wm_feed_sources":{"web_pages":True}}):
            seeded = new_state(direct_pack=True)
        n = sum(len(raw) for raw in web.pages())
        self.assertGreater(n,0)
        self.assertEqual(seeded["web_seed_bytes"],n)
        self.assertEqual(seeded["wm_state"]["byte_shutter"]["bytes"],n)
        self.assertEqual(seeded["epoch"],0)
