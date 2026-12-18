import unittest
from unittest.mock import Mock, patch
from scripts.build_media_curriculum import build
from scripts.sandbox_eval import ProbeEnv
from src.data_generators.textprod_db import TextProdDB
from src.environments.text_production import TextProductionEnv
from src.world_model.shutter import label


def act(env, action):
    env._refresh_options()
    return env.step(env.options.index("«"+action+"»"))[3]


def draft(q):
    _, op, *args = q["context_tokens"][:-1]
    if op == "copy":
        return args
    if op == "reverse":
        return args[::-1]
    if op == "repeat":
        return args[:2]*2
    if op == "white":
        i = int(args[1])-1
        data = [0]*i+[255] if args[0] == "row" else [128>>i]*8
    else:
        data = [0]*8
        data[int(args[1])-1] = 255
        data *= int(args[-2])
    return [label(bytes([b])) for b in data]


class Curriculum(unittest.TestCase):
    def test_import(self):
        db = TextProdDB()
        self.assertEqual(db._import_media_curriculum(),332)
        self.assertEqual(db.questions,build())
        db.record_attempt(db.questions[0]["id"],True)
        self.assertEqual(db._import_media_curriculum(),0)
        self.assertEqual(db.questions[0]["correct_count"],1)

    @patch("src.environments.text_production._maybe_save_db")
    def test_all(self, save):
        for q in build():
            e = TextProductionEnv(max_rounds=1)
            e._db = Mock()
            e._db.sample_question.return_value = q
            e.reset()
            if "generate" in q:
                self.assertIsNone(e.image_buffer)
                self.assertIsNone(e.audio_buffer)
                e.string_buffer = draft(q)
                act(e,q["generate"]+"Gen")
            else:
                e.string_buffer = q["answer"].split()
            self.assertTrue(act(e,"submit")["correct"],q)
            e._db.record_attempt.assert_called_once_with(q["id"],True)

    def test_probe_and_forced(self):
        for kind in ("image","audio"):
            q = next(q for q in build() if q.get("generate")==kind)
            e = ProbeEnv(max_rounds=1)
            e.question = q
            for action in (None, "audioGen" if kind=="image" else "imageGen",kind+"Gen"):
                e.reset()
                e.string_buffer = [q["answer"]]
                if action:
                    act(e,action)
                self.assertFalse(act(e,"submit")["correct"])
            e.reset()
            e.string_buffer = draft(q)
            act(e,kind+"Gen")
            self.assertTrue(act(e,"submit")["correct"])
            e.reset()
            self.assertFalse(act(e,"submit")["correct"])
            e = ProbeEnv(max_rounds=1,max_steps_per_round=1)
            e.question = q
            e.reset()
            e.string_buffer = draft(q)
            info = act(e,kind+"Gen")
            self.assertTrue(info["forced_submit"] and info["correct"])
