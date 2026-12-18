import copy
import json
import unittest
from unittest.mock import Mock
from scripts.reset_image_scores import reset, ROOT
from scripts.sandbox_eval import ProbeEnv
from src.environments.text_production import TextProductionEnv
from src.world_model import TokenGraphWorldModel

Q = dict(id="trial", image=list(bytes.fromhex('3e3e3c3838787030')),
         context_tokens=["Handwritten","digit","="], answer="8",q_type="image_digit")


class ImageScoring(unittest.TestCase):
    def test_train_and_probe(self):
        for kind in (ProbeEnv, TextProductionEnv):
            for output,valid in [('8',True), ('0 p x 8',False), ('this is an image',False),
                                 ('this is an image 8',False),(' 8 ',True),
                                 ('this is an image 8 9',False),('this is an image 0',False),
                                 ('extra this is an image 8',False), ('this is an image 8.',False)]:
                with self.subTest(env=kind,output=output):
                    e = kind(max_rounds=1)
                    e.question = Q
                    e._db = Mock()
                    e._db.sample_question.return_value = Q
                    e.reset()
                    self.assertNotIn("8",e.get_initial_context())
                    self.assertFalse(e.string_buffer)
                    e.string_buffer = output.split()
                    _,reward,_,info=e.step(e.options.index("«submit»"))
                    self.assertEqual(info["correct"],valid)
                    self.assertEqual(info["exact_match"],valid)
                    self.assertEqual(info["precision_bonus"]>0,valid)
                    self.assertEqual(reward>0,valid)
                    if kind is TextProductionEnv:
                        e._db.record_attempt.assert_called_once_with("trial",valid)
                    else:
                        e._db.record_attempt.assert_not_called()

    def test_forced_and_slots(self):
        for output,hit in [("8",True),("this is an image 8",False)]:
            e=ProbeEnv(max_rounds=1,max_steps_per_round=1)
            e.question=Q
            e.reset()
            e.string_buffer=[output]
            info=e.step(e.options.index("«optionState»"))[3]
            self.assertTrue(info["forced_submit"])
            self.assertEqual(info["correct"],hit)

    def test_ascii_collision(self):
        wm=TokenGraphWorldModel()
        wm.enable_shutter()
        e=ProbeEnv(max_rounds=1)
        e.set_tools(wm,teach_controls=False)
        e.question=Q
        e.reset()
        self.assertIn(wm.vocab["8"],wm._ctx_activation)
        for action in ("«readActivation»","«submit»"):
            info=e.step(e.options.index(action))[3]
        self.assertIn("8", info["selected"].split())
        self.assertFalse(info["correct"])

    def test_reset_once(self):
        pilot=json.loads((ROOT/"data/vision/pilot.json").read_text())
        rows=copy.deepcopy(pilot["questions"])
        for q in rows:
            q.update(attempts=2,correct_count=1,last_used=123)
        other=dict(id="unrelated",attempts=5,correct_count=2)
        data=dict(stats=dict(total_attempts=285),questions=rows+[other.copy()])
        self.assertEqual(reset(data,pilot),(280,140))
        self.assertEqual(data["stats"]["total_attempts"],5)
        self.assertEqual(data["questions"][-1],other)
        self.assertTrue(all(q["attempts"]==q["correct_count"]==q["last_used"]==0 for q in rows))
        rows[0]["attempts"]=1
        self.assertIsNone(reset(data,pilot))
        self.assertEqual(rows[0]["attempts"],1)
