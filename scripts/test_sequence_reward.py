import tempfile
import unittest
from unittest.mock import patch

from scripts.self_test_round import ObservationRound
from scripts.train_focused import build_an
from scripts.train_incremental import run_sandbox_observation
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching
from src.world_model.observation_stream import present_text
from src.world_model.shutter import label
from src.world_model.sparse_reward import sequence_score, sequence_advantage, BASE, BYTE_COST


class SequenceReward(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.w.input_mode = "encoded_v1"
        self.w.stream_rounds = self.w.round_tests = self.w.sparse_reward = True
        self.w.command_navigation = self.w.sequence_tests = True
        self.w.enable_shutter()
        self.w.register_control_tokens(ALL_CONTROL_TOKENS)
        self.model = build_an(self.w)
        self.t = ByteTests(sequence=True)

    def test_cost_and_unbounded_reward(self):
        self.assertEqual(sequence_score(b"Party", b"Paris", BASE), (3, 2, 10.))
        self.assertEqual(sequence_score(b"Pxris", b"Paris", BASE), (1, 1, 3.25))
        self.assertEqual(sequence_score(b"Paris!", b"Paris", BASE), (5, 1, 17.25))
        self.assertEqual(sequence_score(b"", b"Paris", BASE), (0, 0, -BYTE_COST))
        self.assertEqual(sequence_score(b"x"*2048, b"yy", BASE), (0, 2048, -512.))
        self.assertEqual(sequence_score(b"x"*2048, b"x"*2048, BASE), (2048, 0, 7168.))
        self.assertLess(sequence_advantage(-3., -1., 100.), 0.)
        self.assertGreater(sequence_advantage(2., -1., -100.), 0.)

    def output(self, *answers):
        values = iter(answers)
        score = ObservationRound._score_text
        def inject(env, info):
            env._pending_answers = None
            env.string_buffer = next(values, [])
            return score(env, info)
        return patch.object(ObservationRound, "_score_text", inject)

    def test_text_and_resume(self):
        text = "café " * 30 + "done"
        size = len(text.encode())
        with watching(self.t, self.model, "training"), self.output(text.split(), ["zzz"]), \
                patch.object(self.t.stop_rng, "randrange", return_value=1):
            present_text(self.w, "!" + text, question=True)
            self.t.question_answer(self.w, ["!" + text], "a")
        self.assertEqual(self.t.metrics["prefix_bytes"], size)
        self.assertEqual(self.t.metrics["submitted_bytes"], size + 3)
        self.assertEqual(self.t.metrics["wrong_bytes"], 3)
        self.assertAlmostEqual(self.t.metrics["earned"], size * BASE - 3 * BYTE_COST + self.t.metrics["bonus_points"])
        restored = ByteTests(self.t.state_dict())
        self.assertEqual(restored.summary(), self.t.summary())
        self.assertEqual(restored.summary()["multi_hit_rate"], .5)
        self.assertEqual(restored.accuracy, .5)
        self.assertTrue(restored.sequence)
        self.assertFalse(ByteTests(ByteTests(structured=True).state_dict()).sequence)

    def test_byte_slots(self):
        with self.output(["ABCDEF"], []):
            for source in ("training", "sandbox"):
                with watching(self.t, self.model, source):
                    self.t._round(self.w, self.model, b"!", memoryview(b"ABCDEp"), source, True, None, source)
        result = self.t.summary()["byte_accuracy"]
        self.assertEqual(result["training"], dict(correct=5, total=6, accuracy=5/6))
        self.assertEqual(result["sandbox"], dict(correct=0, total=1, accuracy=0))

    def test_environment_denominators(self):
        with self.output(["aXc"], ["d"], ["xy"], [], ["abc"]):
            for source, future in [("training", b"abc"), ("training", b"d"),
                                   ("sandbox", b"x"), ("sandbox", b"ignored"), ("corpus", b"abc")]:
                with watching(self.t, self.model, source):
                    self.t._round(self.w, self.model, b"!", memoryview(future), source, True, None, source)
        summary = ByteTests(self.t.state_dict()).summary()
        self.assertEqual(summary["correct_per_100"], {"training": 75., "sandbox": 100/3})
        self.assertIsNone(ByteTests(sequence=True).summary()["correct_per_100"]["sandbox"])
        result = summary["byte_accuracy"]
        self.assertEqual(result["training"], dict(correct=3, total=4, accuracy=.75))
        self.assertEqual(result["sandbox"], dict(correct=1, total=3, accuracy=1/3))
        self.assertIsNone(ByteTests(sequence=True).summary()["byte_accuracy"]["sandbox"]["accuracy"])

    def test_raw_bytes_and_overrun(self):
        self.t.remaining = 1
        with watching(self.t, self.model, "corpus"), self.output([label(b"\xff\x00")]):
            self.t.consume(b"a\xff\x00", self.model, self.w, "corpus")
        self.assertEqual(self.t.metrics["prefix_bytes"], 2)
        self.assertEqual(self.t.accuracy, 1.)

    def test_sandbox_commands_still_dispatch(self):
        with tempfile.TemporaryDirectory() as folder, watching(self.t, self.model, "sandbox"), \
                self.output(["readxz"], ["nextxz"], ["homexz"]):
            stats = run_sandbox_observation(self.w, self.model, max_steps=5, trial_dir=folder)
        self.assertEqual(stats["command_matches"], 3)
        self.assertEqual(stats["after_command_tests"], 3)
        self.assertEqual(self.t.metrics["submitted_bytes"], 18)
        self.assertGreater(self.t.metrics["wrong_bytes"], 0)
