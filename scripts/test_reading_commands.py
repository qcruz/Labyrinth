import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.self_test_round import ObservationRound, reinforce
from scripts.train_focused import build_an
from scripts.train_incremental import run_sandbox_observation
from src.data_generators.textprod_db import TextProdDB
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.environments.reading_commands import _active
from src.world_model import TokenGraphWorldModel
from src.world_model.byte_test import ByteTests, watching
from src.world_model.observation_stream import present_text


class Commands(unittest.TestCase):
    def setUp(self):
        self.w = TokenGraphWorldModel()
        self.w.input_mode = "encoded_v1"
        self.w.stream_rounds = self.w.round_tests = self.w.sparse_reward = True
        self.w.command_navigation = True
        self.w.enable_shutter()
        self.w.register_control_tokens(ALL_CONTROL_TOKENS)
        self.model = build_an(self.w)
        self.t = ByteTests(structured=True)

    def session(self, outputs, steps):
        responses = iter(outputs)
        original = ObservationRound._score_text
        def submit(env, info):
            env._pending_answers = None
            output = next(responses, "wrong")
            if output is None:
                # Test fixture supplies the exact observation at scoring time.
                from src.world_model.shutter import label
                output = label(bytes([env.reveal()]))
            env.string_buffer = [output]
            return original(env, info)
        with tempfile.TemporaryDirectory() as folder, watching(self.t, self.model, "sandbox"), \
                patch.object(ObservationRound, "_score_text", submit):
            stats = run_sandbox_observation(self.w, self.model, max_steps=steps, trial_dir=folder)
            rows = [json.loads(line) for line in (Path(folder)/"trial.jsonl").read_text().splitlines()]
        self.assertIsNone(_active.get())
        return stats, rows

    def test_exact_route_and_no_command_reward(self):
        with patch("scripts.self_test_round.reinforce", wraps=reinforce) as feedback:
            stats, rows = self.session(["readxz", "nextxz", "backxz", "homexz"], 6)
        routes = [r for r in rows if r["type"] == "command"]
        self.assertEqual([(r["destination"],r["offset"]) for r in routes],
                         [("library",0),("library",15),("library",0),("home",0)])
        self.assertEqual(stats["command_matches"], 4)
        self.assertEqual(stats["after_command_tests"], 4)
        self.assertEqual(stats["after_command_hits"], 0)
        self.assertIn("bookaxz", self.w.vocab)
        self.assertEqual(self.t.metrics["earned"], 0)
        self.assertEqual(feedback.call_count, self.t.totals["tests"] + 4)
        self.assertIn("readxz",self.w.vocab)
        self.assertIn("nextxz",self.w.vocab)

    def test_one_delayed_hit(self):
        with patch("scripts.self_test_round.reinforce", wraps=reinforce) as feedback:
            stats, _ = self.session(["readxz", None], 3)
        self.assertEqual(stats["after_command_hits"], 1)
        self.assertEqual(self.t.totals["correct"], 1)
        first, delayed, following = feedback.call_args_list
        self.assertIs(first.args[1], delayed.args[1])
        self.assertEqual(first.kwargs["earned"], 0)
        self.assertGreater(delayed.kwargs["earned"], 0)
        self.assertEqual(delayed.kwargs["earned"], following.kwargs["earned"])
        self.assertEqual(self.t.metrics["earned"], following.kwargs["earned"])

    def test_rejected_phrases_and_no_timeout_navigation(self):
        stats, rows = self.session(["READXZ", "readxz ", "please readxz", "nextxz"], 62)
        self.assertEqual(stats["command_matches"], 0)
        self.assertGreaterEqual(stats["command_opportunities"], 4)
        self.assertEqual({r["page"] for r in rows if r["type"]=="step"}, {"home"})
        self.assertNotIn("nextxz", self.w.vocab)

    def test_prefix_committed_before_prediction(self):
        def inspect(t, network, wm, prefix, actual, *unused):
            self.assertEqual(wm.byte_shutter.counts["bytes"], len(prefix))
            self.assertNotIn("unseen", wm.vocab)
            self.assertEqual(actual, 32)
            return 0
        with watching(self.t,self.model,"training"), patch.object(self.t.stop_rng,"randrange",return_value=6), \
                patch("scripts.self_test_round.run_round",side_effect=inspect):
            present_text(self.w,"output unseen",question=True)
        self.assertEqual(self.w.byte_shutter.counts["bytes"], 13)
        self.assertIn("unseen",self.w.vocab)

    def test_copy_examples_once(self):
        db = TextProdDB()
        self.assertEqual(db.add_command_examples(), 90)
        self.assertEqual(db.add_command_examples(), 0)
        self.assertTrue(any(q["context_tokens"] == ["output","xxzy"] and q["answer"]=="xxzy"
                            for q in db.questions))
