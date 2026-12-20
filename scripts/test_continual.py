import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts import continual as c
from scripts.train_focused import build_an
from scripts.sandbox_eval import ProbeEnv
from src.data_generators.textprod_db import TextProdDB
from src.world_model import TokenGraphWorldModel


class ContinualTests(unittest.TestCase):
    def test_ramp_and_tier(self):
        env = ProbeEnv(max_rounds=1)
        q = dict(context_tokens=["colour"], answer="blue", difficulty_tier=1)
        env.question = q
        state = {}
        for i, alpha in [(0,.5),(16000,1.),(48000,2.),(80000,2.)]:
            state["answers"] = i
            c.begin(state, env)
            env.reset()
            env.string_buffer.extend(["blue", "blue"])
            _, reward, _, info = env.step(env.options.index("«submit»"))
            self.assertEqual(info["outcome"], "partial")
            self.assertAlmostEqual(reward, 3*.5**alpha-.04)
        for _ in range(20):
            c.begin(state, env)
            for i in range(10):
                env.on_answer(q, [], dict(exact_match=i<2))
            c.finish(state, env)
        self.assertEqual(state["tier"], 2)

    def test_exact_only_checkpoint(self):
        env = ProbeEnv(max_rounds=1)
        env.question = dict(context_tokens=["city"], answer="New York")
        for strict, output, accepted in [
            (True, "new YORK", True), (True, "in New York", False),
            (True, "New York New York", False), (True, "New", False),
            (False, "in New York", True),
        ]:
            state = {"exact_only": True} if strict else {}
            c.begin(state, env)
            env.reset()
            env.string_buffer.extend(output.split())
            _, reward, _, info = env.step(env.options.index("«submit»"))
            self.assertEqual(info["correct"], accepted)
            self.assertEqual(reward > 0, accepted)
            self.assertEqual(c.finish(state, env)["exact_only"], strict)

    def test_uniform_sampling(self):
        db = TextProdDB()
        active = [dict(answer="a", difficulty_tier=1, attempts=1000, source="math"),
                  dict(answer="b", difficulty_tier=10, attempts=0, source="facts"),
                  dict(answer="c", difficulty_tier=5, attempts=20, source="math")]
        db.questions = active + [dict(answer="d", retired=True), dict(answer="")]
        with patch("random.choice", side_effect=active) as choose:
            for tier, expected in zip([1, 5, 10], active):
                self.assertIs(db.sample_question(tier), expected)
                choose.assert_called_once_with(active)
                choose.reset_mock()
        db.questions = db.questions[3:]
        self.assertIsNone(db.sample_question())

    def test_retry(self):
        db = TextProdDB.__new__(TextProdDB)
        db.stats = {}
        q = dict(retired=True, attempts=300, correct_count=0, retire_reason="hopeless")
        db.questions = [q]
        with patch("random.random", return_value=0):
            self.assertEqual(db.unretire_sample(), 1)
            self.assertEqual(q["attempts"], 300)
            self.assertEqual(q["retry_start_attempts"], 300)

    def test_replay(self):
        torch.manual_seed(42)
        state = {}
        env = SimpleNamespace()
        c.begin(state, env)
        wm = TokenGraphWorldModel()
        wm.input_mode = "direct_v1"
        wm.observe_sequence(["red","blue","yellow"])
        plan = ["«writeTop»", "«submit»"]
        for i in range(80):
            token = str(i)
            wm.observe_sequence([token,"red"])
            q = dict(context_tokens=[token], answer="blue", distractors=["yellow","red"])
            env.on_answer(q, plan, dict(exact_match=True))
        self.assertEqual(len(state["ranking"]), 64)
        self.assertEqual(len(state["policy"]), 32)
        env.on_answer(dict(q, answer=token), ["«submit»"], dict(exact_match=True))
        self.assertTrue(all(len(r["plan"]) == 2 for r in state["policy"].values()))
        an, scorer = build_an(wm), build_an(wm)
        old = dict(wm._edges)
        report = c.reflect(state, wm, an, scorer, 50)
        self.assertEqual(old, wm._edges)
        self.assertTrue(an.training and scorer.training)
        self.assertIn("after", report["ranking"])
        self.assertFalse(report["policy"]["accepted"])

    def test_guard(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(2))

            def forward(self, pair):
                return self.bias.expand(len(pair[0]), 2), None

        for disagree in [True, False]:
            model = Tiny()
            groups = {hex(i): [dict(ctx=torch.zeros(1), opts=torch.zeros(2,1),
                                    target=int(disagree and i%4 == 0))] for i in range(8)}
            result = c.guarded_step(model, groups, {})
            self.assertEqual(result["accepted"], not disagree)
            self.assertEqual(bool(model.bias.detach().abs().sum()), not disagree)
