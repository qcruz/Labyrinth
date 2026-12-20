"""Sandbox contracts using local fixtures. No trainer lifecycle operations."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.environments import sandbox as sb
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from scripts import train_incremental as trainer, sandbox_eval


class Exploration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wm = TokenGraphWorldModel()
        self.wm.observe_sequence(["blue", "sky"])
        with patch.object(sb, "_load_library_books", return_value=[]):
            self.env = sb.SandboxEnv(max_rounds=8)
        self.env.notes_path = self.root / "notes.jsonl"
        self.env.set_tools(self.wm, teach_controls=False)

    def start(self, *pages):
        self.env._page_sequence = list(pages)
        self.env.reset()
        return self.env

    def act(self, name):
        return self.env.step(self.env.options.index("«"+name+"»"))[3]["visit"]["io"]

    def test_budget(self):
        e = self.start(sb.WRITING, sb.HOME)
        self.assertEqual(self.act("absorb")["absorption"], "empty")
        e.string_buffer = ["blue", "sky"]
        for action in ["absorbWeak", "absorb", "absorbSelective"]:
            self.assertEqual(self.act(action)["absorption"], "saved")
        self.assertEqual(self.act("absorb")["absorption"], "capped")
        self.act("skip")
        self.assertFalse(e.notes_path.exists())
        e.string_buffer = ["green"]
        self.assertEqual(self.act("absorb")["absorption"], "saved")
        self.assertEqual(e._compute_summary()["absorptions"], 4)

    def test_route_and_read(self):
        e = self.start(sb.GAME, sb.PYTHON, sb.READING)
        e._steps_this_round = e.max_steps_per_round - 1
        e.string_buffer = ["reading"]
        self.assertEqual(self.act("skip")["destination"], sb.READING)
        self.assertFalse(e.option_slots)
        self.assertEqual(e._game_attempts, 0)
        self.assertEqual(self.act("query_forward")["passage_start"], 15)
        self.assertEqual(self.act("query_backward")["passage_start"], 0)
        self.assertFalse(e.string_buffer)
        self.assertEqual(self.act("skip")["destination"], sb.GAME)
        self.assertTrue(e.option_slots)

    def test_game_and_writing_observable(self):
        e = self.start(sb.GAME, sb.WRITING, sb.HOME)
        result = self.act("submit")["game_result"]
        self.wm.clear_context_activation()
        e.activate_frame()
        self.assertIn(self.wm.vocab[result], self.wm._ctx_activation)
        self.assertFalse(e.string_buffer)
        e.string_buffer = ["sample"]
        self.assertEqual(self.act("submit")["note"], "saved")
        self.assertIn(self.wm.vocab["saved"], self.wm._ctx_activation)
        self.assertFalse(e.string_buffer)

    def test_continual_commit_and_timeout(self):
        model = trainer.build_an(self.wm)
        from src.world_model.byte_test import ByteTests, learn_input
        tests = ByteTests(interval=1)
        initial = model.policy_head.weight.clone()
        panel = [dict(id=str(i), context_tokens=["blue"], answer="sky") for i in range(100)]
        first = {q["id"]:(True, True, True, False) for q in panel}
        second = {q["id"]:(False, True, True, False) for q in panel}
        def run(graph, policy, *args, clock):
            graph.observe_sequence(["learned", "here"])
            learn_input(graph, b'ab')
            self.updated = policy.policy_head.weight.clone()
            args[-1].append({})
            clock.submit(["more", "time"], 320)
            return dict(actions=324, updates=6, timed_out=self.timeout)
        with patch.object(trainer, "__file__", str(self.root/"scripts/demo.py")), \
                patch.object(sandbox_eval, "probe_questions", return_value=panel), \
                patch.object(sandbox_eval, "probe", side_effect=[first, second]*2), \
                patch.object(trainer, "run_sandbox_observation", side_effect=run), \
                patch.dict("os.environ", {"LABYRINTH_SKIP_SNAPSHOT":"1"}):
            (self.root/"logs").mkdir()
            for self.timeout in [True, False]:
                saved = {}
                row = trainer.paired_sandbox(self.wm, model, None, None, 25, persist=True, time_state=saved, byte_tests=tests)
                self.assertEqual(row["planned_actions"], 324)
                self.assertEqual(saved.get("budget", 320), 320 if self.timeout else 324)
                self.assertEqual(row["applied"], not self.timeout)
                self.assertEqual("learned" in self.wm.vocab, not self.timeout)
                torch.testing.assert_close(model.policy_head.weight, initial if self.timeout else self.updated)
                self.assertFalse(torch.equal(initial, self.updated))
                self.assertEqual(tests.totals['tests'],0 if self.timeout else 1)
                self.assertEqual(row['sandbox_self_tests']['tests'],1)
