"""Exercise the live control dispatch without reading or writing training DBs."""
import unittest
from unittest.mock import patch

import torch

from scripts.sandbox_eval import ProbeEnv
from scripts.train_focused import build_an
from src.environments.control_env import CTRL_OPTION_STATE, CTRL_SUBMIT, CTRL_CLEAR_TEXT
from src.environments.sandbox import SandboxEnv, GAME, WRITING
from src.environments.sequence_completion import SequenceCompletionEnv
from src.world_model.token_graph_world_model import TokenGraphWorldModel


def act(env, token):
    return env.step(env.options.index(token))[3]


def probe(limit=12):
    env = ProbeEnv(max_rounds=1, max_steps_per_round=limit)
    env.question = {"context_tokens": ["city"], "answer": "New York"}
    env.reset()
    return env


class OptionTests(unittest.TestCase):
    def test_slots(self):
        env = probe()
        self.assertEqual(env.option_slots, ())
        self.assertTrue(act(env, CTRL_OPTION_STATE)["option_state_empty"])
        env.string_buffer = ["same", "draft"]
        for i in range(7):
            self.assertEqual(act(env, CTRL_OPTION_STATE)["option_slot"], i + 1)
        env.string_buffer = ["other"]
        self.assertTrue(act(env, CTRL_OPTION_STATE)["option_slots_full"])
        self.assertEqual(env.option_slots, ("same draft",) * 7)
        env.reset()
        self.assertEqual(env.option_slots, ())

    def test_buffer_independence(self):
        for limit in [2, 12]:
            env = probe(limit)
            env.string_buffer = ["New", "York"]
            act(env, CTRL_OPTION_STATE)
            self.assertEqual(env.string_buffer[:2], ["New", "York"])
            info = act(env, CTRL_CLEAR_TEXT)
            if limit == 12:
                self.assertEqual(env.option_slots, ("New York",))
                info = act(env, CTRL_SUBMIT)
            else:
                self.assertTrue(info["forced_submit"])
            self.assertTrue(info["exact_match"])
            self.assertEqual(env.option_slots, ())

    def test_comparison_before_grading(self):
        env = probe()
        graph = TokenGraphWorldModel()
        graph.observe_sequence(["city", "New", "York", "Jersey"])
        env.set_tools(graph, an=build_an(graph), teach_controls=False)
        env._scoring_an = build_an(graph)
        for word in ["Jersey", "York"]:
            env.string_buffer = ["New", word]
            act(env, CTRL_OPTION_STATE)
        # The answer is present, but only the model's selected slot is graded.
        with patch.object(env._scoring_an, "forward",
                          return_value=(torch.tensor([[2., 1.]]), None)):
            info = act(env, CTRL_SUBMIT)
        self.assertFalse(info["correct"])
        self.assertEqual(info["selected"], "New Jersey")
        self.assertEqual(info["submit_data"]["correct_idx"], 1)
        opts = info["submit_data"]["opt_t"]
        self.assertEqual(opts.size(0), 2)
        self.assertFalse(torch.equal(opts[0], opts[1]))
        self.assertEqual(env.option_slots, ())

    def test_real_scorer_with_shared_capacity(self):
        env = SequenceCompletionEnv(max_rounds=1)
        graph = TokenGraphWorldModel()
        graph.observe_sequence(["one", "two", "three", "four", "five", "six", "seven"])
        env.set_tools(graph, an=build_an(graph))
        env._scoring_an = build_an(graph)
        choices = ["one", "two", "three", "four", "five", "six"]
        with patch.object(env, "_get_content_options", return_value=(choices, 1)):
            env.reset()
        env.string_buffer = ["seven"]
        self.assertEqual(act(env, CTRL_OPTION_STATE)["option_slot"], 7)
        self.assertTrue(act(env, CTRL_OPTION_STATE)["option_slots_full"])
        info = act(env, CTRL_SUBMIT)
        self.assertEqual(len(info["wm_signal"]), 7)
        self.assertEqual(info["content_options"], choices + ["seven"])
        self.assertEqual(env.option_slots, ())

    def test_multiple_choice(self):
        env = SequenceCompletionEnv(max_rounds=2)
        env.reset()
        self.assertTrue(env.option_slots)
        self.assertEqual(env.option_slots, tuple(env._get_content_options()[0]))
        self.assertTrue(act(env, CTRL_SUBMIT)["new_question"])
        self.assertEqual(env.option_slots, tuple(env._get_content_options()[0]))
        act(env, CTRL_SUBMIT)
        self.assertEqual(env.option_slots, ())

    @patch("src.environments.sandbox.refresh_news_cache")
    @patch("src.environments.sandbox._load_library_books", return_value=[])
    def test_sandbox(self, *_):
        env = SandboxEnv(max_rounds=2)
        env._page_sequence = [GAME, WRITING]
        env.reset()
        original = tuple(env._content_options)
        self.assertTrue(original)
        self.assertEqual(env.option_slots, original)
        env.string_buffer = ["model", "draft"]
        self.assertEqual(act(env, CTRL_OPTION_STATE)["option_slot"], len(original)+1)
        self.assertEqual(env.option_slots, original + ("model draft",))
        act(env, CTRL_SUBMIT)
        self.assertEqual(env.option_slots, tuple(env._content_options))
        self.assertNotIn("model draft", env.option_slots)
        act(env, CTRL_SUBMIT)
        self.assertEqual(env.option_slots, ())
