"""Regression tests for live training inputs and interrupted saves."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.sandbox_eval import ProbeEnv
from src.utils.run_io import atomic_output, exclusive_run
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class RunIntegrityTests(unittest.TestCase):
    def test_control_changes_next_input(self):
        wm = TokenGraphWorldModel()
        wm.observe_sequence(["blue", "sky", "today"])
        env = ProbeEnv(max_rounds=1)
        env.set_tools(wm)
        env.question = {"context_tokens": ["blue", "sky"], "answer": "sky"}
        env.reset()
        wm.activate_context(env.get_initial_context())
        before = wm.get_compact_state_activated(None)[0]
        env.step(env.options.index("«dampen»"))
        wm.step_decay_activation()
        after = wm.get_compact_state_activated(None)[0]
        expected = wm._compute_activation_fingerprint(activation=wm._ctx_activation)
        self.assertFalse(torch.equal(before, after))
        torch.testing.assert_close(after, torch.tensor(expected))

    def test_interrupted_save_keeps_previous_file(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "history"
            path.write_text("saved")
            with self.assertRaises(OSError):
                with atomic_output(path) as stream:
                    stream.write("partial")
                    raise OSError("interrupted")
            self.assertEqual(path.read_text(), "saved")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_lock_releases_after_exit(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "lock"
            with exclusive_run(path):
                with self.assertRaises(RuntimeError), exclusive_run(path):
                    self.fail("duplicate trainer")
            with exclusive_run(path):
                pass

    def test_control_identity_survives_resume_and_reordering(self):
        from src.environments.control_env import ALL_CONTROL_TOKENS

        tokens = list(ALL_CONTROL_TOKENS)
        wm = TokenGraphWorldModel()
        wm.observe_sequence(["blue", "sky", "«submit»"])
        previous = dict(wm.vocab)
        edges = len(wm._edges)
        env = ProbeEnv(max_rounds=1)
        env.set_tools(wm, teach_controls=False)
        self.assertEqual(len(wm._edges), edges)
        self.assertTrue(previous.items() <= wm.vocab.items())
        self.assertEqual(wm._control_token_ids["«submit»"], 0.4)
        nodes = [wm.vocab[t] for t in tokens]
        self.assertEqual(len(set(nodes)), len(tokens))
        _, options = wm.get_compact_state_activated([[t] for t in tokens])
        ids = options[:, -2]
        self.assertTrue((ids > 0).all())
        self.assertEqual(ids.unique().numel(), len(tokens))
        restored = TokenGraphWorldModel()
        restored.load_state_dict(wm.state_dict())
        restored.register_control_tokens(tokens[::-1])
        self.assertEqual(restored.next_id, wm.next_id)
        self.assertEqual([restored.vocab[t] for t in tokens], nodes)
        _, again = restored.get_compact_state_activated([[t] for t in tokens[::-1]])
        torch.testing.assert_close(again[:, -2].flip(0), ids)

    def test_question_cost_and_forced_submit(self):
        from scripts.train_focused import _question_returns

        wm = TokenGraphWorldModel()
        env = ProbeEnv(max_rounds=1)
        env.set_tools(wm, teach_controls=False)
        env.question = {"context_tokens": ["blue"], "answer": "sky"}
        env.reset()
        env.string_buffer.append("sky")
        _, reward, done, info = env.step(env.options.index("«submit»"))
        self.assertTrue(done)
        self.assertEqual(reward, 3.5)
        env.reset()
        env.string_buffer.append("sky")
        rewards = []
        for _ in range(12):
            _, reward, done, info = env.step(env.options.index("«dampen»"))
            rewards.append(reward)
        self.assertTrue(done and info["forced_submit"])
        self.assertAlmostEqual(sum(rewards), 3.26)
        returns = _question_returns([-0.02, -1.0] + rewards,
                                    [-1, 0] + [-1] * 11 + [1])
        self.assertEqual(returns[:2], [-1.02, -1.0])
        self.assertAlmostEqual(returns[2], 3.26)

    def test_read_activation_then_submit(self):
        wm = TokenGraphWorldModel()
        env = ProbeEnv(max_rounds=1)
        env.set_tools(wm, teach_controls=False)
        env.question = {"context_tokens": ["blue", "sky"], "answer": "SKY"}
        env.reset()
        wm.register_prompt_tokens(env.get_initial_context())
        wm.activate_context(env.get_initial_context())
        _, cost, _, _ = env.step(env.options.index("«readActivation»"))
        _, reward, done, info = env.step(env.options.index("«submit»"))
        self.assertTrue(done and info["correct"] and info["contains_target"])
        self.assertFalse(info["exact_match"])
        self.assertAlmostEqual(cost + reward, 3*(3/7)**.5 - .06)

    def test_output_boundaries(self):
        env = ProbeEnv(max_rounds=1)
        for target, output, hit in [
            ("4", ["14"], False), ("4", [], False), ("", ["4"], False),
            ("4", ["4"], True), ("4", ["1", "4", "2"], True),
            ("new york", ["in", "New", "York", "city"], True),
            ("new york", ["new", "old", "york"], False),
        ]:
            env.question = {"context_tokens": ["4"], "answer": target}
            env.reset()
            env.string_buffer.extend(output)
            _, reward, _, info = env.step(env.options.index("«submit»"))
            self.assertEqual(info["correct"], hit)
            base = 3*(len(target.replace(" ", ""))/len("".join(output)))**.5 + info["precision_bonus"] if hit else (-1.0 if output else -1.5)
            self.assertAlmostEqual(reward, base - .01 * max(0, len("".join(output)) - len(target.replace(" ", ""))))
            if not hit:
                self.assertEqual(info["precision_bonus"], 0.0)

    def test_precision_bonus(self):
        env = ProbeEnv(max_rounds=1)
        env.question = {"context_tokens": ["city"], "answer": "New York"}
        for extras, bonus in [([], 0.5), (["city"], 0.),
                              (["New", "York"], 0.), (["a", "b", "c"], 0.)]:
            env.reset()
            env.string_buffer.extend(["new", "YORK"] + extras)
            _, reward, _, info = env.step(env.options.index("«submit»"))
            self.assertEqual(info["exact_match"], not extras)
            self.assertAlmostEqual(info["precision_bonus"], bonus)
            self.assertAlmostEqual(reward, 3*(7/(7+len("".join(extras))))**.5 + bonus - .01 * len("".join(extras)))

    def test_output_cost_on_forced_submits(self):
        env = ProbeEnv(max_rounds=1, max_steps_per_round=1)
        env.question = {"context_tokens": ["blue"], "answer": "sky"}
        for word, base in [("sky", .3), ("cloud", -1.0)]:
            env.reset()
            env.string_buffer.append(" ".join([word] * 100))
            _, reward, done, info = env.step(env.options.index("«dampen»"))
            self.assertTrue(done and info["forced_submit"])
            size = 100 * len(word)
            self.assertEqual(info["output_chars"], size)
            self.assertEqual(info["extra_chars"], size - 3)
            self.assertAlmostEqual(info["length_cost"], .01 * (size - 3))
            self.assertAlmostEqual(reward, base - .01 * (size - 3) - .02)

    def test_character_cost_across_domains(self):
        env = ProbeEnv(max_rounds=1)
        for output in ["123456", "12 + 345", "π=3.14", "abcdef", "一二三四五六"]:
            env.question = {"context_tokens": ["x"], "answer": "7"}
            env.reset()
            env.string_buffer.append(output)
            _, reward, _, info = env.step(env.options.index("«submit»"))
            self.assertEqual(info["extra_chars"], 5)
            self.assertAlmostEqual(reward, -1.05)
