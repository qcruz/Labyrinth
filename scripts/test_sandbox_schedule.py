"""Milestone and checkpoint selection regression tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import run_sandbox_snapshot as snapshots, train_incremental as trainer
from scripts.new_checkpoint import new_state


class SandboxScheduleTests(unittest.TestCase):
    def test_midblock_and_boundary(self):
        self.assertEqual([ep for ep in range(1, 151) if trainer.sandbox_due(ep)],
                         [25, 50, 75, 100, 125, 150])
        for start in (115, 120, 124):
            epochs = range(start + 1, start + 11)
            self.assertEqual([ep for ep in epochs if trainer.sandbox_due(ep)], [125])
        self.assertFalse(trainer.sandbox_due(0))
        with patch.object(trainer, "SANDBOX_INTERVAL", 0):
            self.assertFalse(trainer.sandbox_due(100))

    def test_active_checkpoint_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(snapshots, "ROOT", folder):
            model = Path(folder) / trainer.CKPT_PATH
            model.parent.mkdir()
            state = new_state(feed_sources={})
            state["epoch"] = 30
            torch.save(state, model.with_name("incremental_v43_ctx_only.pt"))
            torch.save(state, model.with_name("leading_model.pt"))
            with self.assertRaises(FileNotFoundError):
                snapshots.load_checkpoint()
            state["epoch"] = 105
            state["an_state"]["transition_offset"].fill_(.01)
            torch.save(state, model)
            with self.assertRaisesRegex(ValueError, "Expected epoch 100"):
                snapshots.load_checkpoint(100)
            _, an, _, _, epoch = snapshots.load_checkpoint(105)
            self.assertEqual(epoch, 105)
            torch.testing.assert_close(an.transition_offset, state["an_state"]["transition_offset"])
