import shutil
import tempfile
import unittest
from pathlib import Path
from scripts.checkpoint_storage import compact, dashboard_link


class CheckpointStorageTests(unittest.TestCase):
    def test_linked_archive_moves_with_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"checkpoints"
            target=base/"archives/20261213_011111_000111/checkpoints/incremental_v44_rewhead.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"saved")
            entry=base/"saved_ep15_20261213_011111_000111.pt"
            dashboard_link(entry,target)
            self.assertTrue(entry.samefile(target))
            moved=base.rename(Path(tmp)/"moved")
            self.assertEqual((moved/entry.name).read_bytes(),b"saved")

    def test_only_matching_local_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            target=base/"archives/20261213_011111_000111/checkpoints/incremental_v44_rewhead.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"saved")
            entry=base/"saved_ep15_20261213_011111_000111.pt"
            live=base/"incremental_v44_rewhead.pt"
            live.write_bytes(b"saved")
            entry.write_bytes(b"other")
            self.assertEqual(compact(base,apply=True),0)
            self.assertFalse(entry.is_symlink())
            shutil.copy2(target,entry)
            self.assertGreater(compact(base),0)
            self.assertFalse(entry.is_symlink())
            self.assertGreater(compact(base,apply=True),0)
            self.assertTrue(entry.samefile(target))
            self.assertEqual(compact(base,apply=True),0)
            self.assertFalse(live.is_symlink())
            self.assertEqual(live.read_bytes(),b"saved")


class DiskGuardTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "checkpoints"
        self.base.mkdir()
        self.live = self.base / "incremental_v44_rewhead.pt"
        self.live.write_bytes(b"previous")
        self.disk = self.enterContext(patch("src.utils.run_io.shutil.disk_usage")).return_value

    def test_warning_does_not_block_training_or_save(self):
        from scripts import train_incremental as trainer
        from src.utils.run_io import GIB, training_storage
        from unittest.mock import patch
        self.disk.free = int(3.45 * GIB)
        self.assertTrue(training_storage(self.live)["low"])
        with patch.object(trainer, "CKPT_PATH", self.live), patch("builtins.print") as log:
            trainer.save_weights({"epoch": 2956})
            self.assertIn("Continuing training", str(log.call_args))
        self.assertEqual(trainer.torch.load(self.live, weights_only=True)["epoch"], 2956)
        self.disk.free = 4 * GIB
        self.assertFalse(training_storage(self.live)["low"])

    def test_actual_disk_full_retries_same_state(self):
        from scripts import train_incremental as trainer
        from unittest.mock import patch
        import errno
        self.disk.free = 1
        attempts = []
        def save(state, stream):
            attempts.append(state)
            if len(attempts) == 1:
                stream.write(b"partial")
                try:
                    raise OSError(errno.ENOSPC, "full")
                except OSError as cause:
                    raise RuntimeError("ZIP writer failed") from cause
            self.assertEqual(self.live.read_bytes(), b"previous")
            stream.write(b"complete")
        with patch.object(trainer, "CKPT_PATH", self.live), patch.object(trainer.torch, "save", save), \
                patch("src.utils.run_io.time.sleep") as sleep:
            trainer.save_weights({"epoch": 2956})
            sleep.assert_called_once_with(60)
        self.assertIs(attempts[0], attempts[1])
        self.assertEqual(self.live.read_bytes(), b"complete")
        self.assertEqual(list(self.base.iterdir()), [self.live])

    def test_other_errors_are_visible(self):
        from src.utils.run_io import retry_write
        def fail():
            raise PermissionError("denied")
        with self.assertRaises(PermissionError):
            retry_write(fail)

    def test_low_space_no_partial_archive(self):
        from scripts import new_checkpoint as nc
        from src.utils.run_io import LowCheckpointSpace
        from unittest.mock import patch
        self.disk.free = 1
        with patch.object(nc, "MODEL", self.live), patch.object(nc, "FILES", [self.live]):
            with self.assertRaises(LowCheckpointSpace):
                nc.archive()
        self.assertFalse((self.base / "archives").exists())

    def test_restore_refuses_low_space_then_backs_up_before_replacing(self):
        from dashboard import serve
        from unittest.mock import patch
        from src.utils.run_io import GIB
        source = self.base / "older.pt"
        source.write_bytes(b"restore")
        with patch.object(serve, "ROOT", str(self.root)), patch.object(serve, "_is_running", return_value=False):
            self.disk.free = 2 * GIB + 8
            self.assertFalse(serve._restore_checkpoint(source.name)["ok"])
            self.assertEqual(self.live.read_bytes(), b"previous")
            self.disk.free = 10 * GIB
            self.assertTrue(serve._restore_checkpoint(source.name)["ok"])
            self.assertEqual(self.live.read_bytes(), b"restore")
            self.assertEqual([p.read_bytes() for p in self.base.glob("pre_restore*")], [b"previous"])

    def test_reopened_dashboard_tracks_external_trainer(self):
        from dashboard import serve
        from src.utils.run_io import exclusive_run
        from unittest.mock import patch
        with patch.object(serve, "ROOT", str(self.root)), patch.object(serve, "_autotrain_proc", None):
            with exclusive_run(self.base / ".auto_train.lock"):
                self.assertTrue(serve._is_running())
                self.assertFalse(serve._start_autotrain()["ok"])
                self.assertTrue(serve._stop_autotrain()["ok"])
                self.assertTrue(Path(serve._stop_request()).exists())
            self.assertFalse(serve._is_running())
