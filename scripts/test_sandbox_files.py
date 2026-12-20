import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.environments import sandbox as sb
from src.tools import sandbox_files as sf
from src.world_model.token_graph_world_model import TokenGraphWorldModel


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = sf.SandboxFiles(self.root)
        self.create = sf.CREATE + "py print(42)"

    def test_controls(self):
        with patch.object(sb, "_load_library_books", return_value=[]):
            env = sb.SandboxEnv(max_rounds=8)
        env.set_tools(TokenGraphWorldModel(), teach_controls=False)
        env._page_sequence = [sb.PYTHON, sb.WRITING]
        env.reset()

        def draft(text):
            env.string_buffer = [text]
            env._refresh_options()
            return env.options

        self.assertNotIn(sb.CTRL_CREATE_FILE, draft(self.create))
        env.files = self.store
        self.assertNotIn(sb.CTRL_CREATE_FILE, draft(" " + self.create))
        self.assertNotIn(sb.CTRL_RUN_FILE, draft(sf.RUN))
        info = env.step(draft(self.create).index(sb.CTRL_CREATE_FILE))[3]
        self.assertEqual(info["tool_status"], "file_created")
        self.assertNotIn(sb.CTRL_RUN_FILE, draft(sf.RUN + " "))
        info = env.step(draft(sf.RUN).index(sb.CTRL_RUN_FILE))[3]
        self.assertEqual(info["visit"]["io"]["response"], "42")
        self.assertNotIn(sb.CTRL_RUN_FILE, draft(sf.RUN))

    def test_failed_attempt_and_restart(self):
        with patch.object(sf.time, "time", return_value=10000) as clock:
            s = self.store
            s.action("create", sf.CREATE + "py import os")
            self.assertEqual(s.action("run", sf.RUN.lower()+"!")[0], "denied")
            self.assertEqual(s.action("run", sf.RUN)[0], "denied")
            self.assertTrue(s.used)
            self.assertEqual(s.action("run", sf.RUN)[0], "denied")
            other = sf.SandboxFiles(self.root)
            self.assertEqual(other.action("run", sf.RUN)[0], "denied")
            self.assertEqual(other.action("create", self.create)[0], "cooldown")
            clock.return_value += 600
            self.assertEqual(other.action("create", self.create)[0], "created")
            clock.return_value -= 1
            self.assertEqual(other.action("run", sf.RUN)[0], "unavailable")
            clock.return_value = 13599
            self.assertEqual(other.action("run", sf.RUN)[0], "cooldown")
            clock.return_value += 1
            self.assertEqual(other.action("run", sf.RUN), ("ok", "42"))

    def test_limits(self):
        for value in ("../a.py print(1)", "sh echo", "txt " + "é"*2049,
                      "py " + "x"*1025, "py " + "x\n"*33):
            self.assertEqual(self.store.action("create", sf.CREATE + value)[0], "denied")
        with patch.object(sf.time, "time", return_value=10000) as clock:
            for i in range(32):
                ext = ("md", "csv", "txt", "json")[i % 4]
                self.store.reset()
                self.assertEqual(self.store.action("create", sf.CREATE + ext + " 1")[0], "created")
                self.assertFalse(self.store.eligible("run", sf.RUN))
                clock.return_value += 600
            self.store.reset()
            self.assertEqual(self.store.action("create", self.create)[0], "full")
            clock.return_value += sf.TTL
            self.store.reset()
            self.assertFalse(list(self.store.folder.iterdir()))

    def test_changed_or_linked(self):
        s = self.store
        _, name = s.action("create", self.create)
        path = s.folder / name
        path.write_text("print(99)")
        self.assertEqual(s.action("run", sf.RUN)[0], "unavailable")
        path.unlink()
        target = self.root / "private"
        target.write_text("safe")
        path.symlink_to(target)
        self.assertEqual(s.reset()[0], "unavailable")
        self.assertEqual(target.read_text(), "safe")

    def test_competing_sessions(self):
        from concurrent.futures import ThreadPoolExecutor
        stores = [sf.SandboxFiles(self.root) for _ in range(4)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda s: s.action("create", self.create)[0], stores))
        self.assertEqual(results.count("created"), 1)
        self.assertEqual(len(list(self.store.folder.iterdir())), 1)
