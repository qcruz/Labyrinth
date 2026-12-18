"""Sandbox page contracts. All notes go into temporary storage."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.environments import sandbox as sb
from src.environments.sandbox_games import GAME_TYPES, generate_game


def act(e, name):
    return e.step(e.options.index(f"«{name}»"))[3]


class SandboxPages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "notes.jsonl"
        with patch.object(sb, "_load_library_books", return_value=[]):
            self.e = sb.SandboxEnv(max_rounds=12)
        self.e.notes_path = self.path

    def start(self, pages):
        self.e._page_sequence = pages
        with patch.object(sb, "refresh_news_cache"):
            self.e.reset()
        return self.e

    def test_rotation(self):
        pages = sb.PAGE_TYPES + [sb.LISTENING, sb.WEB]
        e = self.start(pages)
        for page in pages:
            self.assertEqual(e._current_page, page)
            self.assertTrue(e.get_initial_context())
            self.assertEqual(e.string_buffer, [])
            self.assertEqual(e._buffer_history, [])
            self.assertEqual(e.token_buffer, "")
            if page == sb.GAME:
                self.assertEqual(e.option_slots, tuple(e._page_content["options"]))
                self.assertEqual(e.get_initial_context(), sb.GAME_EXPLAINER + e._page_content["tokens"])
            else:
                self.assertEqual(e.option_slots, ())
            if page == sb.WRITING:
                self.assertEqual(e.get_initial_context(), sb.WRITING_EXPLAINER)
            act(e,"clearText")
            act(e,"skip" if page == sb.PYTHON else "submit")
        summary = e._compute_summary()
        self.assertEqual(summary["page_visits"], dict.fromkeys(pages,1))
        self.assertEqual(summary["total_steps"], len(pages)*2)
        self.assertEqual(summary["game_attempts"],1)
        self.assertFalse(self.path.exists())

    def test_pad(self):
        e = self.start([sb.WRITING, sb.READING])
        e.string_buffer = ["old"]
        act(e,"optionState")
        act(e,"clearText")
        for t in ["my", "note", "🌱"]:
            e.token_buffer = t
            act(e,"appendText")
        e.token_buffer = "uncommitted"
        result = act(e,"submit")
        self.assertEqual(result["visit"]["io"]["note"],"saved")
        self.assertEqual(result["content_selected"],"my note 🌱")
        self.assertNotIn("empty_submit",result)
        self.assertEqual(e.option_slots,())
        self.assertEqual(e.string_buffer,[])
        act(e,"submit")
        e.string_buffer = ["second"]
        act(e,"submit")
        self.assertEqual([json.loads(line)["text"] for line in self.path.read_text().splitlines()],
                         ["my note 🌱","second"])

    def test_forced_and_empty(self):
        e = self.start([sb.WRITING])
        self.assertEqual(act(e,"submit")["note_status"],"empty")
        e.string_buffer = ["unsaved"]
        e._steps_this_round = e.max_steps_per_round-1
        self.assertEqual(act(e,"clearText")["note_status"],"limit")
        self.assertFalse(self.path.exists())

    def test_save_failure(self):
        e = self.start([sb.WRITING])
        e.notes_path = self.path.parent
        e.string_buffer = ["retry"]
        self.assertEqual(act(e,"submit")["note_status"],"failed")
        self.assertEqual(e.string_buffer,["retry"])
        self.assertEqual(e.round_num,0)

    def test_tied_game_score(self):
        game = dict(tokens=["pick"],options=["B","A"],correct="A",accepted=["A","B"])
        with patch.object(sb, "generate_game", return_value=game):
            e = self.start([sb.GAME,sb.WRITING])
            result = act(e,"submit")
        self.assertEqual(result["content_selected"],"B")
        self.assertEqual(e._compute_summary()["game_correct"],1)
        self.assertEqual(e.option_slots,())

    def test_games(self):
        state = random.getstate()
        self.addCleanup(random.setstate,state)
        random.seed(96)
        for kind in GAME_TYPES:
            for _ in range(100):
                game = generate_game(kind)
                choices = game["options"]
                accepted = game.get("accepted",[game["correct"]])
                self.assertIn(game["correct"],accepted,kind)
                self.assertTrue(set(accepted).issubset(choices),kind)
                self.assertEqual(len(choices),len(set(choices)),kind)
                self.assertLessEqual(len(choices),self.e.OPTION_SLOTS)
