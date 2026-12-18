import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.tools import corpus_sources, text_corpus


class SourceInventoryTests(unittest.TestCase):
    def test_round_trip_keeps_only_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corpus.json"
            p.write_text(json.dumps(dict(inventory_only=True, sources={"book": 5}, sequences=[])))
            with patch.object(text_corpus, "CORPUS_DIR", tmp), patch.object(text_corpus, "CORPUS_FILE", str(p)), \
                    patch.object(corpus_sources, "passages", return_value=[{"tokens": ["one", "two"]}]):
                corpus = text_corpus.load_corpus()
                self.assertEqual(corpus["sequences"], [["one", "two"]])
                text_corpus.save_corpus(corpus)
                self.assertEqual(json.loads(p.read_text())["sequences"], [])
                self.assertEqual(text_corpus.load_corpus(), corpus)

    def test_library_uses_named_excerpts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "text_corpus"
            folder.mkdir()
            (folder/"inventory.json").write_text('{"books":[{"title":"Example"}]}')
            rows = [{"topic":"example","source":"book","tokens":["excerpt"]}]
            with patch.object(corpus_sources, "DATA", Path(tmp)), patch.object(corpus_sources, "passages", return_value=rows):
                self.assertEqual(corpus_sources.excerpt_books()[0]["chapters"][0]["tokens"], ["excerpt"])

    def test_manual_sandbox_cannot_stop_trainer(self):
        from dashboard import serve
        with patch.object(serve, "_is_running", return_value=True), patch.object(serve, "_stop_autotrain") as stop:
            self.assertFalse(serve._start_sandbox()["ok"])
            stop.assert_not_called()
