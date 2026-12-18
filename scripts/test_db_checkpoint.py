"""Regression tests for model/database independence, using disposable files."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import db_checkpoint as db
from scripts import new_checkpoint as model


class IndependentCheckpoints(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(db, "ROOT", Path(tmp)):
            old = os.getcwd()
            try:
                os.chdir(tmp)
                Path("data").mkdir()
                for key in db.CLASSES:
                    q = dict(id="one", attempts=4, correct_count=2, answer="answer",
                             correct=2 if key in ("gentrain","textprod") else "answer",
                             last_used=12, retired=False, difficulty_tier=3)
                    path = Path("data", key+"_db.json")
                    path.write_text(json.dumps(dict(questions=[q], stats={"total_attempts":4})))
                initial = {p:p.read_bytes() for p in Path("data").glob("*.json")}
                model.install()
                archive = model.archive()
                # Legacy archives may still contain database files.
                (archive / "data").mkdir(exist_ok=True)
                (archive / "data/math_db.json").write_text("{}")
                model.install(archive)
                self.assertEqual(initial, {p:p.read_bytes() for p in initial})
                weights = model.MODEL.read_bytes()
                for key in db.CLASSES:
                    path = Path("data", key+"_db.json")
                    db.manage(key,"save")
                    name = db.manage(key,"list")["files"][0]
                    db.manage(key,"rerank")
                    db.manage(key,"clear")
                    q = json.loads(path.read_text())["questions"][0]
                    self.assertEqual(q["attempts"],0)
                    self.assertEqual(q["correct"],0 if key in ("textprod","gentrain") else "answer")
                    db.manage(key,"restore",name)
                    self.assertEqual(initial, {p:p.read_bytes() for p in initial})
                    self.assertEqual(weights, model.MODEL.read_bytes())
            finally:
                os.chdir(old)
