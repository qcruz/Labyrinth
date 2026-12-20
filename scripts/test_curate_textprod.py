import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import curate_textprod, db_checkpoint
from src.data_generators.textprod_db import TextProdDB


class CurationTests(unittest.TestCase):
    def test_conflicts_retire_during_maintenance_only(self):
        db = TextProdDB()
        db.questions = [
            dict(id="a",context_tokens=["Capital"],answer="Rome"),
            dict(id="b",context_tokens=[" capital "],masked_tokens=["Paris"]),
            dict(id="c",context_tokens=["Capital"],image=[1],answer="London"),
            dict(id="d",context_tokens=["1","+","2","="],answer="9")]
        self.assertEqual(len(db.active_questions()),4)
        self.assertEqual(db.retire_conflicts(),2)
        self.assertEqual([q["id"] for q in db.active_questions()],["c","d"])
        self.assertEqual(db.unretire_sample(),0)
        self.assertEqual(db.retire_conflicts(),0)
        self.assertEqual(curate_textprod.audit(db.questions)[0],{"a","b","d"})

    def test_manual_purge_and_reimport(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(db_checkpoint,"ROOT",Path(folder)), \
                patch.object(curate_textprod,"ROOT",Path(folder)):
            path=Path(folder)/"data/textprod_db.json"
            path.parent.mkdir()
            rows=[dict(id="bad",context_tokens=["8","*","4","="],answer="8"),
                  dict(id="good",context_tokens=["8","*","4","="],answer="32")]
            raw=json.dumps(dict(questions=rows,stats={"total_attempts":20}))
            path.write_text(raw)
            curate_textprod.trim_conflicts(False)
            self.assertEqual(path.read_text(),raw)
            curate_textprod.trim_conflicts(True)
            data=json.loads(path.read_text())
            self.assertEqual(data["questions"],rows[1:])
            db=TextProdDB(str(path))
            db.stats=data["stats"]
            self.assertIn("bad",db._known_ids())
            source=path.with_name("math_db.json")
            source.write_text(json.dumps(dict(questions=[dict(q_type="equivalence",
                context_tokens=["8","*","4","=","?","+","24"],correct="8")])))
            with patch("src.data_generators.textprod_db.MATH_DB_PATH",str(source)):
                self.assertEqual(db._import_from_math_db(),0)

    def test_history_and_recovery(self):
        rows = [dict(id=str(i),source=source,context_tokens=["one"],answer=answer,
                     attempts=i,correct_count=0,retired=False) for i,(source,answer) in enumerate([
                         ("gentrain","two"),("wikicomp","two"),("gentrain","three")])]
        rows.extend([dict(id="fragment",source="lefttosolve",context_tokens=["Conjecture:","a(n)","="],
                          answer="3",retired=False),
                     dict(id="math",source="advanced_math",context_tokens=["Conjecture:","a(n)","="],
                          answer="3",retired=False)])
        with tempfile.TemporaryDirectory() as folder, patch.object(db_checkpoint,"ROOT",Path(folder)), \
                patch.object(curate_textprod,"ROOT",Path(folder)):
            path=Path(folder)/"data/textprod_db.json"
            path.parent.mkdir()
            original=json.dumps(dict(questions=rows,stats=dict(total_attempts=3)))
            path.write_text(original)
            curate_textprod.run(True)
            db=TextProdDB(str(path))
            db.questions=json.loads(path.read_text())["questions"]
            self.assertEqual([q["id"] for q in db.active_questions()],["1","2","math"])
            self.assertEqual(db.questions[0]["duplicate_of"],"1")
            self.assertEqual(db.questions[1]["attempts"],1)
            self.assertEqual(db.unretire_sample(),0)
            self.assertFalse(curate_textprod.curate(db.questions))
            backup,=db_checkpoint.manage("textprod","list")["files"]
            db_checkpoint.manage("textprod","restore",backup)
            self.assertEqual(path.read_text(),original)
