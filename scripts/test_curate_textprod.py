import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import curate_textprod, db_checkpoint
from src.data_generators.textprod_db import TextProdDB


class CurationTests(unittest.TestCase):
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
