import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from scripts.build_image_questions import build, ROOT
from scripts.review_image_questions import mismatch
from src.data_generators import textprod_db
from src.tools.image_gen import encode, render


class ImageQuestions(unittest.TestCase):
    def test_separation(self):
        panels = build(ROOT/"data/mnist")
        all_rows = panels["test"] + panels["train"]
        self.assertEqual(len({q["id"] for q in all_rows}),280)
        self.assertEqual(len({tuple(q["image"]) for q in all_rows}),280)
        for split,rows in panels.items():
            expected = "vision/pilot.json" if split=="train" else "benchmarks/image_v1.json"
            self.assertEqual(rows,json.loads((ROOT/"data"/expected).read_text())["questions"])
            self.assertEqual(set(Counter(q["answer"] for q in rows).values()),{5})
            self.assertEqual(len({tuple(q["context_tokens"]) for q in rows}),5)
            for q in rows:
                self.assertEqual(encode(render(bytes(q["image"]))),bytes(q["image"]))
                self.assertNotIn(q["answer"].lower(),[w.lower() for w in q["context_tokens"]])
                if q["image_level"] == 5:
                    self.assertEqual(q["source"],"mnist_"+split)
        other = mismatch(panels["test"])
        self.assertTrue(all(a["image"]!=b["image"] and a["answer"]==b["answer"]
                            for a,b in zip(panels["test"],other)))

    def test_import(self):
        db = textprod_db.TextProdDB()
        self.assertEqual(db._import_vision(),140)
        db.questions[0].update(retired=True,attempts=19)
        self.assertEqual(db._import_vision(),0)
        self.assertTrue(db.questions[0]["retired"])
        self.assertEqual(db.questions[0]["attempts"],19)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"textprod_db.json"
            self.assertEqual(textprod_db.TextProdDB(str(path))._import_vision(),0)
            (path.parent/"vision").mkdir()
            (path.parent/"vision/pilot.json").write_text('{"split":"test","questions":[]}')
            with patch.object(textprod_db,"DB_PATH",str(path)):
                with self.assertRaises(ValueError):
                    textprod_db.TextProdDB(str(path))._import_vision()
