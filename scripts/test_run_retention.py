import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import graph_run as worker
from scripts.run_retention import MODEL, rotate_graph, rotate_neural


class Retention(unittest.TestCase):
    def test_graph_save_and_rotate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6):
                (root / f'archive-{10**18+i}.json.gz').touch()
            rotate_graph(root)
            self.assertEqual(len(list(root.glob('archive-*'))),6)
            with patch.object(worker,'ROOT',root), patch.object(worker,'SAVE',root/'graph.json.gz'):
                graph = worker.PotentialGraph()
                for b in b'abc':
                    graph.activate(b,external=True)
                worker.save(graph, {'stage':'N'})
                rotate_graph(root)
                loaded, state = worker.load()
                self.assertEqual(graph.rows,loaded.rows)
                self.assertEqual(state['stage'],'N')
                self.assertEqual(len(list(root.glob('archive-*'))),3)
                self.assertTrue((root / f'archive-{10**18+3}.json.gz').exists())

    def test_protect_databases_and_manual_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / Path(MODEL).name
            active.write_bytes(b'active')
            for i in range(6):
                stamp = f'20261220_000000_{i:06d}'
                model = root/'archives'/stamp/MODEL
                model.parent.mkdir(parents=True)
                model.write_bytes(b'archive')
                (root/f'saved_ep1_{stamp}.pt').symlink_to(model)
                if i == 0:
                    db = model.parents[1]/'data/textprod_db.json'
                    db.parent.mkdir()
                    db.write_text('{}')
            rotate_neural(root)
            self.assertTrue(db.exists())
            self.assertEqual(active.read_bytes(),b'active')
            links = list(root.glob('saved_ep*.pt'))
            self.assertEqual(len(links),4)
            self.assertTrue(all(link.is_file() for link in links))
