import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import transfer_kpi as kpi, train_incremental as train, sandbox_eval
from src.world_model.token_graph_world_model import TokenGraphWorldModel


def trial(ts=1,epoch=25):
    return dict(timestamp=ts,epoch=epoch,panel_id=str(ts),ids=list(range(100)),n=100,
                protocol=kpi.PROTOCOL,pre=.05,post=.03,gained=0,lost=2,actions=320,updates=5)


class TransferTests(unittest.TestCase):
    def test_archive_and_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = root/'logs/sandbox_comparisons.jsonl'
            log.parent.mkdir()
            log.write_text(json.dumps(trial())+'\n')
            kpi.recover(root)
            archive = root/'checkpoints/archives/a/logs'
            archive.mkdir(parents=True)
            log.rename(archive/log.name)
            log.write_text('')
            kpi.recover(root)
            self.assertEqual(len(kpi.read_history(root)),1)
            kpi.record(trial(2),root)  # same epoch in a different run
            kpi.record(dict(trial(3),timed_out=True),root)
            kpi.record(dict(trial(4),protocol='frozen'),root)
            rows = kpi.read_history(root)
            self.assertEqual(len(rows),3)
            self.assertEqual(kpi.summarize(rows)['count'],2)
            self.assertEqual(kpi.summarize(rows)['retention'],.6)
            self.assertNotIn('ids',rows[0])

    def test_rolling(self):
        rows = [kpi.compact(trial(i)) for i in range(5)]
        rows.append(kpi.compact(dict(trial(6),pre=0,post=.04,gained=4,lost=0)))
        stats = kpi.summarize(rows)
        self.assertAlmostEqual(stats['rolling'],-.8)
        self.assertEqual(stats['mean'],-1)
        self.assertEqual(stats['wins'],1)
        self.assertIsNone(kpi.summarize(rows[-1:])['retention'])

    def test_single_session_snapshot(self):
        graph = TokenGraphWorldModel()
        graph.observe_sequence(["blue","sky"])
        model = train.build_an(graph)
        questions = [dict(id=str(i),context_tokens=["blue"],answer="sky") for i in range(100)]
        before = {q["id"]:(False,True,True,False) for q in questions}
        after = dict(before, **{"5":(True,True,True,True)})
        with tempfile.TemporaryDirectory() as folder, patch.object(train,"__file__",folder+"/scripts/train_incremental.py"), \
                patch.object(train,"SANDBOX_MAX_STEPS",3), patch.object(sandbox_eval,"probe_questions",return_value=questions) as draw, \
                patch.object(sandbox_eval,"probe",side_effect=[before,after]) as probe, \
                patch.dict("os.environ",{"LABYRINTH_SKIP_SNAPSHOT":"0"}):
            train.paired_sandbox(graph,model,None,None,125)
            draw.assert_called_once()
            self.assertEqual(probe.call_count,2)
            self.assertIs(probe.call_args_list[0].args[4],probe.call_args_list[1].args[4])
            row, = kpi.read_history(folder)
            self.assertEqual(row["delta"],1)
            snap, = (Path(folder)/"data/sandbox_snapshots").glob("sandbox_ep*.json")
            saved = json.loads(snap.read_text())
            self.assertEqual(len(saved["steps"]),3)
            self.assertEqual(saved["summary"]["comparison"]["panel_id"],row["panel_id"])
