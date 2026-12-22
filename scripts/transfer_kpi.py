"""Cross-checkpoint history for matched online learning sessions."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

INTERVAL = 25
PROTOCOL = "reward_head_online_v1"
ROOT = Path(__file__).resolve().parents[1]
HISTORY = "dashboard/sandbox_transfer.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(value, tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def compact(row):
    """Only matched 100-item trials enter this series. Keep raw IDs private."""
    if row.get("protocol") != PROTOCOL or row.get("n") != 100:
        return None
    if len(set(row.get("ids", []))) != 100:
        raise ValueError("Missing or duplicate matched prompt IDs")
    pre, post = (round(100*row[key]) for key in ("pre", "post"))
    gains, losses = row["gained"], row["lost"]
    if not (0 <= losses <= pre <= 100 and 0 <= gains <= 100-pre
            and post-pre == gains-losses):
        raise ValueError("Paired counts disagree")
    result = {key:row[key] for key in ("timestamp","epoch","panel_id","actions","updates")}
    return dict(result, learning_mode=row.get("learning_mode", "trial"),
                applied=row.get("applied", False), before=pre, after=post, delta=post-pre, gained=gains,
                lost=losses, retained=pre-losses, absorptions=row.get("absorption_count"),
                complete=bool(row.get("batches", row["updates"]) and not row.get("timed_out")
                              and row["actions"] == row.get("planned_actions",320)))


def read_history(root=ROOT):
    path = Path(root)/HISTORY
    return json.loads(path.read_text()) if path.exists() else []


def record(row, root=ROOT):
    """Single writer under the trainer lock. Re-importing an archive is idempotent."""
    item = compact(row)
    if item is None:
        return
    history = read_history(root)
    key = lambda x: (x["timestamp"], x["panel_id"])
    by_key = {key(x):x for x in history}
    by_key[key(item)] = item
    write_json(Path(root)/HISTORY, sorted(by_key.values(),key=key))


def summarize(rows):
    complete = [r for r in rows if r["complete"]]
    if not complete:
        return None
    total = sum(r["before"] for r in complete)
    mean = lambda rs: sum(r["delta"] for r in rs)/len(rs)
    return dict(latest=complete[-1], count=len(complete), mean=mean(complete),
                rolling=mean(complete[-5:]), wins=sum(r["delta"]>0 for r in complete),
                retention=sum(r["retained"] for r in complete)/total if total else None)


def snapshot(root, result, trace, summary, nodes, edges):
    """Archive the actual learning trajectory, without a second sandbox rollout."""
    folder = Path(root)/"data/sandbox_snapshots"
    filename = f"sandbox_ep{result['epoch']}_{int(result['timestamp'])}_{result['panel_id'][:10]}.json"
    meta = dict(epoch=result["epoch"], timestamp=result["timestamp"],
                max_steps=result["planned_actions"], greedy=False, wm_nodes=nodes, wm_edges=edges)
    write_json(folder/filename, dict(meta, steps=trace, summary=dict(summary, comparison=result)))
    index = folder/"index.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries.append(dict(meta, filename=filename,total_steps=len(trace),
                        rounds=summary.get("rounds_completed",0),delta_pp=result["delta_pp"]))
    write_json(index,entries)


def recover(root=ROOT):
    """Recover completed trials from active and archived logs, including the pilot."""
    root = Path(root)
    for path in (root/"logs/sandbox_trials").glob("*/result.json"):
        row = json.loads(path.read_text())
        row.setdefault("timestamp",path.stat().st_mtime)
        record(row,root)
    for path in [root/"logs/sandbox_comparisons.jsonl",
                 *(root/"checkpoints/archives").glob("*/logs/sandbox_comparisons.jsonl")]:
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    record(json.loads(line),root)


if __name__ == "__main__":
    recover()
    print(summarize(read_history()))
