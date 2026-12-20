"""Independent snapshots for each question database. No model or run-state access."""
import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLASSES = {"textprod": "TextProdDB", "math": "MathDB", "wikicomp": "WikiCompDB",
           "gentrain": "GenTrainDB"}


def atomic_write(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def parse(raw):
    data = json.loads(raw)
    if not isinstance(data.get("questions"), list):
        raise ValueError("Missing question list")
    return data


def snapshot(db, raw, label):
    data = parse(raw)
    folder = ROOT / "checkpoints" / "databases" / db
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    attempts = data.get("stats", {}).get("total_attempts", 0)
    path = folder / f"{stamp}_{label}_{attempts}.json"
    atomic_write(path, raw)
    if path.read_bytes() != raw:
        raise IOError("Snapshot failed verification")
    return path.name


def clear_counts(db, data):
    for q in data["questions"]:
        for key in ("attempts", "correct_count", "last_used", "label_attempts", "label_hits"):
            if key in q:
                q[key] = 0
        if db == "textprod":
            q.pop("recent_results", None)
            q.pop("retry_start_attempts", None)
        # Math and WikiComp store their actual answer in 'correct'.
        if db in ("gentrain", "textprod") and type(q.get("correct")) is int:
            q["correct"] = 0
        if q.get("retire_reason") in (None, "hopeless", "mastered", "broken"):
            q["retired"] = False
            q.pop("retire_reason", None)
    stats = data.setdefault("stats", {})
    for key in ("total_attempts", "retired_hopeless", "retired_mastered", "last_rotation", "unretired", "last_rerank"):
        if key in stats:
            stats[key] = 0


def manage(db, action, name=""):
    if db not in CLASSES:
        raise ValueError("Unknown database")
    folder = ROOT / "checkpoints" / "databases" / db
    if action == "list":
        return {"ok": True, "files": sorted([p.name for p in folder.glob("*.json")], reverse=True)}
    path = ROOT / "data" / f"{db}_db.json"
    original = path.read_bytes()
    data = parse(original)
    if action == "save":
        return {"ok": True, "msg": "Saved " + snapshot(db, original, "manual")}
    if action == "restore":
        if name not in manage(db, "list")["files"]:
            raise ValueError("Choose an existing checkpoint for this database")
        new = (folder / name).read_bytes()
        parse(new)
    elif action in ("clear", "rerank"):
        if action == "clear":
            clear_counts(db, data)
        else:
            # Avoid load()/save() side effects such as importing or retiring questions.
            module = importlib.import_module(f"src.data_generators.{db}_db")
            engine = getattr(module, CLASSES[db])()
            engine.questions = data["questions"]
            engine.stats = data.setdefault("stats", {})
            engine.rerank_questions()
        new = json.dumps(data, ensure_ascii=False).encode()
    else:
        raise ValueError("Unknown operation")
    saved = snapshot(db, original, "before_" + action)
    if path.read_bytes() != original:
        raise RuntimeError("Database changed during operation. Retry between training runs.")
    atomic_write(path, new)
    return {"ok": True, "msg": f"Updated {db}. Previous state saved as {saved}"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=CLASSES)
    parser.add_argument("action", choices=["list", "save", "restore", "clear", "rerank"])
    parser.add_argument("name", nargs="?", default="")
    args = parser.parse_args()
    print(json.dumps(manage(args.db, args.action, args.name)))
