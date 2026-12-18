"""Preview or apply a reversible cleanup between training blocks."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.db_checkpoint import snapshot, atomic_write

SEQUENCE = re.compile(r"^(?:Conjectures from Colin Barker,|Conjecture: a\(n\)|Conjectured to be a permutation)", re.I)
REFERENCE = re.compile(r"enter image|image description|stackexchange|mathoverflow|oeis\.org|arxiv\.org|figure \d|this paper|the following paper", re.I)


def curate(rows):
    groups = defaultdict(list)
    counts = Counter()
    for row in rows:
        if row.get("retired"):
            continue
        ctx = tuple(row.get("context_tokens", []))
        if not ctx:
            continue
        reason = None
        if row.get("source") == "lefttosolve":
            text = " ".join(ctx)
            if SEQUENCE.search(text):
                reason = "curated_sequence_fragment"
            elif REFERENCE.search(text):
                reason = "curated_external_reference"
        if reason:
            row.update(retired=True, retire_reason=reason)
            counts[reason] += 1
        elif row.get("source") in ("gentrain","wikicomp") and row.get("answer"):
            groups[ctx,row["answer"]].append(row)
    for matches in groups.values():
        if len(matches) < 2:
            continue
        keep = max(matches, key=lambda r: (r.get("correct_count",0),r.get("attempts",0),
                                           r.get("source")=="gentrain",r["id"]))
        for row in matches:
            if row is keep:
                continue
            row.update(retired=True, retire_reason="curated_duplicate", duplicate_of=keep["id"])
            counts["curated_duplicate"] += 1
    return counts


def run(apply):
    path = ROOT/"data/textprod_db.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data["questions"]
    before = sum(not q.get("retired") for q in rows)
    changes = curate(rows)
    print("Active before",before,"retiring",dict(changes),"active after",before-sum(changes.values()),flush=True)
    if not apply or not changes:
        return
    previous = json.loads(raw)
    for old,new in zip(previous["questions"], rows):
        for k in ("attempts","correct_count","correct","last_used","id","answer","context_tokens"):
            assert old.get(k) == new.get(k)
    assert not curate(rows)
    backup = snapshot("textprod",raw,"before_curation")
    print("Verified DB backup",backup,flush=True)
    if path.read_bytes()!=raw:
        raise RuntimeError("Concurrent DB change. Retry from the new version.")
    atomic_write(path,json.dumps(data).encode())
    assert json.loads(path.read_bytes())==data
    print("Verified history and counters",data["stats"].get("total_attempts"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply:
        with (ROOT/"checkpoints/.trainer.lock").open("a+") as lock:
            print("Waiting for training block to finish",flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
            run(True)
    else:
        run(False)
