"""Preview or apply a reversible cleanup between training blocks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.db_checkpoint import snapshot, atomic_write
from src.data_generators.arithmetic import solve
from src.data_generators.replay_labels import answer, label_key, media, normalize, prompt_id


def arithmetic(q):
    tokens = q["context_tokens"]
    if tokens[-1:] == ["?"]:
        tokens = tokens[:-1]
    if tokens[-1:] != ["="] or len(tokens) not in (4, 6, 8):
        return None
    terms = tokens[:-1]
    if not all(x.isdecimal() and len(x) < 16 for x in terms[::2]):
        return None
    if not all(x in ("+", "-", "*") for x in terms[1::2]):
        return None
    return str(solve(terms + ["+", "0"] if len(terms) == 3 else terms))


def audit(questions):
    """Keep a provable arithmetic label, quarantine all unresolved collisions."""
    groups = defaultdict(set)
    blocked = set()
    for q in questions:
        if media(q) or not q.get("context_tokens") or not isinstance(answer(q), str):
            continue
        target = normalize(answer(q))
        expected = arithmetic(q)
        if expected is not None and target != expected:
            blocked.add(q["id"])
        elif target:
            groups[prompt_id(q)].add(target)
    ambiguous = {k for k,v in groups.items() if len(v)>1}
    for q in questions:
        if not media(q) and q.get("context_tokens") and prompt_id(q) in ambiguous:
            blocked.add(q["id"])
    return blocked, ambiguous


def trim_conflicts(apply):
    """Manual review only. Preserve source databases, counters and a restorable snapshot."""
    path = ROOT/"data/textprod_db.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data['questions']
    blocked, ambiguous = audit(rows)
    removed = [q for q in rows if q['id'] in blocked]
    print("Remove",len(removed),"including",sum(not q.get("retired") for q in removed),
          "active rows. Ambiguous prompts",len(ambiguous))
    print(dict(Counter(q.get('source','other') for q in removed)))
    if not apply or not removed:
        return
    data['questions'] = [q for q in rows if q['id'] not in blocked]
    stats = data.setdefault('stats',{})
    stats['removed_ids'] = sorted(set(stats.get('removed_ids',())) | blocked)
    stats['retired_labels'] = sorted(set(stats.get('retired_labels',())) |
                                      {label_key(q) for q in removed})
    if audit(data['questions'])[0]:
        raise RuntimeError("Remaining label conflicts")
    backup = snapshot('textprod',raw,'before_label_trim')
    print('Verified backup',backup)
    if raw != path.read_bytes():
        raise RuntimeError('Database changed during review')
    atomic_write(path,json.dumps(data).encode())
    if json.loads(path.read_bytes()) != data:
        raise RuntimeError('Database verification failed')
    print('Verified',len(data['questions']),'remaining records')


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
    parser.add_argument("--trim-conflicts",action="store_true",help="Review label conflicts only, remove with --apply")
    args = parser.parse_args()
    task = trim_conflicts if args.trim_conflicts else run
    if args.apply:
        from src.utils.run_io import exclusive_run
        with exclusive_run(ROOT/"checkpoints/.auto_train.lock"), exclusive_run(ROOT/"checkpoints/.trainer.lock"):
            task(True)
    else:
        task(False)
