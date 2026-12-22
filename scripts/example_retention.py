"""One shared selection policy for the writer, initializer and dashboard."""
import json
from pathlib import Path

MAX_PROMPTS = 6000
MAX_BYTES = 2 * 1024**3
CURRENT = 'encoded_v1.textprod_sparse_v1'
PRIOR_ROUND = 'encoded_v1.textprod_round_v1'
# Explicitly compatible readers, in descending order of preference.
VERSIONS = (CURRENT, PRIOR_ROUND, 'encoded_v1', 'direct_v1')


def retired_labels(folder):
    path = Path(folder) / 'textprod_db.json'
    if not path.exists():
        return set()
    return set(json.loads(path.read_text()).get('stats', {}).get('retired_labels', ()))


def select(db, retired=()):
    """Read metadata only. SQLite rowids order successful inserts and refreshes."""
    keep, discard = [], []
    seen = set()
    used = 0
    for mode in VERSIONS:
        rows = db.execute('''SELECT rowid,key,label,length,length(example)
                             FROM examples WHERE mode=? ORDER BY rowid DESC''', (mode,))
        for rid, key, label, steps, size in rows:
            if key in seen or label in retired or len(keep) >= MAX_PROMPTS or used + size > MAX_BYTES:
                discard.append((rid,))
                continue
            seen.add(key)
            used += size
            keep.append((rid, mode, key, steps, size))
    return keep, discard


def inventory(db, folder):
    rows, _ = select(db, retired_labels(folder))
    return dict(prompts=len(rows), steps=sum(r[3] for r in rows),
                current=sum(r[1] == CURRENT for r in rows), limit=MAX_PROMPTS,
                payload=sum(r[4] for r in rows), byte_limit=MAX_BYTES)
