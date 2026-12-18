"""Preview a precedence repair, or apply it between trainer blocks with snapshots."""
import argparse
import fcntl
import json
import random
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.db_checkpoint import atomic_write, parse, snapshot
from src.data_generators.arithmetic import solve, validate
from src.data_generators.math_db import _make_id as math_id, _make_distractors
from src.data_generators.textprod_db import _make_id as text_id


def repair(data, db):
    """Return changed IDs. Preserve lifetime DB counters and unrelated row metadata."""
    changed = {}
    stats = Counter()
    ids = set()
    for row in data['questions']:
        kind = row.get('q_type')
        is_text = db == 'textprod'
        if kind in ('two_step', 'three_step') and (not is_text or row.get('source') == 'math'):
            ctx = row['context_tokens']
            full = ctx + ['?'] if is_text else ctx
            expr = full[:-2]
            result = solve(expr)
            key = 'answer' if is_text else 'correct'
            if row[key] != str(result):
                old = row['id']
                prompt = ' '.join(ctx) + '|' + str(result)
                new_id = text_id('math_' + prompt) if is_text else math_id(prompt)
                stats['attempts_reset'] += row['attempts']
                stats['matches_reset'] += row['correct_count']
                stats['corrected'] += 1
                state = random.getstate()
                try:
                    random.seed(' '.join(expr))
                    choices = _make_distractors(result, set(map(int, expr[::2])))
                finally:
                    random.setstate(state)
                row.update(id=new_id, previous_id=old, attempts=0, correct_count=0,
                           last_used=None, difficulty_tier=1, distractors=list(map(str, choices)))
                row[key] = str(result)
                if not is_text:
                    row['correct_int'] = result
                elif type(row.get('correct')) is int:
                    row['correct'] = 0
                if row.get('retire_reason') in ('hopeless', 'mastered'):
                    row['retired'] = False
                    row.pop('retire_reason')
                changed[old] = new_id
            validate(full, row[key], row['distractors'], kind)
            if not is_text and row['correct_int'] != result:
                raise ValueError('Mismatched integer answer')
        if row['id'] in ids:
            raise ValueError(f"Duplicate question ID {row['id']}")
        ids.add(row['id'])
    return changed, dict(stats)


def run(apply=False):
    paths = {name: ROOT/'data'/f'{name}_db.json' for name in ('math','textprod')}
    original = {db:path.read_bytes() for db,path in paths.items()}
    replacements = {}
    for db, raw in original.items():
        data = parse(raw)
        changed, stats = repair(data, db)
        print(db, stats, flush=True)
        if not changed:
            continue
        if repair(data, db)[0]:
            raise ValueError('Repair failed idempotence check')
        before = parse(raw)
        if before['stats'] != data['stats'] or len(before['questions']) != len(data['questions']):
            raise ValueError('Unrelated database metadata changed')
        for a, b in zip(before['questions'], data['questions']):
            if a['id'] not in changed and a != b:
                raise ValueError('Unrelated row changed')
        replacements[db] = json.dumps(data).encode()
    if not apply or not replacements:
        return
    for db in replacements:
        print('Verified backup', snapshot(db, original[db], 'before_precedence'), flush=True)
    if any(path.read_bytes()!=original[db] for db,path in paths.items()):
        raise RuntimeError('Database changed during repair')
    written = []
    try:
        for db, raw in replacements.items():
            atomic_write(paths[db], raw)
            written.append(db)
            if paths[db].read_bytes() != raw:
                raise IOError('Verification failed')
    except BaseException:
        for db in reversed(written):
            atomic_write(paths[db], original[db])
        raise
    print('Verified installed databases', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    if parser.parse_args().apply:
        with (ROOT/'checkpoints/.trainer.lock').open('a+') as lock:
            print('Waiting for the current block to finish', flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(True)
    else:
        run()
