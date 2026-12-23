"""Rotate only automatically named run artifacts after a successful save."""
from pathlib import Path
import re

KEEP = 3
MODEL = 'checkpoints/incremental_v44_rewhead.pt'
FILES = {MODEL, 'checkpoints/training_history.json', 'logs/sandbox_live.jsonl',
         'logs/sandbox_comparisons.jsonl', 'logs/auto_train.log',
         'data/sandbox_snapshots/index.json'}


def graph_archives(root):
    root = Path(root)
    if root.is_symlink() or not (root / 'graph.json.gz').is_file():
        return []
    items = [p for p in root.glob('archive-*.json.gz')
             if re.fullmatch(r'archive-\d{19}\.json\.gz', p.name)
             and not p.is_symlink() and p.is_file()]
    return sorted(items, reverse=True)[KEEP:]


def neural_archives(root):
    root = Path(root)
    folder = root / 'archives'
    if folder.is_symlink() or not folder.is_dir() or not (root / Path(MODEL).name).is_file():
        return []
    links = {}
    for p in root.glob('saved_ep*.pt'):
        m = re.fullmatch(r'saved_ep\d+_(\d{8}_\d{6}_\d{6})\.pt', p.name)
        if m:
            links.setdefault(m[1], []).append(p)
    runs = []
    for p in sorted(folder.iterdir(), reverse=True):
        if not re.fullmatch(r'\d{8}_\d{6}_\d{6}', p.name) or p.is_symlink() or not p.is_dir():
            continue
        children = list(p.rglob('*'))
        if any(f.is_symlink() or (not f.is_dir() and f.relative_to(p).as_posix() not in FILES)
               for f in children):
            continue  # includes all legacy database backups
        entries = links.get(p.name, [])
        model = p / MODEL
        if model.exists():
            if not model.is_file() or not model.stat().st_size or len(entries) != 1:
                continue
            entry = entries[0]
            if not entry.is_symlink() or entry.resolve() != model.resolve():
                continue
        elif entries:
            continue
        runs.append((p, entries))
    # Never let a log-only snapshot displace a restorable checkpoint.
    keep = {p for p,_ in runs[:KEEP]}
    keep.update([p for p,entries in runs if entries][:KEEP])
    return [(p,entries) for p,entries in runs if p not in keep]


def rotate_graph(root):
    for p in graph_archives(root):
        p.unlink(missing_ok=True)


def rotate_neural(root):
    for p, entries in neural_archives(root):
        for entry in entries:
            entry.unlink()
        for name in FILES:
            (p / name).unlink(missing_ok=True)
        for d in sorted(p.rglob('*'), reverse=True):
            if d.is_dir():
                d.rmdir()
        p.rmdir()
