"""Run Summertalk training offline with the shared MLP enabled by default."""
import argparse
import json
import signal
from pathlib import Path
from tempfile import mkdtemp

try:
    from scripts import graph_run as worker
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    raise SystemExit('Install NumPy with python3 -m pip install numpy') from None


def questions(folder):
    if folder is None:
        for a in range(16):
            for b in range(16):
                yield f'{a} + {b} =', str(a+b)
        return
    for path in sorted(folder.iterdir()):
        if (path.name.startswith('.') or path.is_symlink() or not path.is_file()
                or path.suffix.lower() not in {'.txt', '.md', '.wiki', '.html', '.htm'}):
            continue
        with path.open('rb') as stream:
            words = stream.read(65536).decode('utf8', 'replace').split()
        for start in range(0, len(words)-1, 9):
            group = words[start:start+9]
            if len(group)>1:
                yield ' '.join(group[:-1])[:64], group[-1][:16]


def show(d):
    stats = d['stats']
    accuracy = stats.get('byte_hits',0)/max(1,stats.get('byte_trials',0))
    compression = stats.get('compression_bytes',0)/max(1,stats.get('compression_symbols',0))
    optimizer = d['mlp']
    policy = f"MLP updates {optimizer['updates']}" if optimizer else 'fixed'
    print(f"{d['status']} | {stats.get('actions',0)} actions | {d['stage']} "
          f"{d['wins']}/{d['wins_needed']} | accuracy {accuracy:.1%} | "
          f"compression {compression:.2f}x | {policy}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path, help='optional folder of public text files')
    parser.add_argument('--actions', type=int, default=128)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--fixed', action='store_true', help='use the fixed scoring equation')
    parser.add_argument('--out', type=Path, help='new directory for this run')
    args = parser.parse_args()
    if not 1 <= args.actions <= 10000000 or not 0 <= args.seed < 2**32:
        parser.error('Use 1–10000000 actions and a 32-bit unsigned seed.')
    if args.folder is not None and not args.folder.is_dir():
        parser.error('Choose a folder or omit it for arithmetic examples.')
    rows = []
    for prompt, target in questions(args.folder):
        rows.append(dict(id=str(len(rows)), context_tokens=prompt.split(), answer=target))
        if len(rows) == 4096:
            break
    if not rows:
        parser.error('No usable text. Supply a file with at least two words.')
    root = args.out
    if root is None:
        root = Path(mkdtemp(prefix='summertalk-', dir='.'))
    else:
        if root.exists():
            parser.error('--out must be a new directory')
        root.mkdir(parents=True)
    worker.ROOT = root.resolve()
    worker.SAVE = root/'graph.json.gz'
    worker.STATUS = root/'status.json'
    worker.STOP = root/'stop'
    pool = root/'questions.json'
    pool.write_text(json.dumps(dict(questions=rows)), encoding='utf8')
    print('Run folder', worker.ROOT, flush=True)
    signal.signal(signal.SIGINT, lambda *_: worker.STOP.touch())
    worker.run(dict(mode='training', fresh=True, stage='control', limit=65536,
                    half_life=45, exploration=.5, actions=args.actions,
                    mlp=not args.fixed, seed=args.seed),
               question_path=pool, auto_sandbox=False, progress=show)


if __name__ == '__main__':
    main()
