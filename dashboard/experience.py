"""Local trial inventory and one isolated dashboard job at a time."""
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TRIALS = Path.home() / "SummertalkTrials"
JOB = None


def read(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 2_000_000:
        return {}
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else {}


def source(folder):
    path = (folder / 'source.pt').resolve(strict=True)
    if path.parent.parent != TRIALS.resolve() or path.name != 'source.pt' or not path.is_file():
        raise ValueError("Expected a frozen local source")
    return path


def library(folder):
    manifest = read(folder / 'manifest.json')
    shards = manifest.get('shards', [])
    complete = bool(shards)
    for i, name in enumerate(shards):
        if name != f'part-{i:04}.pt':
            raise ValueError("Unexpected shard name")
        part = folder/name
        if not part.is_file() or part.is_symlink():
            complete = False
    counts = manifest.get('counts', {})
    if complete:
        try:
            source(folder)
        except (OSError, ValueError):
            complete = False
    audit = read(folder/'audit.json')
    return dict(name=folder.name, epoch=manifest.get('epoch'), ready=complete,
                parts=len(shards), prompts=counts.get('policy', counts.get('exact',0)),
                exact=counts.get('exact',0), scorer=counts.get('scorer',0),
                steps=audit.get('counts',{}).get('steps',counts.get('steps')),
                paths=audit.get('exact_paths',{}), digest=manifest.get('sha256'))


def status():
    if JOB is None:
        return None
    proc, name, action, log = JOB
    code = proc.poll()
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-1000))
        lines=f.read().decode(errors='replace').strip().splitlines()
    return dict(name=name, action=action, running=code is None, code=code,
                detail=lines[-1][:230] if lines and code != 0 else '')


def inventory():
    libraries, models, warnings = [], [], []
    for d in sorted(TRIALS.glob('*')):
        if d.is_symlink() or not d.is_dir():
            continue
        try:
            if (d/'manifest.json').is_file():
                item=library(d)
                if item['parts']:
                    libraries.append(item)
            metrics=read(d/'metrics.json')
            for kind in ('policy','scorer'):
                if not metrics.get(kind):
                    continue
                m=metrics[kind]
                history=m['validation']
                models.append(dict(name=d.name, kind=kind, before=history[0].get('accuracy'),
                                   after=history[-1].get('accuracy'), n=history[-1]['n'],
                                   rows=m['training_rows'], seconds=m['seconds'],
                                   start='Source' if metrics.get('from_source') else 'Fresh'))
        except (KeyError, IndexError, OSError, TypeError, ValueError, AttributeError):
            warnings.append(d.name)
    import sqlite3
    from contextlib import closing
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts import example_retention
    starts = dict(prompts=0, steps=0, current=0, limit=example_retention.MAX_PROMPTS)
    path = ROOT/'data/start_examples.sqlite3'
    if path.is_file():
        try:
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
                starts = example_retention.inventory(db, path.parent)
        except (sqlite3.Error, OSError, ValueError):
            starts = None
            warnings.append('Starting examples unavailable')
    return dict(libraries=libraries,models=models,warnings=warnings,job=status(),
                starting=starts)


def start(req):
    global JOB
    if not isinstance(req,dict):
        raise ValueError("Expected job settings")
    if req.get('action')=='cancel':
        if not JOB or req.get('name')!=JOB[1] or JOB[0].poll() is not None:
            raise ValueError("No matching active job")
        JOB[0].terminate()
        return
    if JOB and JOB[0].poll() is None:
        raise ValueError("Another library job is active")
    action=req.get('action')
    if action not in ('collect','retrieve','fit','audit'):
        raise ValueError("Unknown job")
    amount=req.get('amount')
    if type(amount) is not int or not 1<=amount<=(50 if action=='fit' else 5000):
        raise ValueError("Check the requested size")
    TRIALS.mkdir(exist_ok=True)
    name=action+'-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:6]
    out=TRIALS/name
    if action=='collect':
        args=['scripts.experience_library',str(out),'--limit',str(amount)]
    else:
        label=req.get('library')
        if not isinstance(label,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',label):
            raise ValueError("Invalid library")
        folder=TRIALS/label
        if folder.is_symlink() or not library(folder)['ready']:
            raise ValueError("Incomplete library")
        if action=='audit':
            args=['scripts.audit_experience',str(folder),'--save']
        elif action=='retrieve':
            args=['scripts.retrieval_experience',str(source(folder)),str(out),'--limit',str(amount)]
        else:
            kind=req.get('kind')
            if kind not in ('policy','scorer','both'):
                raise ValueError("Unknown network")
            args=['scripts.pretrain_experience',str(folder),str(out),'--kind',kind,'--epochs',str(amount)]
            if req.get('warm') is True:
                args.append('--resume-source')
    log=TRIALS/(name+'.log')
    with log.open('xb') as stream:
        proc=subprocess.Popen([sys.executable,'-u','-m',*args],cwd=ROOT,stdout=stream,
                              stderr=subprocess.STDOUT,start_new_session=True)
    JOB=(proc,name,action,log)
