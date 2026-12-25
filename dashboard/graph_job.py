"""Local dashboard controls for the isolated graph process."""
import fcntl
import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts import graph_schedule
from scripts.graph_stages import TIERS, STAGES, INSTRUCTIONS

ROOT = PROJECT/'checkpoints'/'graph_only'
process = None


def busy():
    if process is not None and process.poll() is None:
        return True
    if not (ROOT/'lock').exists():
        return False
    with (ROOT/'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def status():
    path = ROOT/'status.json'
    info = json.loads(path.read_text()) if path.exists() else dict(status='Ready')
    running = busy()
    if not running and info['status'] in ('Loading','Running','Saving'):
        info.update(status='Interrupted',error='See checkpoints/graph_only/worker.log')
    cfg_path = ROOT / 'config.json'
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return dict(info, schedule=graph_schedule.read(ROOT), stages={k:INSTRUCTIONS[k] for k in STAGES},
                running=running, saved=(ROOT/'graph.json.gz').exists(),
                form_threshold=cfg.get('form_threshold', 4),
                sleep_trim=cfg.get('sleep_trim', 0.5),
                sleep_every=cfg.get('sleep_every', 1000),
                edge_cap=cfg.get('edge_cap', cfg.get('fanout', 2048)))


def handle(p):
    global process
    if not isinstance(p,dict):
        raise ValueError('Expected settings')
    ROOT.mkdir(parents=True, exist_ok=True)
    if p.get('action') == 'schedule':
        return graph_schedule.configure(ROOT, p)
    if p.get('action') == 'save_config':
        cfg_path = ROOT / 'config.json'
        existing = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        for key in ('form_threshold', 'sleep_trim', 'sleep_every', 'edge_cap'):
            if key in p:
                existing[key] = p[key]
        cfg_path.write_text(json.dumps(existing))
        return dict(ok=True)
    if p.get('action') == 'stop':
        if busy():
            (ROOT/'stop').touch()
        return dict(ok=True)
    if busy():
        raise ValueError('Stop the graph run before starting another.')
    if p.get('action') not in ('new','resume') or p.get('mode') not in ('training','sandbox'):
        raise ValueError('Invalid run')
    if p.get('stage') not in STAGES:
        raise ValueError('Invalid stage')
    cfg = dict(mode=p['mode'], stage=p['stage'], fresh=p['action']=='new')
    cfg['change_stage'] = (p.get('change_stage') is True and not cfg['fresh']
                           and cfg['mode']=='training')
    cfg['continuous'] = p.get('continuous') is True
    cfg['randomize'] = p.get('randomize') is True
    if cfg['continuous'] and cfg['mode'] != 'training':
        raise ValueError('Sandbox sessions are limited to one hour.')
    if not cfg['fresh'] and not (ROOT/'graph.json.gz').is_file():
        raise ValueError('Create a graph first.')
    for key,cast,lo,hi in [('limit',int,512,100000),('actions',int,1,10000000),
                           ('exploration',float,0,10),('spontaneous',float,0,1)]:
        v = 10000 if cfg['continuous'] and key == 'actions' else cast(p.get(key,''))
        if not lo <= v <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi}')
        cfg[key] = v
    if 'half_life' in p:
        ticks = p['half_life']
        if type(ticks) is not int or not 0 <= ticks <= 4096:
            raise ValueError('Choose a whole half-life from 0 to 4096 ticks.')
        cfg['half_life'] = ticks
    # Tunable graph parameters — also saved to config.json for persistence.
    cfg_path = ROOT / 'config.json'
    existing = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    for key, cast, lo, hi, default in [('form_threshold', int, 2, 100, 4),
                                         ('sleep_trim', float, 0.1, 20, 0.5),
                                         ('sleep_every', int, 100, 100000, 1000),
                                         ('edge_cap', int, 64, 100000, 2048)]:
        v = cast(p.get(key, existing.get(key, default)))
        if not lo <= v <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi}')
        cfg[key] = v
        existing[key] = v
    cfg_path.write_text(json.dumps(existing))
    (ROOT/'stop').unlink(missing_ok=True)
    with (ROOT/'worker.log').open('w') as log:
        process = subprocess.Popen([sys.executable,'-u','-m','scripts.graph_run',json.dumps(cfg)],
                                   cwd=PROJECT, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    return dict(ok=True)
