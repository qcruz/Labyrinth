"""Local dashboard controls for the isolated graph process."""
import fcntl
import gzip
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


def graph_settings(values, existing):
    settings = {}
    for key, cast, lo, hi, default in (
        ('exploration', float, 0, 1, .25),
        ('discovery_use', float, 0, 1, .5),
        ('loop_pressure', float, 0, 1, .5),
        ('novelty_reach', float, 0, 1, .5),
        ('limit', int, 512, 100000, 65536),
        ('half_life', int, 0, 4096, 16),
        ('form_threshold', int, 2, 100, 4),
        ('sleep_trim', float, 0.1, 20, 10.0),
        ('edge_trim', float, 0, 20, 20.0),
        ('sleep_every', int, 100, 100000, 200),
        ('edge_cap', int, 64, 100000, existing.get('fanout', 3072)),
    ):
        raw = values.get(key, existing.get(key, default))
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise ValueError(f'Invalid {key}')
        value = cast(raw)
        if not lo <= value <= hi or (cast is int and float(raw) != value):
            raise ValueError(f'{key} must be between {lo} and {hi}')
        settings[key] = value
    # Control destinations have to retain evidence from many different prompts.
    raw = values.get('control_cap', existing.get('control_cap', min(100000,2*settings['edge_cap'])))
    if isinstance(raw,bool) or not 64 <= int(raw) <= 100000 or float(raw) != int(raw):
        raise ValueError('Control cap must be an integer between 64 and 100000')
    settings['control_cap'] = int(raw)
    return settings


def saved_settings():
    path = ROOT/'graph.json.gz'
    if not path.exists():
        return None
    with gzip.open(path, 'rb') as f:
        header = f.read(2048)
    prefix = b'{"settings":'
    if not header.startswith(prefix):
        return None  # Older graphs start with rows. Worker restores their own settings.
    return json.JSONDecoder().raw_decode(header[len(prefix):].decode('ascii'))[0]


def status():
    path = ROOT/'status.json'
    info = json.loads(path.read_text()) if path.exists() else dict(status='Ready')
    running = busy()
    if not running and info['status'] in ('Loading','Running','Saving'):
        info.update(status='Interrupted',error='See checkpoints/graph_only/worker.log')
    cfg_path = ROOT / 'config.json'
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg.setdefault('half_life', info.get('half_life', 16))
    defaults = graph_settings({}, cfg)
    # A still-running pre-split worker reports only the node percentage.
    if 'sleep_trim' in info and 'edge_trim' not in info:
        info['edge_trim'] = .75 * info['sleep_trim']
    for key, value in defaults.items():
        info.setdefault(key, value)
    saved = saved_settings()
    current = info.get('active_settings') if running else saved
    return dict(info, checkpoint_settings=current or saved, mlp_available=True, schedule=graph_schedule.read(ROOT), stages={k:INSTRUCTIONS[k] for k in STAGES},
                running=running, saved=(ROOT/'graph.json.gz').exists(), settings=defaults)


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
        existing.update(graph_settings(p, existing))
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
    cfg['actions'] = 10000 if cfg['continuous'] else int(p.get('actions',''))
    if not 1 <= cfg['actions'] <= 10000000:
        raise ValueError('actions must be between 1 and 10000000')
    cfg_path = ROOT / 'config.json'
    existing = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    saved = None if cfg['fresh'] else saved_settings()
    settings = graph_settings(p, saved or existing)
    if cfg['fresh'] or saved:
        cfg.update(settings)
    else:
        # Do not replace legacy checkpoint knobs with global defaults.
        missing = ('sleep_every', 'discovery_use', 'loop_pressure', 'novelty_reach')
        cfg.update({k:v for k,v in settings.items() if k in p or k in missing})
    cfg['mlp'] = p.get('mlp') is True
    if cfg['mlp'] and (cfg['mode'] != 'training' or settings['half_life'] <= 0):
        raise ValueError('Experimental MLP requires training with positive activation half-life.')
    (ROOT/'stop').unlink(missing_ok=True)
    with (ROOT/'worker.log').open('w') as log:
        process = subprocess.Popen([sys.executable,'-u','-m','scripts.graph_run',json.dumps(cfg)],
                                   cwd=PROJECT, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
    return dict(ok=True)
