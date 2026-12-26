"""Standalone graph experiment. No access to the neural checkpoint or optimizer."""
import fcntl
import gzip
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import random as stdlib_random

from scripts.graph_schedule import Schedule
from scripts.graph_stages import TIERS, SLOTS_PER_TIER
from scripts.run_retention import rotate_graph
from src.environments.graph_reading import Reader, Factoids, SandboxReader
from src.world_model.activation_tail import ActivationTail
from src.world_model.potential import (PotentialGraph, CONTROLS, CONTROL_GROUPS, ACTIVE_CONTROLS,
                                       ew, _EC, _EA, FORM_THRESHOLD as DEFAULT_FORM_THRESHOLD)

ROOT = Path(__file__).resolve().parents[1]/'checkpoints'/'graph_only'
SAVE = ROOT/'graph.json.gz'
STATUS = ROOT/'status.json'
STOP = ROOT/'stop'


def publish(info):
    tmp = ROOT/'status.tmp'
    tmp.write_text(json.dumps(info))
    tmp.replace(STATUS)


def save(g, state):
    data = dict(state=state, read_pairs=list(g.read_pairs), clock=g.clock, next_id=g.next_id, stats=g.stats,
                last=g.last, use=g.use, born=g.born, events=g.events,
                chunks={i: v.hex() for i,v in g.chunks.items()},
                memory_maps=dict(freq=g.memory._freq_map, avg=g.memory._avg_map,
                                 avg_incoming=g.memory._avg_incoming_map),
                settings=dict(limit=g.limit, edge_limit=g.edge_limit, edge_cap=g.edge_cap,
                              exploration=g.exploration, spontaneous=g.spontaneous, half_life=g.memory.half_life,
                              form_threshold=g.form_threshold, sleep_trim=g.sleep_trim),
)
    tmp = ROOT/'graph.tmp'
    with gzip.open(tmp, 'wt', compresslevel=1) as f:
        # Stream one adjacency row at a time instead of duplicating all edges.
        f.write('{"rows":[')
        for index, ((a, d), row) in enumerate(g.rows.items()):
            if index:
                f.write(',')
            f.write(json.dumps([a, d, list(row.items())], separators=(',', ':')))
        f.write('],')
        f.write(json.dumps(data, separators=(',', ':'))[1:])
    tmp.replace(SAVE)


def load():
    with gzip.open(SAVE, 'rt') as f:
        data = json.load(f)
    settings = data['settings']
    if 'fanout' in settings and 'edge_cap' not in settings:
        settings['edge_cap'] = settings.pop('fanout')
    g = PotentialGraph(**settings)
    g.clock, g.next_id = data['clock'], data['next_id']
    g.stats.update(data['stats'])
    g.read_pairs = {tuple(row) for row in data['read_pairs']}
    for key in ('last','use','born'):
        getattr(g,key).update({int(i): v for i,v in data[key].items()})
    g.events = {int(i): tuple(v) for i,v in data['events'].items()}
    g.chunks = {int(i): bytes.fromhex(v) for i,v in data['chunks'].items()}
    for a,d,pairs in data['rows']:
        row = {}
        for dst, val in pairs:
            if isinstance(val, list):
                # Migrate old _ER (recency, decayed 0-1) to _EAC (activation_center).
                # Old recency values near 0 are stale; reset to 0.5 as a neutral center.
                # Values near 1.0 are recent and likely formed at high activation.
                if val[1] < 0.3:
                    val[1] = 0.5  # neutral center for stale edges
                row[dst] = val
            else:
                row[dst] = [float(val), 0.5, 0.0, 0.0]
        g.rows[a,d] = row
        g.links += len(row)
        for dst in row:
            g.in_count[dst] += 1
            g.in_edges[dst].add((a, d))
    g.index()
    # Restore persisted ActivationTail maps (fire frequency, signal averages).
    mm = data.get('memory_maps', {})
    if mm.get('freq'):
        g.memory._freq_map = {int(k): v for k, v in mm['freq'].items()}
    elif g.clock > 0:
        # Bootstrap fire_freq from use counts for graphs saved before persistence.
        # Estimate steady-state: node fired every (clock/use) ticks with 0.99 decay.
        from math import log
        for node, count in g.use.items():
            if count > 0:
                avg_gap = max(g.clock / count, 1)
                decay_per_gap = 0.99 ** avg_gap
                # Steady-state of geometric series: 1 / (1 - r)
                steady = 1.0 / max(1.0 - decay_per_gap, 0.001)
                g.memory._freq_map[node] = min(steady, 200.0)
    if mm.get('avg'):
        g.memory._avg_map = {int(k): v for k, v in mm['avg'].items()}
    if mm.get('avg_incoming'):
        g.memory._avg_incoming_map = {int(k): v for k, v in mm['avg_incoming'].items()}
    return g, data['state']


def run(cfg):
    continuous = cfg.get('continuous', False) and cfg['mode']=='training'
    publish(dict(status='Loading', mode=cfg['mode'], continuous=continuous))
    sleep_every = cfg.get('sleep_every', 1000)
    if cfg['fresh']:
        if cfg.get('randomize'):
            # Randomize tunables so each fresh run explores a different config.
            rng = stdlib_random.Random()
            cfg['half_life'] = rng.randint(8, 64)
            cfg['form_threshold'] = rng.randint(2, 8)
            cfg['sleep_trim'] = round(rng.uniform(0.3, 3.0), 2)
            cfg['sleep_every'] = rng.randint(5, 30) * 100
            cfg['spontaneous'] = round(rng.uniform(0.08, 0.25), 2)
            sleep_every = cfg['sleep_every']
        g = PotentialGraph(limit=cfg['limit'], exploration=cfg['exploration'],
                           spontaneous=cfg['spontaneous'], half_life=cfg.get('half_life', 16),
                           form_threshold=cfg.get('form_threshold', DEFAULT_FORM_THRESHOLD),
                           sleep_trim=cfg.get('sleep_trim', 0.5),
                           edge_cap=cfg.get('edge_cap', cfg.get('fanout', 2048)))
        state = dict(stage=cfg['stage'])
    else:
        g, state = load()
        g.spontaneous = cfg['spontaneous']
        if 'form_threshold' in cfg:
            g.form_threshold = cfg['form_threshold']
        if 'sleep_trim' in cfg:
            g.sleep_trim = cfg['sleep_trim']
        if 'edge_cap' in cfg:
            g.edge_cap = cfg['edge_cap']
            g.max_edges = cfg['edge_cap']
        elif 'fanout' in cfg:  # backwards compat with old configs
            g.edge_cap = cfg['fanout']
            g.max_edges = cfg['fanout']
        if 'half_life' in cfg:
            g.memory = ActivationTail(cfg['half_life'])
        if cfg.get('change_stage') and cfg['mode']=='training' and cfg['stage'] != state['stage']:
            state.update(stage=cfg['stage'], wins=0)
        # Migrate old slot-based state to simple format.
        for old_key in ('slots', 'passed', 'retry', 'text_cursor'):
            state.pop(old_key, None)
        if 'cursor' not in state:
            state['cursor'] = 0
    env = Factoids(state) if cfg['mode']=='training' else SandboxReader()
    schedule = Schedule(ROOT, state) if cfg['mode']=='training' else None
    training_reader = None
    remaining = 0
    session_start = None
    session_revision = None
    initial = g.stats.copy()
    reader = Reader(g, env)
    if cfg['fresh'] and SAVE.exists():
        os.link(SAVE, ROOT/f'archive-{time.time_ns()}.json.gz')
    start = time.monotonic()
    last_report = start
    windows = state.setdefault('windows', [])
    baseline = initial
    def mode():
        return 'sandbox' if training_reader is not None else cfg['mode']

    def close_window():
        nonlocal baseline
        if g.stats['actions'] > baseline['actions']:
            windows.append(snapshot_window())
            del windows[:-100]
            baseline = g.stats.copy()

    def return_to_question():
        nonlocal reader, env, training_reader, remaining
        close_window()
        reader = training_reader
        training_reader = None
        env = reader.env
        remaining = 0
        # Sleep may have removed nodes during the session. Reactivate visible
        # context without double-counting external bytes or clearing the draft.
        g.boundary()
        for byte in reader.raw:
            g.activate(byte)
        for byte in reader.buffer:
            g.activate(byte)
        report('Running')

    def snapshot_window():
        delta = g.stats - baseline
        controls = sum(delta[k] for k in CONTROLS.values())
        return dict(growth_version=2, mode=mode(), end=g.stats['actions'], stage=state['stage'] if mode()=='training' else env.page,
                    spike_rate=g.spontaneous, half_life=g.memory.half_life,
                    form_threshold=g.form_threshold, sleep_trim=g.sleep_trim, sleep_every=sleep_every, edge_cap=g.edge_cap,
                    selected=controls-delta['spontaneous'], counts=delta)

    def edge_health():
        cs_nonzero = 0
        cs_max = 0.
        ea_nonzero = 0
        ea_max = 0.
        ctrl_ids = set(CONTROLS)
        ctrl_cs_total = 0
        ctrl_edges = 0
        for row in g.rows.values():
            for dst, edge in row.items():
                if not isinstance(edge, list):
                    continue
                if edge[_EC] > 0:
                    cs_nonzero += 1
                    cs_max = max(cs_max, edge[_EC])
                if edge[_EA] > 0.01:
                    ea_nonzero += 1
                    ea_max = max(ea_max, edge[_EA])
                if dst in ctrl_ids:
                    ctrl_edges += 1
                    ctrl_cs_total += edge[_EC]
        return dict(cs_nonzero=cs_nonzero, cs_max=round(cs_max, 1),
                    ea_live=ea_nonzero, ea_max=round(ea_max, 4),
                    ctrl_edges=ctrl_edges, ctrl_cs_total=round(ctrl_cs_total, 1),
                    fire_rate=round(100 * cs_nonzero / max(1, g.links), 1))

    def checkpoint():
        save(g, state)
        return time.monotonic(), int(time.time())
    def report(status):
        elapsed = time.monotonic()-start
        delta = g.stats-initial
        publish(dict(status=status, mode=mode(), page=env.page,
                     auto_remaining=remaining, next_sandbox=schedule.left() if schedule else None,
                     schedule_revision=schedule.config['revision'] if schedule else None,
                     nodes=len(g.last), limit=g.limit, edges=g.links,
                     chunks=len(g.chunks), events=len(g.events), stats=g.stats,
                     seconds=int(elapsed), run=delta, target=reader.last,
                     buffer=repr(bytes(reader.buffer[-48:])), staged=repr(reader.staged[:48]),
                     last_submit=reader.last_submit, controls=[CONTROLS[i] for i in ACTIVE_CONTROLS],
                     control_groups=CONTROL_GROUPS, control_split=True,
                     half_life=g.memory.half_life,
                     control_activity={CONTROLS[i]:round(float(g.memory.activation[g.memory.slot[i]]),4)
                                       for i in ACTIVE_CONTROLS if i in g.memory.slot},
                     control_detail={CONTROLS[i]: dict(
                         activation=round(float(g.memory.activation[g.memory.slot[i]]), 4),
                         forward=round(float(g.memory.forward[g.memory.slot[i]]), 4),
                         signal=round(float(g.memory.signal[g.memory.slot[i]]), 4),
                         avg_signal=round(float(g.memory.avg_signal[g.memory.slot[i]]), 4),
                         cs_incoming=round(float(g.memory.cs_incoming[g.memory.slot[i]]), 4))
                         for i in ACTIVE_CONTROLS if i in g.memory.slot},
                     prompt=reader.raw.decode('utf8','replace')[:500],
                     stage=state['stage'], wins=state.get('wins',0), reviewing='retry' in state and mode()=='training',
                     unique=TIERS.index(state['stage'])*SLOTS_PER_TIER + state.get('wins',0), seen=len(state.get('seen',[])),
                     budget=None if continuous else cfg['actions'],
                     continuous=continuous, spike_rate=g.spontaneous, saved_at=saved_at,
                     form_threshold=g.form_threshold, sleep_trim=g.sleep_trim, sleep_every=sleep_every, edge_cap=g.edge_cap,
                     windows=windows[-6:],
                     partial=snapshot_window(),
                     edge_health=edge_health() if g.stats['actions'] % 100 < 2 else None,
                     organic={CONTROLS[i]: g.stats[CONTROLS[i]] - g.stats.get('assisted_'+CONTROLS[i], 0)
                              for i in ACTIVE_CONTROLS},
                     attempt_accuracy=round(g.stats['submit_correct'] / max(1, g.stats['submit_attempts']), 4),
                     submit_attempts=g.stats['submit_attempts'], submit_correct=g.stats['submit_correct'],
                     forced_submits=g.stats['forced_submits'], byte_answers=g.stats['byte_answers'],
                     step_cap=30,
                     activation_log=reader.activation_log[-2000:]))
    last_save, saved_at = checkpoint()
    rotate_graph(ROOT)
    report('Running')
    reason = 'Complete'
    while True:
        now = time.monotonic()
        if STOP.exists():
            reason = 'Stopped'
            break
        if not continuous and now-start >= 3600:
            reason = 'Time limit'
            break
        if schedule:
            if g.stats['actions'] % 64 == 0 or schedule.left() == 0:
                schedule.refresh()
            if training_reader is not None and (
                    not schedule.config['enabled'] or schedule.config['revision'] != session_revision
                    or now-session_start >= 3600 or remaining <= 0):
                if remaining == 0:
                    g.stats['sandbox_completed'] += 1
                else:
                    g.stats['sandbox_interrupted'] += 1
                return_to_question()
            if training_reader is None and schedule.left() == 0:
                close_window()
                session_start = time.monotonic()
                session_revision = schedule.config['revision']
                training_reader = reader
                env = SandboxReader()
                reader = Reader(g,env)
                remaining = schedule.config['duration']
                state['since_sandbox'] = 0
                g.stats['sandbox_sessions'] += 1
                report('Running')
                continue
        if training_reader is None and not continuous and g.stats['actions']-initial['actions']-(
                g.stats['auto_actions']-initial['auto_actions']) >= cfg['actions']:
            break
        reader.step()
        if training_reader is not None:
            remaining -= 1
            g.stats['auto_actions'] += 1
        elif schedule:
            schedule.tick()
        if g.stats['actions'] % sleep_every == 0:
            g.sleep()
        if g.stats['actions']-baseline['actions'] >= 10000:
            close_window()
        if now-last_report >= 1:
            report('Running')
            last_report = now
        if now-last_save >= 120:
            report('Saving')
            last_save, saved_at = checkpoint()
            report('Running')
    if training_reader is not None:
        g.stats['sandbox_interrupted'] += 1
        return_to_question()
    close_window()
    report('Saving')
    last_save, saved_at = checkpoint()
    report(reason)


if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: STOP.touch())
        try:
            run(json.loads(sys.argv[1]))
        except Exception as exc:
            publish(dict(status='Error', error=str(exc)))
            traceback.print_exc()
            sys.exit(1)
