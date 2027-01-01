"""Standalone graph experiment. No access to the neural checkpoint or optimizer."""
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
from scripts.graph_stages import PREVIOUS_TIERS, SLOTS_PER_TIER, curriculum
from scripts.run_retention import rotate_graph
from src.environments.graph_reading import Reader, Factoids, SandboxReader, END_RESERVE
from scripts.graph_metrics import SelectionMetrics, graph_records
from src.world_model.activation_tail import SCORE_SCALE, SCORING_SLIDERS, bound
from src.world_model.potential import CapacityStop
from src.world_model.potential import (PotentialGraph, CONTROLS, CONTROL_GROUPS, ACTIVE_CONTROLS,
                                       LEGACY_AGE, MAX_EVENTS_PER_TICK, FORM_THRESHOLD as DEFAULT_FORM_THRESHOLD)

ROOT = Path(__file__).resolve().parents[1]/'checkpoints'/'graph_only'
SAVE = ROOT/'graph.json.gz'
STATUS = ROOT/'status.json'
STOP = ROOT/'stop'


CORE_EDGE_CAP = 3_000_000


def check_capacity(g, width=1):
    # Reserve a byte and control, each with a literal and event matches.
    cohort = 2 + MAX_EVENTS_PER_TICK
    def fits():
        # Contiguous events add sources for the second tick, without
        # receiving a Cartesian product of incoming connections.
        extra = len(g._tick_active)
        return g.links + 2*cohort*(len(g._sources)+cohort+width+extra)+width <= CORE_EDGE_CAP
    while not fits():
        before = g.links
        g.sleep(pressure=True)
        g.stats['edge_pressure_sleeps'] += 1
        if g.links >= before and not fits():
            raise CapacityStop('graph link budget reached before next tick')


def publish(info):
    tmp = ROOT/'status.tmp'
    tmp.write_text(json.dumps(info))
    tmp.replace(STATUS)


def scale_for(g):
    return SCORE_SCALE + ('_unified' if g.memory.half_life else '') + ('_mlp3' if g.memory.experiment is not None else '')


def checkpoint_settings(g):
    return dict(limit=g.limit, control_cap=g.control_cap, edge_cap=g.edge_cap,
                exploration=g.exploration, half_life=g.memory.half_life,
                form_threshold=g.form_threshold, sleep_trim=g.sleep_trim,
                edge_trim=g.edge_trim, sleep_every=g.sleep_every,
                **{key: getattr(g,key) for key in SCORING_SLIDERS})


def save(g, state):
    if g.memory.experiment is not None:
        state['mlp_experiment'] = g.memory.experiment.save()
    data = dict(state=state, score_scale=scale_for(g), threshold_history=g.threshold_history, read_pairs=list(g.read_pairs), clock=g.clock, next_id=g.next_id, stats=g.stats,
                last=g.last, last_recall=g.last_recall, use=g.use, activation_use=g.activation_use, created=g.created, born=g.born, events=g.events,
                chunks={i: v.hex() for i,v in g.chunks.items()},
                memory_maps=dict(support=g.memory.support_history(), freq=g.memory._freq_map,
                                 avg_incoming=g.memory._avg_incoming_map))
    tmp = ROOT/'graph.tmp'
    with gzip.open(tmp, 'wt', compresslevel=1) as f:
        # Stream one adjacency row at a time instead of duplicating all edges.
        # Put the actual settings first for a bounded dashboard read.
        f.write('{"settings":' + json.dumps(checkpoint_settings(g)) + ',"rows":[')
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
    if 'edge_trim' not in settings and 'sleep_trim' in settings:
        settings['edge_trim'] = .75 * settings['sleep_trim']
    if 'fanout' in settings and 'edge_cap' not in settings:
        settings['edge_cap'] = settings.pop('fanout')
    g = PotentialGraph(**settings)
    if data.pop('spans', None) is not None:
        raise ValueError("Legacy two-graph checkpoint preserved. Start a new graph for unified training.")
    g.clock, g.next_id = data['clock'], data['next_id']
    g.stats.update(data['stats'])
    # Raw-score moments cannot be mapped through a nonlinear bound.
    # Keep learned graph data and reset only incompatible threshold statistics.
    g.saved_scale = data.get('score_scale')
    if g.saved_scale in (scale_for(g), scale_for(g)+'_mlp3'):
        g.threshold_history = {int(k): v for k, v in data.get('threshold_history', {}).items()
                               if int(k) in ACTIVE_CONTROLS}
    g.read_pairs = {tuple(row) for row in data['read_pairs']}
    g.activation_use.update({int(i): v for i,v in data.get('activation_use', {}).items()})
    for key in ('last','use','born'):
        getattr(g,key).update({int(i): v for i,v in data[key].items()})
    g.last_recall = {int(n): (tick, control)
                     for n, (tick, control) in data.get('last_recall', {}).items()
                     if int(n) in g.last and control in CONTROLS}
    g.events = {int(i): tuple(v) for i,v in data['events'].items()}
    g.chunks = {int(i): bytes.fromhex(v) for i,v in data['chunks'].items()}
    # Old snapshots have last activation times but no creation times.
    legacy_tick = max(0, g.clock - LEGACY_AGE)
    for node in g.last:
        g.created.setdefault(node, legacy_tick)
    g.created.update({int(k): v for k, v in data.get('created', {}).items()})
    for a,d,pairs in data['rows']:
        row = {}
        for dst, val in pairs:
            if isinstance(val, list):
                # Migrate old _ER (recency, decayed 0-1) to _EAC (activation_center).
                # Old recency values near 0 are stale; reset to 0.5 as a neutral center.
                # Values near 1.0 are recent and likely formed at high activation.
                if 'memory_maps' not in data and val[1] < 0.3:
                    val[1] = 0.5  # neutral center for stale edges
                if len(val) == 4:
                    val.append(legacy_tick)
                row[dst] = val
            else:
                row[dst] = [float(val), 0.5, 0.0, 0.0, legacy_tick]
        g.rows[a,d] = row
        g.links += len(row)
        for dst in row:
            g.in_count[dst] += 1
            g.in_edges[dst].add((a, d))
    g.index()
    # Restore persisted ActivationTail maps (fire frequency, signal averages).
    mm = data.get('memory_maps', {})
    if mm.get('support') and g.saved_scale in (scale_for(g), scale_for(g)+'_mlp3'):
        g.memory._support_map = {int(k): v for k, v in mm['support'].items()}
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
    if mm.get('avg_incoming'):
        g.memory._avg_incoming_map = {int(k): v for k, v in mm['avg_incoming'].items()}
    g.fit_state_nodes()
    return g, data['state']


def run(cfg, *, question_path=None, auto_sandbox=True, progress=None):
    continuous = cfg.get('continuous', False) and cfg['mode']=='training'
    publish(dict(status='Loading', mode=cfg['mode'], continuous=continuous))
    sleep_every = cfg.get('sleep_every', 200)
    if cfg['fresh']:
        if cfg.get('randomize'):
            # Randomize tunables so each fresh run explores a different config.
            rng = stdlib_random.Random()
            cfg['half_life'] = rng.randint(8, 64)
            cfg['form_threshold'] = rng.randint(2, 8)
            cfg['sleep_trim'] = round(rng.uniform(0.3, 3.0), 2)
            cfg['sleep_every'] = rng.randint(5, 30) * 100
            sleep_every = cfg['sleep_every']
        g = PotentialGraph(control_cap=cfg.get('control_cap'),limit=cfg['limit'], exploration=cfg['exploration'],
                           half_life=cfg.get('half_life', 16),
                           form_threshold=cfg.get('form_threshold', DEFAULT_FORM_THRESHOLD),
                           sleep_trim=cfg.get('sleep_trim', 10.0), edge_trim=cfg.get('edge_trim', 20.0),
                           edge_cap=cfg.get('edge_cap', cfg.get('fanout', 3072)))
        state = dict(stage=cfg['stage'], legacy_ranges=False, curriculum_version=3)
    else:
        g, state = load()
        state.setdefault('curriculum_version', 1)
        state.setdefault('legacy_ranges', state['stage'] in PREVIOUS_TIERS[PREVIOUS_TIERS.index('N'):])
        sleep_every = cfg.get('sleep_every', g.sleep_every)
        if 'limit' in cfg:
            if cfg['limit'] < len(g.last):
                raise ValueError('Node limit is below the current graph size')
            g.limit = cfg['limit']
        ratio = cfg.get('exploration',g.exploration)
        if ratio != g.exploration:
            g.threshold_history.clear()
            g.exploration = ratio
        if 'form_threshold' in cfg:
            g.form_threshold = cfg['form_threshold']
        if 'sleep_trim' in cfg:
            g.sleep_trim = cfg['sleep_trim']
        if 'edge_trim' in cfg:
            g.edge_trim = cfg['edge_trim']
        if 'edge_cap' in cfg:
            g.edge_cap = cfg['edge_cap']
            g.max_edges = cfg['edge_cap']
        elif 'fanout' in cfg:  # backwards compat with old configs
            g.edge_cap = cfg['fanout']
            g.max_edges = cfg['fanout']
        g.control_cap = cfg.get('control_cap',g.control_cap)
        for dest in g.in_edges:
            g.trim_incoming(dest)
        if 'half_life' in cfg:
            g.memory.set_half_life(cfg['half_life'])
        if cfg.get('change_stage') and cfg['mode']=='training' and cfg['stage'] != state['stage']:
            state.update(stage=cfg['stage'], wins=0, current=None, legacy_ranges=False, curriculum_version=3)
        # Migrate old slot-based state to simple format.
        for old_key in ('slots', 'passed', 'retry', 'text_cursor'):
            state.pop(old_key, None)
        if 'cursor' not in state:
            state['cursor'] = 0
        g.memory._support_map.clear()
    g.sleep_every = sleep_every
    changed = False
    for key in SCORING_SLIDERS:
        value = cfg.get(key, .5 if cfg['fresh'] else getattr(g,key))
        if not 0 <= value <= 1:
            raise ValueError(f'{key} must be between 0 and 1')
        if value != getattr(g,key):
            changed = True
            setattr(g,key,value)
    experiment = None
    if cfg.get('mlp'):
        if cfg['mode'] != 'training' or not g.memory.half_life:
            raise ValueError('Experimental MLP requires training with positive activation half-life.')
        from src.world_model.scoring_experiment import ScoringExperiment, METRICS
        experiment = ScoringExperiment(state.get('mlp_experiment'))
        g.memory.experiment = experiment
    if not cfg['fresh'] and (changed or g.saved_scale != scale_for(g) or cfg.get('change_stage')):
        g.threshold_history.clear()
        if experiment is not None:
            # Never pair measurements across an intervening fixed-score run.
            experiment.reset_pair()
    tiers = curriculum(state)
    state.setdefault('unique_baseline', g.stats['submit_correct'])
    if cfg['mode']=='training':
        if cfg.get('seed') is not None:
            import numpy as np
            g.random.seed(cfg['seed'])
            np.random.seed(cfg['seed'])
            state.setdefault('pool_seed', cfg['seed'])
        env = Factoids(state) if question_path is None else Factoids(state, question_path)
        if cfg.get('seed') is not None:
            env.rng.seed(cfg['seed'])
    else:
        env = SandboxReader()
    schedule = Schedule(ROOT, state) if auto_sandbox and cfg['mode']=='training' else None
    training_reader = None
    remaining = 0
    session_start = None
    session_revision = None
    initial = g.stats.copy()
    metrics = {key: SelectionMetrics(state, key) for key in ('training', 'sandbox')}
    reader = Reader(g, env, metrics[cfg['mode']], streaming=True, capacity_check=check_capacity)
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
        # Enter only between rounds. The next prompt has not been consumed.
        g.boundary()
        if not reader.streaming:
            reader.feed(reader.raw, log=False)
        report('Running')

    def snapshot_window():
        delta = g.stats - baseline
        return dict(growth_version=2, mode=mode(), end=g.stats['actions'], exploration=g.exploration, stage=state['stage'] if mode()=='training' else env.page,
                    half_life=g.memory.half_life,
                    form_threshold=g.form_threshold, sleep_trim=g.sleep_trim, edge_trim=g.edge_trim, sleep_every=sleep_every, edge_cap=g.edge_cap, control_cap=g.control_cap,
                    settings=checkpoint_settings(g), counts=delta)

    records = None
    refresh_records_at = 0.

    def checkpoint():
        save(g, state)
        if experiment is not None:
            report_data = experiment.report()
            report_data.update(graph_actions=g.stats['actions'], stage=state['stage'])
            temp = ROOT/'scoring_mlp.tmp'
            temp.write_text(json.dumps(report_data, indent=2, allow_nan=False))
            temp.replace(ROOT/'scoring_mlp.json')
        return time.monotonic(), int(time.time())
    def report(status, *, final=False):
        nonlocal records, refresh_records_at
        if records is None or time.monotonic() >= refresh_records_at or (
                final and records['action'] != g.stats['actions']):
            records = graph_records(g)
            refresh_records_at = time.monotonic() + 180
        elapsed = time.monotonic()-start
        delta = g.stats-initial
        nav = getattr(env, "nav", None)
        info = dict(status=status, mode=mode(), page=env.page,
                     active_settings=checkpoint_settings(g),
                     score_scale=scale_for(g) if g.memory.half_life else "lag_only",
                     mlp=experiment.status() if experiment is not None else None,
                     sandbox_ready=schedule.eligible() if schedule else False,
                     auto_remaining=remaining, next_sandbox=schedule.left() if schedule else None,
                     schedule_revision=schedule.config['revision'] if schedule else None,
                     nodes=len(g.last), limit=g.limit, edges=g.links, edge_limit=CORE_EDGE_CAP,

                     chunks=len(g.chunks), events=len(g.events), stats=g.stats,
                     seconds=int(elapsed), run=delta, target=reader.last,
                     buffer=repr(bytes(reader.buffer[-48:])),
                     last_submit=reader.last_submit, last_result=reader.last_result, controls=[CONTROLS[i] for i in ACTIVE_CONTROLS],
                     exploration=g.exploration, control_cap=g.control_cap, control_groups=CONTROL_GROUPS, control_split=True,
                     half_life=g.memory.half_life,
                     control_activity={CONTROLS[i]:round(max(g.impulse_state(i)[0], float(g.memory.activation[g.memory.slot[i]])),4)
                                       for i in ACTIVE_CONTROLS if i in g.memory.slot},
                     control_detail={CONTROLS[i]: dict(
                         decision=g.memory.last_decision.get(i),
                         activation_use=round(g.activation_use[i],3),
                         activation=round(max(g.impulse_state(i)[0], float(g.memory.activation[g.memory.slot[i]])), 4),
                         forward=round(float(g.memory.forward[g.memory.slot[i]]), 4),
                         inhibition=round(1.-(1.-g.memory.temporal_inhibition(g,i))*(1.-bound(max(0.,g.impulse_state(i)[1]-1.))), 4),
                         frequency=round(float(g.memory.fire_freq[g.memory.slot[i]]), 4),
                         avg_incoming=round(float(g.memory.avg_incoming[g.memory.slot[i]]), 4),
                         cs_incoming=round(float(g.memory.cs_incoming[g.memory.slot[i]]), 4))
                         for i in ACTIVE_CONTROLS if i in g.memory.slot},
                     single_winner=reader.streaming, adaptive_thresholds=reader.streaming, streaming=reader.streaming, bytes_read=len(reader.raw), input_size=len(reader._input),
                     prompt=reader.raw.decode('utf8','replace')[:500],
                     stage=state['stage'], wins=state.get('wins',0), reviewing=mode()=='training' and env.page != state['stage'],
                     unique_passed=len(state.get('passed_ids', [])), unique_baseline=state['unique_baseline'],
                     tier=tiers.index(state['stage'])+1, tiers=len(tiers), wins_needed=SLOTS_PER_TIER,
                     progress=tiers.index(state['stage'])*SLOTS_PER_TIER + state.get('wins',0),
                     seen=len(state.get('seen',[])),
                     budget=None if continuous else cfg['actions'],
                     continuous=continuous, saved_at=saved_at,
                     form_threshold=g.form_threshold, sleep_trim=g.sleep_trim, edge_trim=g.edge_trim, sleep_every=sleep_every, edge_cap=g.edge_cap,
                     windows=windows[-6:],
                     partial=snapshot_window(),
                     edge_health=records['health'], graph_records=records,
                     selections={key: tracker.report(reader) for key, tracker in metrics.items()},
                     offered=list(nav.offered) if nav else [],
                     last_command=nav.last if nav else None,
                     attempt_accuracy=round(g.stats['submit_correct'] / max(1, g.stats['submit_attempts']), 4),
                     submit_attempts=g.stats['submit_attempts'], submit_correct=g.stats['submit_correct'],
                     forced_submits=g.stats['forced_submits'], byte_answers=g.stats['byte_answers'],
                     step_cap=reader.step_cap, end_reserve=END_RESERVE if mode()=='training' else 0,
                     idle_limit=reader.idle_limit, miss_streak=state.get('miss_streak',0),
                     no_submit_misses=g.stats['no_submit_misses'],
                     activation_log=reader.activation_log[-2000:])
        publish(info)
        if progress is not None:
            progress(info)
    last_save, saved_at = checkpoint()
    rotate_graph(ROOT)
    report('Running')
    reason = 'Complete'
    last_refresh = None
    while True:
        now = time.monotonic()
        if STOP.exists():
            reason = 'Stopped'
            break
        if not continuous and now-start >= 3600:
            reason = 'Time limit'
            break
        if schedule:
            if (g.stats['actions'] % 64 == 0 and last_refresh != g.stats['actions']) or schedule.left() == 0:
                schedule.refresh()
                last_refresh = g.stats['actions']
            if training_reader is not None and (
                    not schedule.config['enabled'] or schedule.config['revision'] != session_revision
                    or now-session_start >= 3600 or remaining <= 0):
                if remaining == 0:
                    g.stats['sandbox_completed'] += 1
                else:
                    g.stats['sandbox_interrupted'] += 1
                return_to_question()
            if training_reader is None and schedule.left() == 0 and reader.question_steps == 0:
                close_window()
                session_start = time.monotonic()
                session_revision = schedule.config['revision']
                training_reader = reader
                env = SandboxReader()
                reader = Reader(g, env, metrics['sandbox'], streaming=True, capacity_check=check_capacity)
                remaining = schedule.config['duration']
                state['since_sandbox'] = 0
                g.stats['sandbox_sessions'] += 1
                report('Running')
                continue
        if training_reader is None and not continuous and g.stats['actions']-initial['actions']-(
                g.stats['auto_actions']-initial['auto_actions']) >= cfg['actions']:
            break
        count_training = schedule and training_reader is None and schedule.eligible()
        measuring = experiment is not None and training_reader is None
        if measuring:
            totals = metrics['training'].data['total']
            before_rounds = totals.get('rounds',0)
            before_passes = totals.get('success',0)
            before_unique = len(state.get('passed_ids',()))
            tier = state['stage']
            review = reader.env.page != tier
            prior_metrics = [g.stats[key] for key in METRICS]
        prior_actions = g.stats['actions']
        try:
            check_capacity(g, len(reader.raw)+1 if reader.streaming else 1)
            reader.step()
        except CapacityStop as exc:
            reason = 'Stopped · ' + str(exc)
            break
        acted = g.stats['actions'] != prior_actions
        if measuring:
            experiment.tick(len(state.get('passed_ids',()))-before_unique,
                            totals.get('success',0)-before_passes,
                            totals.get('rounds',0)-before_rounds,
                            tier=tier, review=review,
                            acted=acted,
                            measurements=[g.stats[k]-v for k,v in zip(METRICS,prior_metrics)],
                            advanced=state['stage'] != tier)
        if acted and training_reader is not None:
            remaining -= 1
            g.stats['auto_actions'] += 1
        elif acted and count_training:
            schedule.tick()
        if acted and g.stats['actions'] % sleep_every == 0:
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
    report('Saving', final=True)
    last_save, saved_at = checkpoint()
    report(reason)


if __name__ == '__main__':
    import fcntl
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: STOP.touch())
        try:
            run(json.loads(sys.argv[1]))
        except Exception as exc:
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            location = f'{Path(frame.filename).name}:{frame.lineno}'
            publish(dict(status='Error', error=f'{type(exc).__name__} at {location}: {exc}'))
            traceback.print_exc()
            sys.exit(1)
