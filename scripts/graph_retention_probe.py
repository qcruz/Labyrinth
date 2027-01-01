"""Disposable comparisons of sleep retention. Never saves or starts a worker."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import graph_run as worker
from src.world_model.potential import ACTIVE_CONTROLS, CONTROLS, _HITS, _USE


def load(path):
    with patch.object(worker, 'SAVE', path):
        graph, state = worker.load()
    return graph, worker.Factoids(state)


def control_edges(g, node):
    return {dst: edge for dst, edge in g.rows.get((node, 1), {}).items()
            if dst in ACTIVE_CONTROLS}


def frames(env):
    current = env.state['current']
    result = {}
    for entry in env.state['seen']:
        env.state['current'] = entry
        result[env.read()] = entry
    env.state['current'] = current
    return result


def audit(g, env):
    """Identify full input spans only after the graph has learned them."""
    examples = frames(env)
    by_stage = {}
    for raw, entry in examples.items():
        counts = by_stage.setdefault(entry[0], Counter())
        counts['seen'] += 1
        node = g.literal.get(raw)
        if node is None:
            continue
        edges = control_edges(g, node)
        confirmed = [e for e in edges.values() if len(e) > _HITS and e[_HITS]]
        counts.update(present=1, repeated=int(g.use[node] > 1),
                      linked=int(bool(edges)), confirmed=int(bool(confirmed)),
                      credited=int(any(len(e) > _USE and e[_USE] for e in edges.values())))
    print('actions', g.stats['actions'])
    for stage, counts in by_stage.items():
        print(stage, dict(counts))


def preview(g, env):
    examples = frames(env)
    ids = {g.literal[raw]: entry for raw,entry in examples.items() if raw in g.literal}
    print('snapshot',g.stats['actions'],'frames',len(examples),'present',len(ids))
    for variant in ('baseline','length','opportunity','redundancy','combined'):
        order, _ = g.retention_order(experiment=variant)
        drop = set(order[:max(1,int(len(order)*g.sleep_trim/100))])
        print(variant, 'cut',len(drop),'survive',len(ids.keys()-drop),
              'current tier',sorted(i for i in ids.keys()-drop if ids[i][0]==env.state['stage']),
              'credited cut',sum(g.activation_use[i]>0 for i in drop),
              'lost mass',round(sum(g.activation_use[i] for i in drop),3), flush=True)


def replay(g, env, variant, count, rounds, seed):
    examples = frames(env)
    stage = env.state['stage']
    # Choose short actual prompts for a bounded run. No answer or control hints.
    sample = sorted((raw for raw,entry in examples.items() if entry[0]==stage),
                    key=lambda raw:(len(raw),raw))[:count]
    if not sample:
        raise ValueError('No seen prompts at this tier')
    original = g.retention_order
    g.retention_order = partial(original, experiment=variant)
    initial = g.stats.copy()
    reader = worker.Reader(g,env,streaming=True,capacity_check=worker.check_capacity)
    previous = {}
    totals = Counter()
    for cycle in range(rounds):
        for k,raw in enumerate(sample):
            trial = seed+cycle*count+k
            g.random.seed(trial)
            np.random.seed(trial)
            env.rng.seed(trial)
            env.state['current'] = examples[raw]
            reader.observe()
            before = g.stats.copy()
            node = first = None
            prior = {}
            # Capture the actual graph forecasts BEFORE the first post-input action.
            select = g.select
            def observe(*args,**kwargs):
                nonlocal node, first, prior
                action = select(*args,**kwargs)
                if len(reader.raw)==len(raw) and node is None:
                    node = g.literal.get(raw)
                    assert node is not None and node in g._tick_active
                    first = action
                    prior = {dst:e for dst,e in control_edges(g,node).items()
                             if any(f[0]==node and f[1]==1 and f[2] is e
                                    for f in g.memory._pending.get(dst,()))}
                return action
            with patch.object(g,'select',observe):
                while all(g.stats[k] == before[k] for k in ('submit_attempts', 'no_submit_misses', 'control_passes', 'write_passes')):
                    worker.check_capacity(g,len(reader.raw)+1)
                    actions = g.stats['actions']
                    reader.step()
                    if g.stats['actions']!=actions and g.stats['actions']%g.sleep_every==0:
                        g.sleep()
            passed = g.stats['submit_correct'] > before['submit_correct']
            full = node is not None
            retained = full and previous.get(raw)==node
            totals.update(rounds=1,complete=int(full),same_id=int(retained),
                          forecast=int(bool(prior)),matched=int(first in prior),
                          passed=int(passed),match_pass=int(passed and first in prior))
            if full:
                previous[raw] = node
            print(variant,cycle,examples[raw],len(raw),node, 'reused',retained,
                  'predicted',[CONTROLS[n] for n in prior], 'first',CONTROLS.get(first),
                  'pass',passed,'sleeps',g.stats['sleeps']-before['sleeps'],flush=True)
        if cycle+1<rounds:
            g.sleep()
        print('after block',cycle,'survivors',[(i,g.use[i],round(g.activation_use[i],4),
              [(CONTROLS[j],e[_HITS] if len(e)>_HITS else 0,round(e[_USE],4) if len(e)>_USE else 0)
               for j,e in control_edges(g,i).items()]) for i in previous.values() if i in g.last],flush=True)
    diff = g.stats-initial
    print(variant,dict(totals),'bytes',diff['byte_hits'],diff['byte_trials'],
          'sleeps',diff['sleeps'],'actions',diff['actions'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--mode',choices=['audit','preview','baseline','combined','length','opportunity','redundancy'],default='preview')
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--seed',type=int,default=817)
    args=p.parse_args()
    graph,env=load(args.path)
    if args.mode=='audit':
        audit(graph,env)
    elif args.mode=='preview':
        preview(graph,env)
    else:
        replay(graph,env,args.mode,args.count,args.rounds,args.seed)
