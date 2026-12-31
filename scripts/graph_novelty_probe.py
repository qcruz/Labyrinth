"""Read-only v10 study. Run with python3 -m scripts.graph_novelty_probe.
Writes anonymous measurements to stdout. Graph updates stay in this process.
"""
import argparse
from pathlib import Path
import json
import math
from random import Random
import sys

import numpy as np

from scripts import graph_run
from src.environments.graph_reading import Factoids
from src.world_model.activation_tail import FORECAST_TOLERANCE, timing_match
from src.world_model.novelty import (NoveltyPaths, RECENCY_WEIGHT,
                                     UNFAMILIARITY_WEIGHT, UNCERTAINTY_WEIGHT)
from src.world_model.potential import SUBMIT, WIDTH, prediction_precision, lag_spread


# Preserve the v10 reference formula for the historical comparison.
SURPRISE_GAIN = .15


def observation_value(novelty, support):
    """Differentiate discovery without rewarding unpredictable familiar input."""
    n = min(1., max(0., novelty))
    surprise = 1. - min(1., max(0., support))
    return .5 * n * (1. + n) + SURPRISE_GAIN * n * (1. - n) * surprise


def observation_novelty(graph, node):
    """Pre-observation local novelty without rebuilding the sparse projection."""
    paths = graph.novelty_paths
    idx = paths.index.get(node) if paths is not None else None
    uncertainty = float(paths.uncertainty[idx]) if idx is not None else 1.
    uses = graph.use[node]
    trace = graph.memory.decay ** (graph.clock - graph.last[node]) if uses else 0.
    return (RECENCY_WEIGHT * (1. - trace)
            + UNFAMILIARITY_WEIGHT / math.sqrt(1. + uses)
            + UNCERTAINTY_WEIGHT * uncertainty)


def features(g, active, support, link):
    # Oldest possible trace is zero. Reuse v10's actual pre-observation statistics.
    paths = g.novelty_paths
    n = max(observation_novelty(g, x) for x in active)
    node = active[-1]
    count = g.use[node]
    age = g.clock - g.last[node]
    trace = g.memory.decay ** age if count else 0.
    activation = .5 * (1 - trace + 1 / math.sqrt(1 + count))
    uncertainty = float(paths.uncertainty[paths.index[node]])
    length = len(g.chunks[node]) if node in g.chunks else 1
    short = 1 / length
    surprise = 1 - support
    structural = .5 * (short + link)
    blend = .25 * activation + .25 * surprise + .35 * structural + .15 * uncertainty
    return [observation_value(n, support), surprise, short, link, structural,
            blend, float(length < 3), activation, uncertainty]


def measure(g, data, learn=False):
    # Anchor each prompt to a submit, with no carry-over of active sources.
    clock = g.clock
    old = {}
    g.boundary()
    if learn:
        g.activate(SUBMIT, score_next=False)
    else:
        g._sources[SUBMIT] = clock
    rows = []
    for pos, b in enumerate(data):
        tail = data[max(0, pos+1-WIDTH):pos+1]
        active = [b]
        for i in range(len(tail)-1):
            literal = g.literal.get(tail[i:])
            if literal is not None:
                active.append(literal)
                break
        previous = SUBMIT if not pos else data[pos-1]
        edge = g.rows.get((previous,1),{}).get(b)
        link = 1/math.sqrt(1+edge[0]) if edge else 1.
        if learn:
            votes = [(p[3],p[5]) for p in g.memory._pending.get(b, ())]
        else:
            # Restrict the frozen forecast calculation to the observed byte.
            best = {}
            for src, lag in g.in_edges.get(b, ()):
                tick = g._sources.get(src)
                if tick is None or not g.lag_matches(g.rows[src,lag][b], lag, g.clock+1-tick):
                    continue
                e = g.rows[src,lag][b]
                if src not in best or (e[0],-lag) > best[src][:2]:
                    best[src] = (e[0],-lag,e)
            votes = []
            for src, (_,_,e) in best.items():
                if e[1] < 1e-6:
                    continue
                error = abs(g.memory.decay ** (g.clock-g._sources[src]) / e[1] - 1)
                error = max(0.,error-(1.-g.memory.decay**(2*lag_spread(e))))
                if error <= FORECAST_TOLERANCE:
                    match = timing_match(error)
                    votes.append((match*prediction_precision(e,g.chance_rate(b)),match))
        support = sum(v for v,_ in votes)/(1+sum(m for _,m in votes))
        g.clock += 1
        rows.append(features(g,active,support,link))
        if learn:
            g.clock -= 1
            g.activate(b, external=True, score_next=False)
        else:
            active.extend(g._match_events(active))
            for node in active:
                g._sources[node] = g.clock
                if node not in old:
                    old[node] = (g.last[node],g.use[node])
                g.last[node] = g.clock
                g.use[node] += 1
    if not learn:
        for node, (last,count) in old.items():
            g.last[node],g.use[node] = last,count
        g.clock = clock
    return np.asarray(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=graph_run.SAVE,
                        help='The action 20985 v10 snapshot, including archived copies')
    args = parser.parse_args()
    graph_run.SAVE = args.checkpoint
    g, state = graph_run.load()
    if g.stats['actions'] != 20985 or state['cursor'] != 375:
        parser.error('Requires the v10 snapshot at action 20985. Specify --checkpoint.')
    env = Factoids(state)
    # The question active at action 19229 was review index 226.
    reviews = [i for k,i in state['seen'][:358] if i != 226]
    assert state['seen'][226] == ['upper',226]
    assert len(reviews)==357 and len(g.last)==g.limit
    g.novelty_paths = NoveltyPaths(g)
    def body(i):
        prompt,answer,_ = env.text_pool[i]
        return (prompt + (' '+answer if answer else '')).encode()
    unseen = list(range(375,732))
    print('loaded',g.clock,g.links,file=sys.stderr)
    def emit(arm,i,pass_id,data,cut,learn):
        a=measure(g,data,learn)
        print(json.dumps([arm,i,pass_id,cut,a[:cut].mean(0).tolist(),
                          a[:min(16,cut)].mean(0).tolist(),a.mean(0).tolist()]),flush=True)
    # Replay the common A-N instruction after the body in both groups.
    from scripts.graph_stages import INSTRUCTIONS
    suffix = ('\n'+INSTRUCTIONS['A-N']).encode()
    for i in reviews + list(range(358,732)):
        data = body(i)
        emit('frozen',i,0,data+suffix,len(data),False)
    print('frozen complete',file=sys.stderr)
    rng=Random(121)
    chosen=rng.sample(reviews,32)+rng.sample(unseen,32)
    # Repeat with normal edge updates. No control policy, sleep or new node slots.
    for p in range(1,4):
        rng.shuffle(chosen)
        for i in chosen:
            data=body(i)
            emit('replay',i,p,data,len(data),True)
        print('pass',p,'complete',file=sys.stderr)
    assert len(g.last)==g.limit


if __name__=='__main__':
    main()
