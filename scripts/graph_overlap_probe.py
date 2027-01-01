"""Offline digit replay. Never starts a worker, publishes status or saves a graph."""
import argparse
import json
import math
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from scripts import graph_run as worker
from src.environments import graph_reading as reading
from src.world_model import activation_tail as tail
from src.world_model.potential import ACTIVE_CONTROLS, SUBMIT, prediction_strength, lag_spread


def distributed(votes):
    """Allocate each vote evenly, keeping the best share per underlying tick."""
    best = {}
    for ticks, vote in votes:
        share = vote / len(ticks)
        for tick in ticks:
            best[tick] = max(best.get(tick, 0.), share)
    return sum(best.values())


bound = tail.bound


class Origins:
    def __init__(self, graph):
        self.g = graph
        self.original = graph._match_events
        self.ticks = {}

    def match(self, endpoints):
        g = self.g
        events = self.original(endpoints)
        # A recalled literal shares the recall tick. A contiguous read spans
        # its byte positions. Previous sources still refer to their old tick.
        current = dict.fromkeys(endpoints, frozenset([g.clock]))
        if len(endpoints) > 1 and endpoints[1] in g.chunks and endpoints[0] in range(256):
            size = len(g.chunks[endpoints[1]])
            current[endpoints[1]] = frozenset(range(g.clock-size+1, g.clock+1))
        for node in events:
            src, lag, dst = g.events[node][:3]
            if not lag:
                current[node] = current.get(src, frozenset()) | current.get(dst, frozenset())
                continue
            current[node] = self.ticks[src] | current[dst]
        self.ticks.update(current)
        return events

    def votes(self, dst):
        """Reconstruct the exact winning lag per active source before pooling."""
        g = self.g
        merged = {}
        for src, lag in g.in_edges.get(dst, ()):
            if src not in g._sources or not g.lag_matches(g.rows[src,lag][dst], lag, g.clock+1-g._sources[src]):
                continue
            edge = g.rows[src, lag][dst]
            if src not in merged or (edge[0], -lag) > merged[src][:2]:
                merged[src] = (edge[0], -lag, edge)
        for src, (_, _, edge) in merged.items():
            if edge[1] >= 1e-6:
                act = float(g.memory.activation[g.memory.slot[src]])
                error = max(0.,abs(act-edge[1])/edge[1] - (1.-g.memory.rates[g.memory.slot[src]]**(2*lag_spread(edge))))
                match = tail.timing_match(error)*(1-g.attenuation.get(src,0.))
                yield self.ticks[src], match*prediction_strength(edge), match
        for src,(strength,tick) in g.induced.items():
            item = g.timed_edges(src,g.clock+1-tick).get(dst)
            if item is not None:
                match = strength*(1-g.attenuation.get(src,0.))
                yield frozenset([tick]), match*prediction_strength(item[1]), match


def replay(path, mode, count=10, seed=42):
    with patch.object(worker, 'SAVE', Path(path)):
        g, state = worker.load()
    env = reading.Factoids(state)
    questions = Random(seed).sample([q for q in state['seen'] if q[0]=='digit'], count)
    g.threshold_history.clear()  # identical cold calibration, no old raw-scale history
    origins = Origins(g)
    original_base = g.memory.base_scores
    original_score = tail.score_features
    overlap = mode in ('overlap','both')
    bounded = mode in ('bound','both')
    votes_at_submit = []
    def score(*args, **kwargs):
        values = original_score(*args, **kwargs)
        return bound(values) if bounded else values
    def base(graph, blocked, controls):
        mem = graph.memory
        if mem._base is None:
            for node in ACTIVE_CONTROLS:
                if node not in mem.slot or not mem.forward[mem.slot[node]]:
                    continue
                j = mem.slot[node]
                if overlap or node == SUBMIT:
                    votes = list(origins.votes(node))
                    mass = sum(m for _,_,m in votes if m>1e-10)
                    votes = [(t,v) for t,v,m in votes if m>1e-10]
                    raw = sum(v for _,v in votes)/(1+mass)
                    assert math.isclose(raw,mem.forward[j],abs_tol=1e-8)
                    adjusted = bound(distributed(votes))
                    if node == SUBMIT:
                        votes_at_submit.append((raw, adjusted))
                    if overlap:
                        mem.forward[j] = adjusted
        return original_base(graph, blocked, controls)
    print(mode, 'snapshot', g.stats['actions'], flush=True)
    results = []
    with patch.object(g, '_match_events', origins.match), patch.object(g.memory, 'base_scores', base), \
         patch.object(tail, 'score_features', score):
        for k, question in enumerate(questions):
            state['current'] = question
            g.random.seed(seed+k)
            np.random.seed(seed+k)
            env.rng.seed(seed+k)
            if k == 0:
                r = reading.Reader(g,env,streaming=True)
            else:
                r.observe()
            total = len(r._input)
            first = g.stats.copy()
            votes_at_submit.clear()
            while all(g.stats[k] == first[k] for k in ('submit_attempts', 'no_submit_misses', 'control_passes', 'write_passes')):
                r.step()
            delta = g.stats-first
            result = dict(q=question[1], size=total, read=delta['external_bytes'],
                          actions=delta['actions'], early=delta['early_submits'],
                          no_submit=delta['no_submit_misses'], passed=delta['submit_correct'],
                          digit=int(len(r.last_submit or '')==4 and r.last_submit[2].isdigit()),
                          output=r.last_submit, support=sum(v[0] for v in votes_at_submit),
                          pooled=sum(v[1] for v in votes_at_submit))
            print(json.dumps(result),flush=True)
            results.append(result)
    print(mode, {k:sum(v[k] for v in results) for k in results[0] if k not in ('q','output')},flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot')
    p.add_argument('mode',choices=['base','bound','overlap','both'])
    p.add_argument('--count',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    args = p.parse_args()
    replay(args.snapshot, args.mode, args.count, args.seed)
