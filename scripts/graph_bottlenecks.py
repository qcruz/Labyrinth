"""Offline diagnostics. python3 -m scripts.graph_bottlenecks {cascade,submit}"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from scripts.graph_retention_probe import frames, load, worker
from src.world_model.potential import ACTIVE_CONTROLS, CONTROLS, SUBMIT, _HITS, _TRIALS


def report(kind, **data):
    print(json.dumps(dict(kind=kind, **data), default=float), flush=True)


def cascade(g, prompts):
    # Match the node phase of sleep. Edge cuts and new promotions happen later.
    g.decay_edges(500)
    order, idle = g.retention_order(sleeping=True)
    rank = {n: i for i, n in enumerate(order, 1)}
    questions = {g.literal[raw]: entry for raw, entry in prompts.items() if raw in g.literal}
    parents = defaultdict(list)
    for n, event in g.events.items():
        if n not in g.broken_events:
            for child in set(event[:3:2]):
                parents[child].append(n)
    hits, trials = Counter(), Counter()
    for (src, _), row in g.rows.items():
        for edge in row.values():
            if len(edge) > _HITS:
                hits[src] += edge[_HITS]
                trials[src] += edge[_TRIALS]

    def describe(n):
        return dict(node=n, rank=rank[n], credit=g.activation_use[n],
                    hits=hits[n], trials=trials[n], uses=g.use[n],
                    question=questions.get(n), literal=n in g.chunks)

    for pct in (10, 20):
        budget = max(1, int((len(g.chunks) + len(g.events)) * pct / 100))
        removed = set(g.broken_events)
        roots, causes = set(), {}
        for root in order:
            if len(removed) >= budget:
                break
            if root in removed:
                continue
            roots.add(root)
            removed.add(root)
            pending = [root]
            while pending:
                child = pending.pop()
                for n in parents.get(child, ()):
                    if n not in removed:
                        removed.add(n)
                        causes[n] = (root, child)
                        pending.append(n)
        report('trim', percent=pct, budget=budget, removed=len(removed),
               orphans=len(g.broken_events), direct=len(roots), cascade=len(causes),
               credited_cascade=sum(g.activation_use[n] > 0 for n in causes),
               cascade_credit=sum(g.activation_use[n] for n in causes),
               direct_credit=sum(g.activation_use[n] for n in roots),
               confirmed_cascade=sum(hits[n] > 0 for n in causes),
               outside_bottom_quota=sum(rank[n] > budget for n in causes),
               questions_present=len(questions),
               questions_lost=[questions[n] for n in questions if n in removed])
        for n in sorted(causes, key=lambda i: (-g.activation_use[i], -hits[i], i))[:5]:
            chain = [n]
            while chain[-1] in causes:
                chain.append(causes[chain[-1]][1])
            report('dependency', percent=pct, lost=describe(n),
                   root=describe(chain[-1]), path_to_root=chain)
    # Destroy only the disposable in-memory copy, checking the larger quota.
    with patch.object(g, 'retention_order', return_value=(order, idle)):
        if g._drop_nodes(budget, sleeping=True) != removed:
            raise RuntimeError('Preview disagrees with worker deletion set')
    report('verified', percent=pct, nodes=len(removed))


def trace(g, env, raw, entry, seed):
    env.state['current'] = entry
    env.rng.seed(seed)
    g.random.seed(seed)
    np.random.seed(seed)
    reader = worker.Reader(g, env, streaming=True, capacity_check=worker.check_capacity)
    original, select = g.memory.candidates, g.select
    counts = Counter()
    initial = g.literal.get(raw)
    report('question', entry=entry, seed=seed, length=len(raw), initial_node=initial)

    def candidates(graph, blocked, inactive, controls, before=None, **kwargs):
        scores = original(graph, blocked, inactive, controls, before, **kwargs)
        left = len(raw) - len(reader.raw)
        phase = 'reading' if left else 'end'
        counts[phase] += 1
        counts[phase+'_eligible'] += int(SUBMIT in scores)
        if left <= 3 or scores.get(SUBMIT, -1) == max(scores.values(), default=0):
            def best(nodes):
                return max(nodes, key=scores.get, default=None)

            detail = g.memory.last_decision
            rival = best(n for n in scores if n in ACTIVE_CONTROLS and n != SUBMIT)
            passive = best(n for n in scores if n not in ACTIVE_CONTROLS)
            prior = before or {}
            node = g.literal.get(raw)
            report('decision', remaining=left, step=reader.question_steps,
                   submit=detail.get(SUBMIT), eligible=SUBMIT in scores,
                   rival=CONTROLS.get(rival), rival_features=detail.get(rival),
                   passive=passive, passive_score=scores.get(passive),
                   passive_before_noise=prior.get(passive),
                   full_node=node, active=node in g._tick_active,
                   submit_link=g.rows.get((node, 1), {}).get(SUBMIT))
        return scores

    def choose(*args, **kwargs):
        chosen = select(*args, **kwargs)
        left = len(raw) - len(reader.raw)
        if left <= 3 or chosen == SUBMIT:
            report('choice', remaining=left, chosen=CONTROLS.get(chosen, 'wait'),
                   before_noise=g.before_noise)
        return chosen

    start = g.stats.copy()
    with patch.object(g.memory, 'candidates', candidates), patch.object(g, 'select', choose):
        while all(g.stats[k] == start[k] for k in ('submit_attempts', 'no_submit_misses')):
            worker.check_capacity(g, len(reader.raw)+1)
            actions = g.stats['actions']
            reader.step()
            if g.stats['actions'] != actions and g.stats['actions'] % g.sleep_every == 0:
                g.sleep()
    report('outcome', entry=entry, decisions=counts, result=reader.last_result,
           final_node=g.literal.get(raw), sleeps=g.stats['sleeps']-start['sleeps'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cascade', 'submit'])
    parser.add_argument('--snapshot', type=Path, default=worker.SAVE)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=3)
    args = parser.parse_args()
    g, env = load(args.snapshot)
    prompts = frames(env)
    report('snapshot', actions=g.stats['actions'], scale=g.saved_scale,
           node_trim=g.sleep_trim, edge_trim=g.edge_trim)
    if args.mode == 'cascade':
        cascade(g, prompts)
        return
    pool = [(raw, entry) for raw, entry in prompts.items() if entry[0] == 'submit']
    if not pool or args.count < 1 or not g.memory.half_life:
        parser.error('Need a streaming checkpoint with seen Submit questions and positive count')
    rng = Random(args.seed)
    rng.shuffle(pool)
    # Include a retained example if available. Later rounds share replay learning.
    pool.sort(key=lambda pair: pair[0] not in g.literal)
    for i, (raw, entry) in enumerate(pool[:args.count]):
        trace(g, env, raw, entry, args.seed+i)


if __name__ == '__main__':
    main()
