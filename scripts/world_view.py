"""On-demand local diagnostics. Never feed a dashboard selection into model state."""
import heapq
import json
import time
from pathlib import Path

from src.utils.run_io import atomic_output

LOGS = Path(__file__).resolve().parents[1] / 'logs'
_next_sample = 0.


def request_view(token, search, folder=LOGS):
    with atomic_output(folder / 'world_watch.json') as out:
        json.dump(dict(token=token, search=search), out)
    try:
        return json.loads((folder / 'world_view.json').read_text())
    except FileNotFoundError:
        return {}


def snapshot(wm, token, search):
    act = wm._ctx_activation
    vocab = wm.vocab
    active = [[wm.reverse_vocab[i], float(v)] for i, v in
              heapq.nlargest(24, act.items(), key=lambda x: x[1]) if i in wm.reverse_vocab]
    selected = token if token is not None else (active[0][0] if active else None)
    matches = []
    if search:
        query = search.casefold()
        matches = heapq.nsmallest(24, (t for t in vocab if query in t.casefold()),
                                  key=lambda t: (t != search, len(t), t))
    graph = wm.internal_observations
    data = dict(nodes=len(vocab), edges=len(wm._edges), active=active, token=token,
                search=search, matches=matches, selected=selected,
                observations=graph.get('count', 0), signals=graph.get('nodes', {}),
                associations=graph.get('associations', {}))
    i = vocab.get(selected)
    if i is None:
        return data
    data['node'] = dict(id=i, activation=float(act.get(i, 0)), frequency=wm._node_frequency[i],
                        stability=wm._node_stability[i], recency=wm._node_recency[i])
    links = []
    for j in wm._neighbors.get(i, ()):
        if j not in wm.reverse_vocab:
            continue
        for key, direction in [((i,j),'out'), ((j,i),'in')]:
            edge = wm._edges.get(key)
            if edge is not None:
                links.append([wm.reverse_vocab[j], direction, *edge[:7]])
    data['links'] = sorted(links, key=lambda x: -x[2])
    data['returns'] = [[action, weight, total/weight] for (name,action),(weight,total)
                       in graph.get('context_edges', {}).items() if name == selected and weight > 0]
    return data


def sample(wm, env, control, predicted, value, folder=LOGS):
    global _next_sample
    now = time.monotonic()
    if now < _next_sample:
        return
    _next_sample = now + 1
    try:
        watch = folder / 'world_watch.json'
        if time.time() - watch.stat().st_mtime > 6:
            return
        request = json.loads(watch.read_text())
        data = snapshot(wm, request['token'], request['search'])
        data.update(timestamp=time.time(), epoch=env.view_epoch, control=control,
                    predicted_reward=float(predicted), value=float(value))
        with atomic_output(folder / 'world_view.json') as out:
            json.dump(data, out, allow_nan=False)
    except FileNotFoundError:
        return
    except Exception as exc:
        # A diagnostic failure must not interrupt or retry a training step.
        _next_sample = now + 30
        print(f"World view unavailable ({exc})", flush=True)
