"""Bounded typed subgraph. Observation IDs cannot be actions or answer tokens."""
from math import floor, isfinite

LEVELS = ('very_low','low','neutral','high','very_high')
SCALES = dict(reward=3.5, predicted_reward=3.5, error=4., value=1.,
              value_change=.5, confidence_change=.5, novelty=1., confidence=1.,
              future_return=4., realized_rate=1., value_error=1.)


def interpolate(signal, raw):
    if not isfinite(raw):
        raise ValueError("Nonfinite observation")
    position = min(4., max(0., 2 + 2 * raw/SCALES[signal]))
    if signal in ('confidence','novelty'):
        position = min(4., max(0., 4 * raw))
    low = floor(position)
    return {f"«{signal}_{LEVELS[i]}»": 1-abs(position-i)
            for i in (low,low+1) if i<5 and abs(position-i)<1}


def connect(graph, event, **signals):
    for signal, value in signals.items():
        weights = interpolate(signal,value)
        event['signals'][signal] = value
        event['edges'].update(weights)
        for node, strength in weights.items():
            graph['nodes'][node] = graph['nodes'].get(node,0.) + strength
            links = graph['associations'].setdefault(event['action'],{})
            links[node] = links.get(node,0.) + strength


def consolidate(graph, event):
    """Bind activated world tokens and actions to experienced returns, never forecasts."""
    links = graph.setdefault("context_edges", {})
    for token, strength in event["activation"]:
        if not token or strength <= 0:
            continue
        key = (token, event["action"])
        weight, total = links.pop(key, (0., 0.))
        links[key] = (weight + strength,
                      total + strength * event["signals"]["future_return"])
        if len(links) > 8192:
            links.pop(next(iter(links)))


def recall(graph, activation, action):
    links = graph.get("context_edges", {})
    total = weight = 0.
    for token, strength in activation:
        if strength > 0:
            support, value = links.get((token, action), (0., 0.))
            total += strength * value
            weight += strength * support
    return total / (1. + weight)


def record(wm, prompt, trace):
    graph = wm.internal_observations
    if not graph:
        graph.update(nodes={}, associations={}, events={}, pending=[], count=0)
    events = graph['events']
    total = sum(x['reward'] for x in trace)
    ids = []
    for i, x in enumerate(trace):
        graph['count'] += 1
        idx = graph['count']
        ids.append(idx)
        event = dict(action=x['action'], prompt=prompt, activation=x['activation'],
                     previous=idx-1 if i else None, signals={}, edges={})
        events[idx] = event
        prev = trace[max(0,i-1)]
        connect(graph,event,reward=x['reward'], predicted_reward=x['prediction'],
                error=x['reward']-x['prediction'], value=x['value'],
                value_change=x['value']-prev['value'], future_return=total,
                confidence=x['confidence'], confidence_change=x['confidence']-prev['confidence'],
                novelty=x['novelty'])
        consolidate(graph,event)
        total -= x['reward']
        queue = graph['pending']
        queue.append(idx)
        if len(queue)==256:
            rewards = [events[j]['signals']['reward'] for j in queue]
            rate = (sum(rewards[:64])/64+sum(rewards)/256)/2
            old = events[queue.pop(0)]
            connect(graph,old,realized_rate=rate,value_error=rate-old['signals']['value'])
        if len(events)>2048:
            events.pop(idx-2048)
            events[idx-2047]["previous"] = None
    return ids
