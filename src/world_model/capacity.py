"""Ranked sleepstate pruning and dense reindexing at a graph maintenance boundary."""
from collections import defaultdict
from math import log1p


def validate_limit(value):
    if type(value) is not int or not (value == 0 or 1000 <= value <= 500000):
        raise ValueError("Node limit must be 0 (off) or 1,000–500,000")
    return value


def compact(wm, keep, drop_edges):
    mapping = {old: new for new, old in enumerate(sorted(keep))}
    wm.reset_memory()
    wm.pack_nodes = {mapping[i]: v for i,v in wm.pack_nodes.items() if i in mapping}
    wm.pack_links = {(mapping[a],mapping[b]): v for (a,b),v in wm.pack_links.items()
                     if a in mapping and b in mapping and (a,b) not in drop_edges and (a,b) in wm._edges}
    for name in ('_node_embedding', '_node_frequency', '_node_recency',
                 '_node_stability', '_edge_weight_ema'):
        values = getattr(wm, name)
        setattr(wm, name, [values[i] for i in mapping])
    wm.reverse_vocab = {j: wm.reverse_vocab[i] for i, j in mapping.items()}
    wm.vocab = {token: i for i, token in wm.reverse_vocab.items()}
    wm.next_id = len(mapping)
    wm._compound_tokens.intersection_update(wm.vocab)
    wm._token_sequences = defaultdict(set, {mapping[k]: v for k, v in wm._token_sequences.items()
                                           if k in mapping})
    wm._token_pos_sequences = defaultdict(set, {
        (mapping[i], pos): v for (i, pos), v in wm._token_pos_sequences.items() if i in mapping})
    wm._by_position = None
    wm._max_seq_pos = max((p for _, p in wm._token_pos_sequences), default=0)
    wm._edges = {(mapping[a], mapping[b]): e for (a, b), e in wm._edges.items()
                 if a in mapping and b in mapping and (a, b) not in drop_edges}
    wm._split_edges = {(mapping[a], mapping[b]): e for (a, b), e in wm._split_edges.items()
                       if a in mapping and b in mapping and (mapping[a], mapping[b]) in wm._edges}
    wm.split_count = sum(map(len, wm._split_edges.values()))
    wm._neighbors = defaultdict(set)
    for a, b in wm._edges:
        wm._neighbors[a].add(b)
        wm._neighbors[b].add(a)
    wm._rebuild_incremental_sums()



DEFAULT_NODES = 15_000
DEFAULT_EDGES = 1_200_000


def validate_edges(value):
    if type(value) is not int or not (value == 0 or 1000 <= value <= 20_000_000):
        raise ValueError("Edge limit must be 0 (off) or 1,000–20,000,000")
    return value


def budgets(config):
    return (validate_limit(config.get("wm_node_limit", DEFAULT_NODES)),
            validate_edges(config.get("wm_edge_limit", DEFAULT_EDGES)))


def pressure(size, limit):
    """Continuous ramp from zero at 80% occupancy to one at capacity."""
    return min(1., max(0., 5 * size / limit - 4)) if limit else 0.


def target(size, limit):
    if not limit:
        return size
    return int(min(size, limit) * (1 - .05 * pressure(size, limit)) + 1e-8)


def edge_score(e):
    support = e[4] if len(e) > 4 else e[2]
    activity = e[6] if len(e) > 6 else 0
    return log1p(max(0, e[0])) + log1p(e[2]) + e[3] + log1p(max(0, support)) + activity


def trim(wm, limit, protected=(), edge_limit=0, *, reserve=0):
    """Rank nodes and directed links independently. Keep both directions and splits together."""
    nodes = len(wm.vocab)
    wm.split_count = sum(map(len, wm._split_edges.values()))
    edges = len(wm._edges) + wm.split_count
    goal, link_goal = target(nodes, limit), target(edges, edge_limit)
    if reserve:
        # Control registration needs only the missing slots, without a sleep sweep.
        goal = min(nodes, limit - reserve)
    result = dict(node_limit=limit, edge_limit=edge_limit, capacity_nodes_removed=0,
                  capacity_edges_removed=0, node_pressure=pressure(nodes, limit),
                  edge_pressure=pressure(edges, edge_limit))
    if goal == nodes and link_goal == edges:
        return result
    locked = wm._control_tokens | set(wm._control_token_ids) | set(protected)
    fixed = {wm.vocab[t] for t in locked if t in wm.vocab}
    if limit and len(fixed) > limit - reserve:
        raise ValueError("Protected nodes exceed capacity")
    keep = set(wm.vocab.values())
    drop = set()
    best = defaultdict(float)
    scores = {}
    for key, edge in wm._edges.items():
        score = edge_score(edge)
        for alt in wm._split_edges.get(key, ()):
            score = max(score, edge_score(alt))
        score += log1p(wm.pack_links.get(key, 0))
        if link_goal < edges:
            scores[key] = score
        if goal < nodes:
            for i in key:
                best[i] = max(best[i], score)

    def utility(i):
        return (log1p(wm._node_frequency[i]) + wm._node_recency[i] +
                wm._node_stability[i] + best[i] + log1p(wm.pack_nodes.get(i, 0)), i)

    if goal < nodes:
        keep.difference_update(sorted(keep - fixed, key=utility)[:nodes-max(goal,len(fixed))])
    if link_goal < edges:
        pairs = []
        remaining = 0
        for (a,b), score in scores.items():
            if a not in keep or b not in keep:
                continue
            remaining += 1 + len(wm._split_edges.get((a,b), ()))
            if a <= b or (b,a) not in scores:
                pairs.append((max(score, scores.get((b,a), 0)), a, b))
        if remaining > link_goal:
            for _, a, b in sorted(pairs):
                for key in {(a,b), (b,a)}:
                    if key in scores:
                        drop.add(key)
                        remaining -= 1 + len(wm._split_edges.get(key, ()))
                if remaining <= link_goal:
                    break
    if len(keep) != wm.next_id or drop:
        compact(wm, keep, drop)
    result.update(capacity_nodes_removed=nodes-len(wm.vocab),
                  capacity_edges_removed=edges-len(wm._edges)-wm.split_count)
    return result
