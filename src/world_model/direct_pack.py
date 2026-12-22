"""Fixed-width graph records for fresh models. No learned projection or band simulation."""
from heapq import nlargest
from math import log1p
import torch

MODE = "direct_v1"
NODES, LINKS, NEIGHBORS = 48, 32, 29
WIDTH = 8 + NODES * 5 + LINKS * 7
assert WIDTH == 472 == 8 + NEIGHBORS * 16


def scale(value):
    return log1p(max(0, value)) / 10


def node(wm, i):
    # Power-of-two scale preserves integer IDs in float32 for ordinary graph sizes.
    return [(i+1)/65536, wm._ctx_activation.get(i, 0), scale(wm._node_frequency[i]),
            wm._node_recency[i], wm._node_stability[i]]


def fields(edge):
    if not edge:
        return [0.] * 5
    return [scale(edge[0]), scale(edge[1]), scale(edge[4] if len(edge)>4 else edge[2]),
            edge[5] if len(edge)>5 else 0., edge[6] if len(edge)>6 else 0.]


def select_links(candidates):
    # Guarantee up to eight parallel links, filling unused slots by score.
    reserved = nlargest(8, (c for c in candidates if c[3]))
    keys = {c[1:4] for c in reserved}
    selected = sorted(reserved + nlargest(LINKS-len(reserved),
                      (c for c in candidates if c[1:4] not in keys)), reverse=True)
    return selected


def context(wm):
    act = wm._ctx_activation
    ids = nlargest(NODES, act, key=lambda i: (act[i], -i))
    slots = {i: (k+1)/NODES for k,i in enumerate(ids)}
    # Enumerate the induced subgraph once. Count overflow even for unselected endpoints.
    candidates = []
    n_edges = splits = 0
    active = set(act)
    for a in active:
        for b in wm._neighbors.get(a, set()) & active:
            edge = wm._edges.get((a,b))
            if edge is None:
                continue
            extra = wm._split_edges.get((a,b), ())
            n_edges += 1 + len(extra)
            splits += len(extra)
            if a not in slots or b not in slots:
                continue
            for branch, e in enumerate((edge, *extra)):
                score = (act[a]*act[b]) * (1+scale(e[0])) * (1+(e[6] if len(e)>6 else 0))
                candidates.append((score, -a, -b, -branch, e))
    selected = select_links(candidates)
    # Exposure counts are keyed by graph ID and remapped during compaction.
    for i in ids:
        wm.pack_nodes[i] = wm.pack_nodes.get(i, 0) + 1
    for _, a, b, _, _ in selected:
        key = (-a, -b)
        wm.pack_links[key] = wm.pack_links.get(key, 0) + 1
    kept_splits = sum(branch != 0 for _,_,_,branch,_ in selected)
    stats = dict(nodes=len(act), kept_nodes=len(slots), links=n_edges,
                 kept_links=len(selected), splits=splits, kept_splits=kept_splits)
    row = [scale(len(act)), scale(n_edges), scale(splits), len(ids)/NODES,
           len(selected)/LINKS, kept_splits/LINKS, float(len(act)>NODES), float(n_edges>LINKS)]
    for i in ids:
        row.extend(node(wm, i))
    row.extend([0.] * ((NODES-len(ids))*5))
    for _, a, b, branch, e in selected:
        # Endpoint order carries direction. A negative source slot denotes a parallel link.
        row.extend([slots[-a] * (-1 if branch else 1), slots[-b], *fields(e)])
    row.extend([0.] * (WIDTH-len(row)))
    return row, slots, stats


def candidate(wm, i, slots):
    if i < 0:
        return [0.] * WIDTH
    act = wm._ctx_activation
    neighbors = wm._neighbors.get(i, ())
    def priority(j):
        fwd, rev = wm._edges.get((i,j)), wm._edges.get((j,i))
        return (act.get(j, 0), max(fwd[0] if fwd else 0, rev[0] if rev else 0), -j)
    # Active neighbors always outrank inactive ones. Avoid scoring the entire
    # high-degree neighborhood when the positive set fills every slot.
    pool = neighbors
    if len(neighbors) > 2 * len(act) and len(act) >= NEIGHBORS:
        positive = [j for j, strength in act.items() if strength > 0 and j in neighbors]
        if len(positive) >= NEIGHBORS:
            pool = positive
    selected = nlargest(NEIGHBORS, pool, key=priority)
    row = [*node(wm,i), slots.get(i,0), scale(len(neighbors)), len(selected)/NEIGHBORS]
    for j in selected:
        row.extend(node(wm,j))
        row.append(slots.get(j,0))
        row.extend(fields(wm._edges.get((i,j))))
        row.extend(fields(wm._edges.get((j,i))))
    row.extend([0.] * (WIDTH-len(row)))
    return row


def pack(wm, options):
    if wm.input_mode == "encoded_v1":
        from .graph_records import snapshot
        row, slots, stats = snapshot(wm)
    else:
        row, slots, stats = context(wm)
    ctx = torch.tensor(row, dtype=torch.float32)
    if options is None:
        return ctx, None, stats
    names = [t[0] for t in options if t]
    ids = [wm.vocab.get(t,-1) for t in names]
    levels = torch.tensor([wm._ctx_activation.get(i,0.) for i in ids], dtype=torch.float32)
    ranks = [0.] * len(ids)
    for rank, index in enumerate(levels.argsort(descending=True).tolist()):
        ranks[index] = 1 - rank/max(1,len(ids)-1)
    rows = [candidate(wm,i,slots) + [wm._control_token_ids.get(t,0.), ranks[k]]
            for k,(i,t) in enumerate(zip(ids,names))]
    return ctx, torch.tensor(rows,dtype=torch.float32).reshape(-1, WIDTH+2), stats
