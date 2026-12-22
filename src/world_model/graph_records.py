"""Untruncated active graph snapshots. Positive source indices denote edges."""
from functools import lru_cache
from hashlib import blake2b
from .direct_pack import fields, node, scale

WIDTH = 20


@lru_cache(maxsize=65536)
def identity(token):
    digest = blake2b(token.encode('utf8', 'surrogatepass'), digest_size=8).digest()
    return [b / 127.5 - 1 for b in digest]


def snapshot(wm):
    act = wm._ctx_activation
    ids = sorted(act, key=lambda i: (-act[i], i))
    slots = {i: (k+1)/max(48,len(ids)) for k,i in enumerate(ids)}
    rows = []
    active = set(ids)
    for i in ids:
        wm.pack_nodes[i] = wm.pack_nodes.get(i, 0) + 1
        rows.extend([-1., *node(wm,i), slots[i], scale(wm._ctx_activation_count.get(i,0)),
                     *identity(wm.reverse_vocab[i]), scale(len(ids)), 0., 0., 0.])
    links = splits = 0
    for k,a in enumerate(ids,1):
        for b in wm._neighbors.get(a,set()) & active:
            key = (a,b)
            edge = wm._edges.get(key)
            if edge is None:
                continue
            extra = wm._split_edges.get(key, ())
            splits += len(extra)
            wm.pack_links[key] = wm.pack_links.get(key,0) + 1 + len(extra)
            for branch,e in enumerate((edge,*extra)):
                links += 1
                rows.extend([k, *node(wm,b), slots[b], float(bool(branch)), *fields(e),
                             scale(e[2]), e[3], scale(e[7]) if len(e)>7 else 0.,
                             *identity(wm.reverse_vocab[b])[:4]])
    return rows or [0.]*WIDTH, slots, dict(nodes=len(ids), kept_nodes=len(ids),
        links=links, kept_links=links, splits=splits, kept_splits=splits)


def upgrade(ctx):
    """Recover only records present in a historical 472-field library snapshot."""
    nodes = ctx[8:248].reshape(48,5).tolist()
    rows = []
    for k,n in enumerate(nodes,1):
        if n[0]:
            rows.extend([-1., *n, k/48, *([0.]*13)])
    for src,dst,*attrs in ctx[248:].reshape(32,7).tolist():
        if src and dst:
            rows.extend([round(abs(src)*48), *nodes[round(dst*48)-1], dst,
                         float(src<0), *attrs, *([0.]*7)])
    return ctx.new_tensor(rows or [0.]*WIDTH)
