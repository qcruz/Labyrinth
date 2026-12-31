"""Sleep proposals use only retained graph evidence. No persistent candidate pool."""
from .potential import (_EC, _EW, _EA, _EAC, _CREATED, _USE, _TRIALS,
                        _HITS, _REALIZED, _LAG_MEAN, _LAG_M2, lag_spread,
                        MAX_LAG_OFFSET, _MERGED)


def consolidate(g, candidates):
    """Pool overlapping delay estimates. Preserve exact adjacency and event addresses."""
    for src, lag in sorted(g.rows):
        if lag <= 2:
            continue
        row = g.rows[src, lag]
        remove = []
        for dst, b in row.items():
            if (not isinstance(b, list) or len(b) <= _LAG_M2 or b[_EW] < 4
                    or not b[_LAG_M2] or (src, lag, dst) in g.pairs):
                continue
            for anchor in range(lag-1, max(1, lag-MAX_LAG_OFFSET-1), -1):
                a = g.rows.get((src, anchor), {}).get(dst)
                if (not isinstance(a, list) or len(a) <= _LAG_M2 or a[_EW] < 4
                        or not a[_LAG_M2] or (src, anchor, dst) in g.pairs):
                    continue
                g.stats['timing_compared'] += 1
                delta = b[_LAG_MEAN] - a[_LAG_MEAN]
                if (abs(delta) > min(lag_spread(a), lag_spread(b))
                        or abs(b[_LAG_MEAN]-anchor) + 2*lag_spread(b) > MAX_LAG_OFFSET):
                    continue
                x, y = a[_EW], b[_EW]
                for k in (_EAC, _REALIZED, _LAG_MEAN):
                    a[k] += (b[k]-a[k])*y/(x+y)
                a[_LAG_M2] += b[_LAG_M2] + delta*delta*x*y/(x+y)
                for k in (_EW, _EC, _USE, _TRIALS, _HITS):
                    a[k] += b[k]
                a[_EA] = max(a[_EA], b[_EA])
                a[_CREATED] = min(a[_CREATED], b[_CREATED])
                a[_MERGED:] = [True]
                remove.append(dst)
                candidates.pop((src, lag, dst), None)
                g.stats['timing_merged'] += 1
                g.links -= 1
                break
        for dst in remove:
            del row[dst]
        if not row:
            del g.rows[src, lag]


def discover(g, room):
    """Propose alternatives from a small sample of confirmed edges and active nodes."""
    if not room:
        return 0
    rng = g.random
    live = [n for n in g.last if g.use[n] and n not in g.broken_events]
    # Avoid replacing the entire sleep budget with guesses on tiny graphs.
    room = min(room, len(live)//10)
    if not room:
        return 0
    tails = [n for n in g._sources if n in g.memory.slot and
             g.memory.activation[g.memory.slot[n]] >= .1 and n in g.last
             and n not in g.broken_events]
    sources, targets = {}, {}
    for dst in rng.sample(live, min(len(live), 128)):
        keys = g.in_edges.get(dst)
        if not keys:
            continue
        for src, lag in rng.sample(sorted(keys), min(len(keys), 32)):
            edge = g.rows[src, lag][dst]
            if (src in g.broken_events or not g.use[src] or
                    not isinstance(edge, list) or edge[_EC] <= 0):
                continue
            sources.setdefault(dst, set()).add(src)
            targets.setdefault(src, set()).add(dst)
    methods = [('shared_out', 8, [sorted(v) for v in sources.values() if len(v)>1]),
               ('shared_in', 5, [sorted(v) for v in targets.values() if len(v)>1]),
               ('tail', 5, [tails] if len(tails)>1 else []), ('random', 2, [live])]
    schedule = [(method, pools) for method, count, pools in methods for _ in range(count)]
    rng.shuffle(schedule)
    made = 0
    for method, pools in schedule[:room]:
        if not pools:
            continue
        prefix = 'or_' + method
        a, b = sorted(rng.sample(rng.choice(pools), 2))
        g.stats[prefix+'_proposed'] += 1
        if (a, 0, b) in g.pairs:
            continue
        if any(sum(lag == 0 for _, lag, _ in g.by_endpoint.get(n, ())) >= 2 for n in (a,b)):
            continue
        g.promote((a, 0, b, method), 'sleep_or')
        g.stats[prefix+'_formed'] += 1
        made += 1
    return made
