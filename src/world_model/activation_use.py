"""Share one external observation between prediction and discovery."""
from heapq import heappop, heappush

from .novelty import DISCOUNT

DEPENDENCY_SHARE = .5


def _credit_dependencies(graph, node, mass):
    """Share confirmed use with learned operands, without creating new hits."""
    # Parents always have larger IDs. Combine convergent paths before
    # visiting a shared constituent, including in very deep control chains.
    pending = [-node]
    amounts = {node: mass}
    while pending:
        current = -heappop(pending)
        amount = amounts.pop(current)
        if current != node:
            graph.activation_use[current] += amount
            graph.stats['dependency_mass'] += amount
            graph.stats['dependency_credits'] += 1
        event = graph.events.get(current)
        if event is None or current in graph.broken_events:
            continue
        children = {i for i in event[:3:2] if i < current and
                    (i in graph.chunks or i in graph.events)}
        if not children:
            continue
        share = amount * DEPENDENCY_SHARE / len(children)
        if not share:
            continue
        for child in children:
            if child not in amounts:
                heappush(pending, -child)
            amounts[child] = amounts.get(child, 0.) + share


def discovery_paths(graph, previous, byte, window):
    """Find the direct transition and all newly observed adjacent sequences.

    Follow actual adjacent event operands back in time. A byte suffix is a
    leaf. Ignore proposed associations, recalls and unobserved long-lag links.
    """
    from .potential import _CREATED, CONTROLS
    direct = ()
    compounds = []
    for src in previous:
        edge = graph.rows.get((src, 1), {}).get(byte)
        if not edge:
            continue
        chain = [(src, 1, byte, edge)]
        current = src
        fresh = edge[_CREATED] == graph.clock
        while current in graph.events and len(chain) < window:
            left, lag, right = graph.events[current][:3]
            if lag != 1 or current in graph.broken_events:
                break
            link = graph.rows.get((left, 1), {}).get(right)
            tick = graph.clock - len(chain)
            if not link or link[_CREATED] > tick:
                break
            fresh |= link[_CREATED] == tick
            chain.append((left, 1, right, link))
            current = left
        if src == previous[0]:
            direct = tuple(chain)
        elif fresh and (len(chain) > 1 or src in graph.chunks):
            compounds.append(tuple(chain))
    # Recover the primitive transitions from the very same observed event.
    # For ((question, isolate), submit) this includes isolate -> submit.
    # This representative only reconstructs the one primitive history.
    # It does not decide which compound routes receive credit.
    specific = max(compounds, key=len, default=())
    if direct and len(specific) > 1:
        raw = list(direct)
        for depth, (left, _, right, _) in enumerate(specific[1:], 1):
            if right != raw[-1][0]:
                break
            if left in graph.events:
                left = graph.events[left][2]
            elif left in graph.chunks:
                left = graph.chunks[left][-1]
            if not (left in CONTROLS or 0 <= left < 256):
                break
            edge = graph.rows.get((left, 1), {}).get(right)
            if not edge or edge[_CREATED] > graph.clock - depth:
                break
            raw.append((left, 1, right, edge))
        direct = tuple(raw)
    if not any(edge[_CREATED] == graph.clock - delay
               for delay, (_, _, _, edge) in enumerate(direct)):
        direct = ()
    return ([direct] if direct else []) + compounds


def use_budget(value):
    return .05 + .95 * value * value


def reinforce_observed(graph, previous, byte, confirmed, value, window):
    """Split one observation across distinct live predictions and discoveries.

    A first edge can qualify through both mechanisms. Keep its measured
    vote and use the observed adjacent route when it supplies more history.
    """
    from .potential import BASE, _CREATED, _REALIZED, prediction_strength, reinforce_observation
    routes = {}
    for weight, path in confirmed:
        key = id(path[0][3])
        if weight > 0 and (key not in routes or weight > routes[key][0]):
            routes[key] = (weight, path, True)

    fresh = discovery_paths(graph, previous, byte, window)
    paid = set()
    for path in fresh:
        first = path[0][3]
        key = id(first)
        if key not in routes:
            # Observed adjacency has unit timing and activation match.
            routes[key] = (prediction_strength(first), path, False)
        elif len(path) > len(routes[key][1]):
            weight, _, measured = routes[key]
            routes[key] = (weight, path, measured)
        for delay, (_, _, _, edge) in enumerate(path):
            if edge[_CREATED] == graph.clock - delay and id(edge) not in paid:
                paid.add(id(edge))
                if len(edge) < _REALIZED:
                    edge.extend([0] * (_REALIZED - len(edge)))
                reinforce_observation(edge, value * DISCOUNT ** delay)
    if fresh:
        graph.stats['discovery_impulses'] += 1
        graph.stats['discovery_paths'] += len(fresh)
    if not routes:
        return

    # Nested suffixes share a family budget. Adding more equal-strength
    # compounds cannot crowd out the primitive route by sheer multiplicity.
    totals = [0., 0.]
    peaks = [0., 0.]
    for weight, path, _ in routes.values():
        group = int(path[0][0] >= BASE)
        totals[group] += weight
        peaks[group] = max(peaks[group], weight)
    budget = use_budget(value)
    for weight, path, measured in routes.values():
        group = int(path[0][0] >= BASE)
        share = (peaks[group] / sum(peaks)) * (weight / totals[group])
        if not measured:
            # A fresh-only path earns no guaranteed floor. Apply the
            # novelty square once, even for a newly reconstructed path.
            graph.stats['discovery_credit_mass'] += share * value**2 * DISCOUNT
            graph.stats['discovery_credit_withheld'] += share * (budget - value**2) * DISCOUNT
            share *= value**2 / budget
        reinforce_path(graph, path, value, share=share)
    graph.stats['use_impulses'] += 1
    graph.stats['use_routes'] += len(routes)


def reinforce_path(graph, path, value, *, share=1.):
    from .potential import _USE
    # Preserve a floor for familiar predictions without changing hit counts.
    mass = share * use_budget(value)
    for src, lag, dst, edge in path:
        # A deleted link breaks the chain. A replacement cannot inherit it.
        if graph.rows.get((src,lag),{}).get(dst) is not edge:
            break
        mass *= DISCOUNT
        if len(edge) <= _USE:
            edge.extend([0.] * (_USE+1-len(edge)))
        edge[_USE] += mass
        graph.activation_use[src] += mass
        event = graph.events.get(src)
        if event:
            _credit_dependencies(graph, src, mass)
        if event and len(event) == 4:
            graph.stats['or_'+event[3]+'_credited'] += 1
        graph.stats['reverse_mass'] += mass
