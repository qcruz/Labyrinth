"""Credit the strongest confirmed chain behind one external observation."""
from .novelty import DISCOUNT


def reinforce_path(graph, path, value):
    from .potential import _USE
    # Preserve a floor for familiar predictions without changing hit counts.
    mass = .25 + .75 * value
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
        if event and len(event) == 4:
            graph.stats['or_'+event[3]+'_credited'] += 1
        graph.stats['reverse_mass'] += mass
