"""Bounded, directed propagation of observation novelty. No task labels."""
from array import array
from math import exp, sqrt
import numpy as np

RECENCY_WEIGHT = .325
UNFAMILIARITY_WEIGHT = .40
UNCERTAINTY_WEIGHT = .275
LAG_TICKS = 128.
DISCOUNT = .8
HOPS = 4
SPARSE_MIN_EDGES = 65536
LOCAL_SHARE = .5
CUBIC_SHARE = .5
NORMALIZER = sum(DISCOUNT ** h for h in range(1, HOPS + 1))


def observation_value(support, length, occurrences):
    """Score an actual byte using graph evidence from before the read."""
    surprise = 1. - min(1., max(0., support))
    return (surprise + 1. / length + 1. / sqrt(1. + occurrences)) / 3.


class NoveltyPaths:
    """Compact sparse projection, rebuilt lazily on graph load and after sleep."""

    def __init__(self, graph):
        from .potential import edge_weight, _TRIALS
        self.built = graph.clock
        self.next_id = graph.next_id
        self.updated = None
        self.ids = [n for n in graph.last if n not in graph.broken_events]
        self.index = {n: i for i, n in enumerate(self.ids)}
        # Periodically refresh evidence on existing links. Topology changes
        # replace affected columns before the next projection at any size.
        self.edge_interval = min(512, 1 + graph.links // 4096)
        self.value_interval = min(16, 1 + graph.links // 65536)
        src, dst, distance = array('i'), array('i'), array('d')
        evidence, uncertain = array('d'), array('d')
        for (node, lag), row in graph.rows.items():
            if node not in self.index or lag < 1:
                continue
            for target, edge in row.items():
                if target not in self.index:
                    continue
                w = edge_weight(edge)
                trials = edge[_TRIALS] if isinstance(edge, list) and len(edge) > _TRIALS else 0
                src.append(self.index[node])
                dst.append(self.index[target])
                evidence.append(w)
                uncertain.append(w / sqrt(1. + trials))
                distance.append(exp(-lag / LAG_TICKS))
        self.src, self.dst = np.asarray(src), np.asarray(dst)
        self.evidence, self.uncertain = np.asarray(evidence), np.asarray(uncertain)
        self.distance = np.asarray(distance)
        self.changed = set()
        self.reachable = {}
        self._normalize()

    def _refresh(self, graph):
        """Replace changed projection columns from the graph's reverse index."""
        from .potential import edge_weight, _TRIALS
        for node in range(self.next_id, graph.next_id):
            if node in graph.last and node not in graph.broken_events:
                self.index[node] = len(self.ids)
                self.ids.append(node)
        self.next_id = graph.next_id
        dirty = np.zeros(len(self.ids), dtype=bool)
        src, dst = array('i'), array('i')
        evidence, uncertain, distance = array('d'), array('d'), array('d')
        for target in self.changed:
            if target not in self.index:
                continue
            j = self.index[target]
            dirty[j] = True
            for node, lag in graph.in_edges.get(target, ()):
                if node not in self.index or lag < 1:
                    continue
                edge = graph.rows[node, lag][target]
                w = edge_weight(edge)
                trials = edge[_TRIALS] if isinstance(edge, list) and len(edge) > _TRIALS else 0
                src.append(self.index[node])
                dst.append(j)
                evidence.append(w)
                uncertain.append(w / sqrt(1. + trials))
                distance.append(exp(-lag / LAG_TICKS))
        keep = ~dirty[self.dst]
        for name, fresh in (('src', src), ('dst', dst), ('evidence', evidence),
                            ('uncertain', uncertain), ('distance', distance)):
            setattr(self, name, np.concatenate((getattr(self, name)[keep], np.asarray(fresh))))
        self.changed.clear()
        self.updated = None
        self._normalize()

    def _normalize(self):
        size = len(self.ids)
        mass = np.bincount(self.src, weights=self.evidence, minlength=size)
        uncertain = np.bincount(self.src, weights=self.uncertain, minlength=size)
        self.uncertainty = np.divide(uncertain, mass, out=np.ones(size), where=mass > 0)
        share = self.evidence / mass[self.src]
        self.weight = share * self.distance
        self.cubic_weight = share * self.distance ** 3
        # Reuse a compressed adjacency for repeated sweeps on large graphs.
        # NumPy remains sufficient for smaller runs and installations without SciPy.
        self.linear = self.cubic = None
        if self.src.size >= SPARSE_MIN_EDGES:
            try:
                from scipy.sparse import csr_matrix
            except ImportError:
                return
            shape = (size, size)
            self.linear = csr_matrix((self.weight, (self.src, self.dst)), shape=shape)
            self.cubic = csr_matrix((self.cubic_weight, (self.src, self.dst)), shape=shape)
            del self.weight, self.cubic_weight

    def project(self, values, cubic=False):
        if self.linear is not None:
            return (self.cubic if cubic else self.linear) @ values
        weights = self.cubic_weight if cubic else self.weight
        return np.bincount(self.src, weights=weights * values[self.dst], minlength=len(self.ids))

    def update(self, graph):
        if self.changed:
            self._refresh(graph)
        if self.updated is not None and graph.clock - self.updated < self.value_interval:
            return
        self.updated = graph.clock
        uses = np.fromiter((graph.use[n] for n in self.ids), dtype=float)
        age = graph.clock - np.fromiter((graph.last_access(n) for n in self.ids), dtype=float)
        # A never-activated node has no recent trace, even if just promoted.
        rates = np.fromiter((graph.memory.rates[graph.memory.slot[n]]
                             if n in graph.memory.slot else graph.memory.decay
                             for n in self.ids), dtype=float)
        trace = np.where(uses > 0, rates ** np.maximum(age, 0.), 0.)
        # Internal emissions must not make their own writer look rested.
        for node in graph.impulses:
            if node in self.index:
                i = self.index[node]
                trace[i] = max(trace[i], graph.impulse_state(node)[0])
        # Recovery already applies to the candidate. Recency matters here
        # only for the destinations reached through its outgoing edges.
        direct = (UNFAMILIARITY_WEIGHT / np.sqrt(1. + uses)
                  + UNCERTAINTY_WEIGHT * self.uncertainty)
        self.local = RECENCY_WEIGHT * (1. - trace) + direct
        direct /= UNFAMILIARITY_WEIGHT + UNCERTAINTY_WEIGHT
        future = np.zeros(len(self.ids))
        for _ in range(HOPS):
            # Synchronous sweeps prevent cycles depending on iteration order.
            values = self.local + future
            mean = self.project(values)
            if CUBIC_SHARE and self.src.size:
                moment = self.project(values ** 3, cubic=True)
                # Emphasize the more novel branches of existing paths.
                cubic_share = CUBIC_SHARE + graph.novelty_reach * (1.-CUBIC_SHARE)
                mean += cubic_share * (np.cbrt(moment) - mean)
            future = DISCOUNT * mean
        reach = np.clip(future / NORMALIZER, 0., 1.)
        self.reachable = dict(zip(self.ids, reach.tolist()))
        mixed = LOCAL_SHARE * direct + (1. - LOCAL_SHARE) * reach
        mixed += graph.novelty_reach * reach * (1.-mixed)
        self.effective = dict(zip(self.ids, mixed.tolist()))


def reachable_novelty(graph):
    paths = graph.novelty_paths
    if paths is None or graph.clock - paths.built >= paths.edge_interval:
        graph.novelty_paths = paths = NoveltyPaths(graph)
    paths.update(graph)
    return paths.reachable

def retrieval_novelty(graph, node, novelty):
    """Apply current access recency only to the writer's choice of literal."""
    if not graph.use[node] and node not in graph.last_recall:
        return novelty
    age = max(0, graph.clock - graph.last_access(node))
    decay = graph.memory.decay or .88  # same fallback as induced recall
    if graph.memory.half_life and node in graph.memory.slot:
        decay = graph.memory.rates[graph.memory.slot[node]]
    return novelty * (1. - decay ** age)


def effective_novelty(graph):
    """Return the cached scoring blend, keeping reach separate for telemetry."""
    reachable_novelty(graph)
    paths = graph.novelty_paths
    # Nodes born between sparse rebuilds have no projected edges yet. Give
    # them local novelty immediately, with the same defaults as an isolated
    # node. Only visit the new ID range, never rescan the full adjacency.
    for node in range(paths.next_id, graph.next_id):
        if node in graph.broken_events or node not in graph.last:
            continue
        uses = graph.use[node]
        direct = UNFAMILIARITY_WEIGHT / sqrt(1. + uses) + UNCERTAINTY_WEIGHT
        paths.effective[node] = LOCAL_SHARE * direct / (UNFAMILIARITY_WEIGHT + UNCERTAINTY_WEIGHT)
    return paths.effective
