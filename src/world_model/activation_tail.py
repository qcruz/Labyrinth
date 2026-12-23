"""Delayed edge votes with exponential persistence. Transient per reader."""
from math import isfinite, log
import numpy as np

_CONTROL_CHECK = lambda n: n < 0 or 256 <= n <= 259


class ActivationTail:
    def __init__(self, half_life):
        if not isfinite(half_life) or not 0 <= half_life <= 4096:
            raise ValueError('Activation half-life must be 0 to 4096 ticks')
        self.half_life = half_life
        self.decay = 2.0**(-1/half_life) if half_life else 0.
        self.clear()

    def clear(self):
        prev_avg = getattr(self, '_avg_map', {})
        self.slot = {}
        self.ids = []
        self.signal = np.zeros(512)
        self.activation = np.zeros(512)
        self.last = np.zeros(512)
        self.avg_signal = np.zeros(512)
        self.cs_incoming = np.zeros(512)
        self._avg_map = prev_avg  # persist across clears

    def register(self, node, last):
        idx = len(self.ids)
        if idx == len(self.signal):
            for arr in (self.signal, self.activation, self.last, self.avg_signal, self.cs_incoming):
                arr.resize(2*idx, refcheck=False)
        self.ids.append(node)
        self.slot[node] = idx
        self.last[idx] = last
        if node in self._avg_map:
            self.avg_signal[idx] = self._avg_map[node]
        return idx

    def compact(self, graph):
        ids, slot, signal, activation, avg, cs_in = (
            self.ids, self.slot, self.signal, self.activation,
            self.avg_signal, self.cs_incoming)
        self.clear()
        for node in ids:
            if node in graph.last:
                idx = self.register(node, graph.last[node])
                self.signal[idx] = signal[slot[node]]
                self.activation[idx] = activation[slot[node]]
                self.avg_signal[idx] = avg[slot[node]]
                self.cs_incoming[idx] = cs_in[slot[node]]

    def _idf_weight(self, graph, src, dst, raw_weight):
        """IDF normalization: log(1+w) / sqrt(freq_src * freq_dst)."""
        freq_a = max(graph.use.get(src, 1), 1)
        freq_b = max(graph.use.get(dst, 1), 1)
        denom = (freq_a * freq_b) ** 0.5
        return log(1.0 + raw_weight) / max(1.0, denom)

    def step(self, graph, window):
        """Edge-activation spreading with IDF normalization and 2-hop reach.

        Every edge carries an edge_activation field (ea) that is set to 1.0
        on co-occurrence and decays over time.  Edges whose ea is above a
        low threshold contribute a boosted signal proportional to ea and
        connection_strength.  Edges that fire increment their connection_strength,
        creating a self-reinforcing loop for paths that are repeatedly useful.

        Hop-2: top-K destinations from fired edges spread further through
        their lag-1 edges with 0.5 decay.
        """
        from .potential import ew, _EW, _ER, _EC, _EA

        self.signal *= self.decay
        self.activation *= self.decay
        self.cs_incoming *= self.decay

        # 1. Direct activation from current tick
        for node in graph.history[-1]:
            if node not in self.slot:
                self.register(node, graph.clock)
            idx = self.slot[node]
            self.last[idx] = graph.clock
            self.activation[idx] += 1.

        # 2. Edge-driven signal propagation
        # Adaptive firing threshold: low when graph is sparse (let edges fire
        # freely to build cs), rising with edge pressure so only strong paths
        # survive in a crowded graph.
        from .potential import _pressure_fn
        load = _pressure_fn(graph.links, graph.edge_limit)
        fire_threshold = 0.01 + 0.09 * load  # 0.01 at empty → 0.10 at capacity
        newly_activated = {}  # dst -> signal for hop-2 spreading

        for lag, prior in enumerate(reversed(graph.history), 1):
            if lag > window:
                break
            for source in prior:
                src_idx = self.slot.get(source)
                if src_idx is None:
                    continue

                row = graph.rows.get((source, lag))
                if not row:
                    continue

                total = sum(ew(e) for e in row.values())
                if total <= 0:
                    continue

                for dst, edge in row.items():
                    if dst not in self.slot:
                        if dst in graph.last:
                            self.register(dst, graph.last[dst])
                        else:
                            continue
                    dst_idx = self.slot[dst]

                    w = ew(edge)
                    idf_w = self._idf_weight(graph, source, dst, w)
                    base_signal = idf_w / (total * lag ** .5)

                    if isinstance(edge, list):
                        ea = edge[_EA]
                        cs = edge[_EC]
                        # Edge fires when its decaying activation is still live.
                        # ea is set to 1.0 on co-occurrence, decays between events.
                        if ea > fire_threshold:
                            # Boost proportional to ea and connection_strength factor.
                            # cs_factor ramps: 0.5 at cs=0 to 1.0 at cs=5+.
                            cs_factor = min(1.0, 0.5 + cs * 0.1)
                            boost = ea * cs_factor
                            self.signal[dst_idx] += base_signal * (1 + boost)
                            # Reinforce: edge successfully propagated activation
                            edge[_EC] += 1.0
                            self.cs_incoming[dst_idx] += 1.0
                            graph.stats['edges_fired'] += 1
                            # Track for hop-2 spreading
                            newly_activated[dst] = max(
                                newly_activated.get(dst, 0), boost * 0.5)
                        else:
                            self.signal[dst_idx] += base_signal
                    else:
                        self.signal[dst_idx] += base_signal

        # 3. Hop-2 spreading: activated destinations spread through their lag-1 edges
        if newly_activated:
            top_k = sorted(newly_activated, key=newly_activated.get, reverse=True)[:8]
            for src2 in top_k:
                spread_strength = newly_activated[src2]
                row2 = graph.rows.get((src2, 1))
                if not row2:
                    continue
                total2 = sum(ew(e) for e in row2.values())
                if total2 <= 0:
                    continue
                for dst2, edge2 in row2.items():
                    if dst2 not in self.slot:
                        if dst2 in graph.last:
                            self.register(dst2, graph.last[dst2])
                        else:
                            continue
                    w2 = ew(edge2)
                    self.signal[self.slot[dst2]] += spread_strength * w2 / total2

    def candidates(self, graph, blocked, inactive, controls):
        """Target score = potential + inverse recency + neighbor path score.

        potential: activation above running average (contextual relevance).
        recency:   inverse of time since last use (unused nodes score higher).
        path:      edge-weighted sum of neighbor scores via lag-1 edges.
                   Propagates target signal backward so nodes on the path
                   between context and target get boosted.
        """
        from .potential import ew

        for n in graph.focus:
            if n not in self.slot and n in graph.last:
                self.register(n, graph.last[n])
        size = len(self.ids)
        if not size:
            return {}
        raw = self.signal[:size]

        # 1. Potential: activation above running average.
        alpha = 0.01
        avg = self.avg_signal[:size]
        mask = raw > 1e-12
        cold = mask & (avg < 1e-12)
        avg[cold] = raw[cold]
        avg[mask] += alpha * (raw[mask] - avg[mask])
        for i in np.flatnonzero(mask):
            self._avg_map[self.ids[i]] = float(avg[i])
        safe_avg = np.where(avg > 1e-12, avg, 1.)
        potential = raw / safe_avg

        # 2. Inverse recency: unused nodes get a boost.
        recency = 1 - np.exp((self.last[:size] - graph.clock) / 128)

        # 3. Path score: for every node with positive forward signal,
        #    check if its lag-1 edges reach activated targets.  Nodes
        #    on the path between context and target get boosted.
        #    Uses activation (decaying trace of recent byte stream) as
        #    the target signal — no inverse index needed.
        path = np.zeros(size)
        act = self.activation[:size]
        active_idx = np.flatnonzero(act > 0.01)
        signal_idx = np.flatnonzero(raw > 1e-12)
        if len(active_idx) and len(signal_idx):
            active_map = {self.ids[i]: float(act[i]) for i in active_idx}
            # Cap to top 512 by signal strength for speed.
            if len(signal_idx) > 512:
                top = np.argpartition(raw[signal_idx], -512)[-512:]
                signal_idx = signal_idx[top]
            for sidx in signal_idx:
                src = self.ids[sidx]
                row = graph.rows.get((src, 1))
                if not row:
                    continue
                total = sum(ew(e) for e in row.values())
                if total <= 0:
                    continue
                for dst, edge in row.items():
                    if dst in active_map:
                        path[sidx] += (ew(edge) / total) * active_map[dst]

        # Combine: all three terms are additive.
        scores = potential + recency + path

        # 4. Control cs boost: controls with high accumulated connection
        #    strength get a bonus to compete with byte signal volume.
        cs_in = self.cs_incoming[:size]
        for i in np.flatnonzero(cs_in > 0):
            if _CONTROL_CHECK(self.ids[i]):
                scores[i] += log(1.0 + cs_in[i]) * 0.3

        for n, strength in graph.focus.items():
            if n in self.slot:
                i = self.slot[n]
                if strength < 0:
                    scores[i] *= max(0., 1 + strength)
                else:
                    scores[i] += strength
        for n in (*inactive, *blocked):
            if n in self.slot:
                scores[self.slot[n]] = 0.
        if scores.max() < 1e-12:
            return {}
        nonzero = np.flatnonzero(scores > 1e-12)
        return {self.ids[i]: float(scores[i]) for i in nonzero}
