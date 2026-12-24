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

    def step(self, graph):
        """Edge-activation spreading with IDF normalization and 2-hop reach.

        Every edge propagates signal proportional to its weight. No gating —
        all edges contribute equally so new connections to controls build up
        naturally through co-occurrence.
        """
        from .potential import ew, _EW, _ER, _EC, _EA

        self.signal *= self.decay
        self.activation *= self.decay
        self.cs_incoming *= self.decay

        # 1. Direct activation from current tick
        for node in graph._tick_active:
            if node not in self.slot:
                self.register(node, graph.clock)
            idx = self.slot[node]
            self.last[idx] = graph.clock
            self.activation[idx] += 1.

        # 2. Edge-driven signal propagation from recent sources.
        #    Every edge propagates. Edge activation boosts signal but does
        #    not gate it — new edges contribute from the start.
        newly_activated = {}

        for source, src_tick in graph._sources.items():
            lag = graph.clock - src_tick
            if lag < 1:
                continue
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
                    # Edge activation provides a boost but never gates.
                    boost = 1.0 + ea
                    self.signal[dst_idx] += base_signal * boost
                    if ea > 0.01:
                        edge[_EC] += 1.0
                        self.cs_incoming[dst_idx] += 1.0
                        graph.stats['edges_fired'] += 1
                        newly_activated[dst] = max(
                            newly_activated.get(dst, 0), ea * 0.5)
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
        """Score = forward potential + backward pull + recency tiebreaker.

        Forward potential: signal/avg_signal — which nodes are receiving
        above-baseline activation from the current context through edges.

        Backward pull: for each candidate node, how much unexplored territory
        lies beyond it? Nodes with outgoing edges to high-recency destinations
        accumulate pull. Control tokens are natural bottlenecks — they gate
        access to entire branches of byte/compound nodes. When those branches
        haven't been visited, the control gets pulled toward activation.

        Recency tiebreaker: inverse recency breaks ties among equal-potential
        nodes, favoring those that haven't been activated recently.
        """
        from .potential import ew

        size = len(self.ids)
        if not size:
            return {}
        raw = self.signal[:size]

        # 1. Forward potential: activation above running average.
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

        # 2. Backward pull: each node's outgoing edges to high-recency
        #    destinations create a pull proportional to how unexplored
        #    those destinations are. Controls that gate large unvisited
        #    branches accumulate the strongest pull.
        recency = 1 - np.exp((self.last[:size] - graph.clock) / 128)
        pull = np.zeros(size)

        # Build a recency lookup for fast access during edge iteration.
        recency_map = {}
        for i in np.flatnonzero(recency > 0.1):
            recency_map[self.ids[i]] = float(recency[i])

        # For each node with any signal, check its outgoing edges at all
        # lags present in _sources.  High-recency destinations pull activation
        # backward to the source, weighted by edge strength and lag distance.
        signal_idx = np.flatnonzero(raw > 1e-12)
        if len(signal_idx) > 512:
            top = np.argpartition(raw[signal_idx], -512)[-512:]
            signal_idx = signal_idx[top]

        # Collect active lags from sources for multi-lag pull.
        active_lags = set()
        for src_tick in graph._sources.values():
            lag = graph.clock - src_tick
            if 1 <= lag <= 6:
                active_lags.add(lag)
        if not active_lags:
            active_lags = {1}

        for sidx in signal_idx:
            src = self.ids[sidx]
            src_pull = 0.
            for lag in active_lags:
                row = graph.rows.get((src, lag))
                if not row:
                    continue
                total = sum(ew(e) for e in row.values())
                if total <= 0:
                    continue
                for dst, edge in row.items():
                    r = recency_map.get(dst)
                    if r is not None:
                        src_pull += (ew(edge) / total) * r / lag ** .5
            pull[sidx] = src_pull

        # 3. Combine: forward potential + backward pull + recency tiebreaker.
        scores = potential + pull + 0.01 * recency

        for n in (*inactive, *blocked):
            if n in self.slot:
                scores[self.slot[n]] = 0.
        if scores.max() < 1e-12:
            return {}
        nonzero = np.flatnonzero(scores > 1e-12)
        return {self.ids[i]: float(scores[i]) for i in nonzero}
