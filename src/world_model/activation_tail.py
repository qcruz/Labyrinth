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
        self.activation = np.zeros(512)   # direct activation trace, decays
        self.forward = np.zeros(512)      # multi-hop chain forward potential, fresh each tick
        self.signal = np.zeros(512)       # legacy: decaying edge signal (dashboard)
        self.last = np.zeros(512)         # last activation time
        self.avg_signal = np.zeros(512)   # EMA of signal (dashboard)
        self.cs_incoming = np.zeros(512)  # connection strength (dashboard/trim)
        self._avg_map = prev_avg

    def register(self, node, last):
        idx = len(self.ids)
        if idx == len(self.activation):
            for arr in (self.activation, self.forward, self.signal,
                        self.last, self.avg_signal, self.cs_incoming):
                arr.resize(2*idx, refcheck=False)
        self.ids.append(node)
        self.slot[node] = idx
        self.last[idx] = last
        if node in self._avg_map:
            self.avg_signal[idx] = self._avg_map[node]
        return idx

    def compact(self, graph):
        ids, slot = self.ids, self.slot
        old_act, old_fwd, old_sig, old_avg, old_cs = (
            self.activation, self.forward, self.signal,
            self.avg_signal, self.cs_incoming)
        self.clear()
        for node in ids:
            if node in graph.last:
                idx = self.register(node, graph.last[node])
                old_idx = slot[node]
                self.activation[idx] = old_act[old_idx]
                self.forward[idx] = old_fwd[old_idx]
                self.signal[idx] = old_sig[old_idx]
                self.avg_signal[idx] = old_avg[old_idx]
                self.cs_incoming[idx] = old_cs[old_idx]

    def _idf_weight(self, graph, src, dst, raw_weight):
        """IDF normalization: log(1+w) / sqrt(freq_src * freq_dst)."""
        freq_a = max(graph.use.get(src, 1), 1)
        freq_b = max(graph.use.get(dst, 1), 1)
        denom = (freq_a * freq_b) ** 0.5
        return log(1.0 + raw_weight) / max(1.0, denom)

    def step(self, graph):
        """Three-signal activation model.

        1. Activation: direct activation from current tick, decays.
        2. Forward potential: multi-hop chain propagation through edges at
           correct lags. Longer confirming chains = higher confidence.
           Computed fresh each tick (not decaying).
        3. Signal: legacy decaying edge signal for dashboard reporting.
        """
        from .potential import ew, _EW, _ER, _EC, _EA

        self.activation *= self.decay
        self.signal *= self.decay
        self.cs_incoming *= self.decay

        size = len(self.ids)

        # 1. Direct activation from current tick
        for node in graph._tick_active:
            if node not in self.slot:
                self.register(node, graph.clock)
            idx = self.slot[node]
            self.last[idx] = graph.clock
            self.activation[idx] += 1.

        # Resize forward to match current size (computed fresh).
        size = len(self.ids)
        if size > len(self.forward):
            self.forward.resize(size, refcheck=False)
        self.forward[:size] = 0.

        # 2. Forward potential: hop-1 from active sources through edges.
        #    Check lag-1, lag, and lag+1 to tolerate small timing shifts
        #    across boundary resets. Merged rows use the strongest edge
        #    per destination.
        hop_frontier = {}  # dst -> chain_strength

        for source, src_tick in graph._sources.items():
            lag = graph.clock - src_tick
            if lag < 1:
                continue
            src_idx = self.slot.get(source)
            if src_idx is None:
                continue

            # Merge adjacent lag rows for fuzzy matching.
            merged = {}
            for dl in (-1, 0, 1):
                check_lag = lag + dl
                if check_lag < 1:
                    continue
                row = graph.rows.get((source, check_lag))
                if not row:
                    continue
                for dst, edge in row.items():
                    w = ew(edge)
                    if dst not in merged or w > ew(merged[dst]):
                        merged[dst] = edge
            if not merged:
                continue

            total = sum(ew(e) for e in merged.values())
            if total <= 0:
                continue

            # Source's own activation scales its contribution.
            src_act = float(self.activation[src_idx])
            src_strength = max(src_act, 0.1)  # minimum so edges still propagate

            for dst, edge in merged.items():
                if dst not in self.slot:
                    if dst in graph.last:
                        self.register(dst, graph.last[dst])
                    else:
                        continue
                dst_idx = self.slot[dst]

                w = ew(edge)
                idf_w = self._idf_weight(graph, source, dst, w)
                contribution = src_strength * idf_w / (total * lag ** .5)

                if isinstance(edge, list):
                    ea = edge[_EA]
                    contribution *= (1.0 + ea)
                    if ea > 0.01:
                        edge[_EC] += 1.0
                        self.cs_incoming[dst_idx] += 1.0
                        graph.stats['edges_fired'] += 1

                self.forward[dst_idx] += contribution
                # Legacy signal for dashboard
                self.signal[dst_idx] += contribution

                if contribution > 0.001:
                    hop_frontier[dst] = max(
                        hop_frontier.get(dst, 0), contribution)

        # 3. Multi-hop chain propagation (hops 2-4).
        #    Each further hop uses lag-1 edges from the frontier,
        #    extending the prediction chain. Longer chains increase
        #    forward potential multiplicatively.
        for depth in range(3):
            if not hop_frontier:
                break
            # Top-K by chain strength, decreasing budget per hop.
            budget = 16 >> depth  # 16, 8, 4
            top = sorted(hop_frontier, key=hop_frontier.get, reverse=True)[:budget]
            next_frontier = {}

            for src2 in top:
                strength = hop_frontier[src2]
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
                    contribution = strength * w2 / total2
                    self.forward[self.slot[dst2]] += contribution
                    self.signal[self.slot[dst2]] += contribution
                    if contribution > 0.001:
                        next_frontier[dst2] = max(
                            next_frontier.get(dst2, 0), contribution)

            hop_frontier = next_frontier

        # Update legacy avg_signal for dashboard reporting.
        alpha = 0.01
        size = len(self.ids)
        sig = self.signal[:size]
        avg = self.avg_signal[:size]
        mask = sig > 1e-12
        cold = mask & (avg < 1e-12)
        avg[cold] = sig[cold]
        avg[mask] += alpha * (sig[mask] - avg[mask])
        for i in np.flatnonzero(mask):
            self._avg_map[self.ids[i]] = float(avg[i])

    def candidates(self, graph, blocked, inactive, controls):
        """Score = (1 + activation) * (1 + forward) * (1 + backward).

        Activation: decaying trace of direct activation. Nodes that were
        recently active have residual activation.

        Forward potential: chain-based prediction from step(). Multi-hop
        edge chains at correct lags predict which node comes next.

        Backward potential: pull from downstream nodes that haven't been
        visited. Control tokens are bottlenecks — they gate access to
        branches of byte/compound nodes. When those branches go unvisited,
        their growing recency pulls backward through edges, converging on
        the gating control.
        """
        from .potential import ew

        size = len(self.ids)
        if not size:
            return {}

        act = self.activation[:size]
        fwd = self.forward[:size]

        # Backward pull: each node's outgoing edges to high-recency
        # destinations create a pull. Controls that gate large unvisited
        # branches accumulate the strongest pull.
        recency = 1 - np.exp((self.last[:size] - graph.clock) / 128)
        pull = np.zeros(size)

        recency_map = {}
        for i in np.flatnonzero(recency > 0.1):
            recency_map[self.ids[i]] = float(recency[i])

        # Nodes with forward signal check outgoing edges at active lags.
        fwd_idx = np.flatnonzero(fwd > 1e-6)
        if len(fwd_idx) > 512:
            top = np.argpartition(fwd[fwd_idx], -512)[-512:]
            fwd_idx = fwd_idx[top]

        active_lags = set()
        for src_tick in graph._sources.values():
            lag = graph.clock - src_tick
            if 1 <= lag <= 6:
                active_lags.add(lag)
        if not active_lags:
            active_lags = {1}

        for sidx in fwd_idx:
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

        # Multiplicative scoring: a node needs signal from all three
        # channels to score high. Controls win when they were recently
        # active (activation), the current chain predicts them (forward),
        # and they gate unexplored territory (backward pull + recency).
        backward = pull + 0.01 * recency
        scores = (1. + act) * (1. + fwd) * (1. + backward)

        for n in (*inactive, *blocked):
            if n in self.slot:
                scores[self.slot[n]] = 0.
        if scores.max() <= 1.:
            return {}
        above = np.flatnonzero(scores > 1.)
        return {self.ids[i]: float(scores[i]) for i in above}
