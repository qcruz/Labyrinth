"""Delayed edge votes with exponential persistence. Transient per reader."""
from math import exp, isfinite, log
import numpy as np

_CONTROL_CHECK = lambda n: n < 0 or 256 <= n <= 259

# Tolerance for activation-center matching: source activation must be
# within ±ACT_TOLERANCE of the edge's learned activation_center to count.
ACT_TOLERANCE = 0.15


class ActivationTail:
    def __init__(self, half_life):
        if not isfinite(half_life) or not 0 <= half_life <= 4096:
            raise ValueError('Activation half-life must be 0 to 4096 ticks')
        self.half_life = half_life
        self.decay = 2.0**(-1/half_life) if half_life else 0.
        self.clear()

    def clear(self):
        prev_avg = getattr(self, '_avg_map', {})
        prev_avg_incoming = getattr(self, '_avg_incoming_map', {})
        self.slot = {}
        self.ids = []
        self.activation = np.zeros(512)       # direct activation trace, decays
        self.forward = np.zeros(512)          # edge-count forward potential, fresh each tick
        self.signal = np.zeros(512)           # legacy: decaying edge signal (dashboard)
        self.last = np.zeros(512)             # last activation time
        self.avg_signal = np.zeros(512)       # EMA of signal (dashboard)
        self.cs_incoming = np.zeros(512)      # connection strength (dashboard/trim)
        self.avg_incoming = np.zeros(512)     # EMA of active incoming edge count
        self._avg_map = prev_avg
        self._avg_incoming_map = prev_avg_incoming
        self._pending = {}  # dst -> [(src, lag, edge_ref)] predictions to confirm next tick

    def register(self, node, last):
        idx = len(self.ids)
        if idx == len(self.activation):
            for arr in (self.activation, self.forward, self.signal,
                        self.last, self.avg_signal, self.cs_incoming,
                        self.avg_incoming):
                arr.resize(2*idx, refcheck=False)
        self.ids.append(node)
        self.slot[node] = idx
        self.last[idx] = last
        if node in self._avg_map:
            self.avg_signal[idx] = self._avg_map[node]
        if node in self._avg_incoming_map:
            self.avg_incoming[idx] = self._avg_incoming_map[node]
        return idx

    def compact(self, graph):
        ids, slot = self.ids, self.slot
        old_act, old_fwd, old_sig, old_avg, old_cs, old_ai = (
            self.activation, self.forward, self.signal,
            self.avg_signal, self.cs_incoming, self.avg_incoming)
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
                self.avg_incoming[idx] = old_ai[old_idx]

    def step(self, graph):
        """Edge-count forward potential model.

        1. Confirm predictions: nodes that activated this tick get their
           pending edges reinforced (cs boost).
        2. Activation: direct activation from current tick, decays.
        3. Forward potential: count active incoming edges per destination.
           An edge is "active" when the source's current activation level
           is within ±tolerance of the edge's learned activation_center.
           forward = 1 - exp(-active_count / avg_active_count)
        """
        from .potential import ew, _EW, _EAC, _EC, _EA

        self.activation *= self.decay
        self.signal *= self.decay
        self.cs_incoming *= self.decay

        # 1. Confirm predictions from last tick.
        #    Nodes that actually activated get their predicting edges reinforced.
        activated_this_tick = set(graph._tick_active)
        for dst, predictions in self._pending.items():
            if dst in activated_this_tick:
                for src, lag, edge in predictions:
                    if isinstance(edge, list):
                        edge[_EC] += 1.0
                        if dst in self.slot:
                            self.cs_incoming[self.slot[dst]] += 1.0
                        graph.stats['edges_fired'] += 1
        self._pending = {}

        # 2. Direct activation from current tick.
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

        # 3. Edge-count forward potential.
        #    For each active source, check its outgoing edges (fuzzy lag ±1).
        #    An edge is "active" when source activation is within ±tolerance
        #    of the edge's activation_center. Count active edges per destination.
        active_counts = {}   # dst -> count of active incoming edges
        new_pending = {}     # dst -> [(src, lag, edge_ref)]

        for source, src_tick in graph._sources.items():
            lag = graph.clock - src_tick
            if lag < 1:
                continue
            src_idx = self.slot.get(source)
            if src_idx is None:
                continue
            src_act = float(self.activation[src_idx])

            # Merge adjacent lag rows for fuzzy matching.
            merged = {}  # dst -> (edge, edge_lag)
            for dl in (-1, 0, 1):
                check_lag = lag + dl
                if check_lag < 1:
                    continue
                row = graph.rows.get((source, check_lag))
                if not row:
                    continue
                for dst, edge in row.items():
                    w = ew(edge)
                    prev = merged.get(dst)
                    if prev is None or w > ew(prev[0]):
                        merged[dst] = (edge, check_lag)
            if not merged:
                continue

            for dst, (edge, edge_lag) in merged.items():
                if dst not in self.slot:
                    if dst in graph.last:
                        self.register(dst, graph.last[dst])
                    else:
                        continue

                # Check activation-center match.
                if isinstance(edge, list):
                    center = edge[_EAC]
                else:
                    center = 1.0  # legacy edge, treat as always-active

                if abs(src_act - center) <= ACT_TOLERANCE:
                    # This edge is active — source activation matches learned center.
                    active_counts[dst] = active_counts.get(dst, 0) + 1

                    # Register as pending prediction for next-tick confirmation.
                    if isinstance(edge, list):
                        if dst not in new_pending:
                            new_pending[dst] = []
                        new_pending[dst].append((source, edge_lag, edge))

                    # Legacy signal for dashboard.
                    dst_idx = self.slot[dst]
                    w = ew(edge)
                    self.signal[dst_idx] += w * 0.01  # small signal for dashboard tracking

        self._pending = new_pending

        # Compute forward potential from active edge counts.
        # forward = 1 - exp(-active_count / avg_active_count)
        alpha = 0.02  # EMA rate for avg_incoming
        for dst, count in active_counts.items():
            idx = self.slot[dst]
            avg = float(self.avg_incoming[idx])
            if avg < 0.1:
                # Cold start: set avg to current count.
                self.avg_incoming[idx] = max(count, 0.5)
                avg = max(count, 0.5)
            else:
                self.avg_incoming[idx] += alpha * (count - avg)
                avg = float(self.avg_incoming[idx])
            self._avg_incoming_map[dst] = float(self.avg_incoming[idx])
            ratio = count / max(avg, 0.1)
            self.forward[idx] = 1.0 - exp(-ratio)

        # Update legacy avg_signal for dashboard reporting.
        sig_alpha = 0.01
        size = len(self.ids)
        sig = self.signal[:size]
        avg = self.avg_signal[:size]
        mask = sig > 1e-12
        cold = mask & (avg < 1e-12)
        avg[cold] = sig[cold]
        avg[mask] += sig_alpha * (sig[mask] - avg[mask])
        for i in np.flatnonzero(mask):
            self._avg_map[self.ids[i]] = float(avg[i])

    def candidates(self, graph, blocked, inactive, controls):
        """Score = (1 + activation) * (1 + forward) * (1 + backward).

        Activation: decaying trace of direct activation. Nodes that were
        recently active have residual activation.

        Forward potential: edge-count based. How many incoming edges are
        active (source activation matches edge's learned center) vs the
        node's average. High ratio = high confidence this node is next.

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
