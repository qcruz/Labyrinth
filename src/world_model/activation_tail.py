"""Delayed edge votes with exponential persistence. Transient per reader."""
from math import exp, isfinite, log
import numpy as np


# Relative tolerance for activation-center matching: source activation
# must be within ±(center * ACT_TOLERANCE) of the edge's learned center.
# With decay ~0.985/tick (1.5% per tick), 1% tolerance means one tick
# of decay naturally breaks the match.
ACT_TOLERANCE = 0.01


class ActivationTail:
    def __init__(self, half_life):
        self.set_half_life(half_life)
        self.clear()

    def set_half_life(self, half_life):
        if not isfinite(half_life) or not 0 <= half_life <= 4096:
            raise ValueError('Activation half-life must be 0 to 4096 ticks')
        self.half_life = half_life
        self.decay = 2.0**(-1/half_life) if half_life else 0.

    def clear(self):
        prev_avg = getattr(self, '_avg_map', {})
        prev_avg_incoming = getattr(self, '_avg_incoming_map', {})
        prev_freq_map = getattr(self, '_freq_map', {})
        self._base = None
        self.slot = {}
        self.ids = []
        self.activation = np.zeros(512)       # direct activation trace, decays
        self.forward = np.zeros(512)          # edge-count forward potential, fresh each tick
        self.signal = np.zeros(512)           # legacy: decaying edge signal (dashboard)
        self.last = np.zeros(512)             # last activation time
        self.avg_signal = np.zeros(512)       # EMA of signal (dashboard)
        self.cs_incoming = np.zeros(512)      # connection strength (dashboard/trim)
        self.avg_incoming = np.zeros(512)     # EMA of active incoming edge count
        self.fire_freq = np.zeros(512)        # EMA of activation level at fire time
        self._avg_map = prev_avg
        self._avg_incoming_map = prev_avg_incoming
        self._freq_map = prev_freq_map
        self._delayed = {}  # completion tick -> predicted literal chunks
        self._pending = {}  # dst -> [(src, lag, edge_ref)] predictions to confirm next tick

    def register(self, node, last):
        idx = len(self.ids)
        if idx == len(self.activation):
            for arr in (self.activation, self.forward, self.signal,
                        self.last, self.avg_signal, self.cs_incoming,
                        self.avg_incoming, self.fire_freq):
                arr.resize(2*idx, refcheck=False)
        self.ids.append(node)
        self.slot[node] = idx
        self.last[idx] = last
        if node in self._avg_map:
            self.avg_signal[idx] = self._avg_map[node]
        if node in self._avg_incoming_map:
            self.avg_incoming[idx] = self._avg_incoming_map[node]
        if node in self._freq_map:
            self.fire_freq[idx] = self._freq_map[node]
        return idx

    def compact(self, graph):
        ids, slot = self.ids, self.slot
        old_act, old_fwd, old_sig, old_avg, old_cs, old_ai, old_ff = (
            self.activation, self.forward, self.signal,
            self.avg_signal, self.cs_incoming, self.avg_incoming,
            self.fire_freq)
        self.clear()
        for history in (self._avg_map, self._avg_incoming_map, self._freq_map):
            for node in history.keys() - graph.last.keys():
                del history[node]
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
                self.fire_freq[idx] = old_ff[old_idx]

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
        from .potential import ew, _EAC, _EC, _HITS, _TRIALS, reliability

        self._base = None
        self.activation *= self.decay
        self.signal *= self.decay
        self.cs_incoming *= self.decay

        # Resolve forecasts only after observation. Compound literal links
        # predict a start, so wait for the full contiguous byte suffix.
        observed = set(graph._tick_active)
        due = self._delayed.pop(graph.clock, [])
        for dst, predictions in self._pending.items():
            if dst in graph.chunks and len(graph.chunks[dst]) > 1:
                end = graph.clock + len(graph.chunks[dst]) - 1
                self._delayed.setdefault(end, []).append((dst, predictions))
            else:
                due.append((dst, predictions))
        for dst, predictions in due:
            hit = graph.tail.endswith(graph.chunks[dst]) if dst in graph.chunks else dst in observed
            for src, lag, edge in predictions:
                if graph.rows.get((src, lag), {}).get(dst) is not edge:
                    continue
                if len(edge) <= _HITS:
                    edge.extend([0] * (_HITS + 1 - len(edge)))
                edge[_TRIALS] += 1
                if hit:
                    edge[_HITS] += 1
                    edge[_EC] += 1.0
                    if dst in self.slot:
                        self.cs_incoming[self.slot[dst]] += 1.0
                    graph.stats['edges_fired'] += 1
        self._pending = {}

        # 2. Direct activation from current tick — set to 1.0 (not cumulative).
        #    Update fire_freq: decaying counter of fires.  Each fire adds 1.0,
        #    counter decays by 0.99^gap (clock ticks since last fire).
        #    Frequently-fired nodes accumulate high counters.
        for node in graph._tick_active:
            if node not in self.slot:
                self.register(node, graph.clock)
            idx = self.slot[node]
            gap = max(graph.clock - self.last[idx], 1)
            self.fire_freq[idx] = self.fire_freq[idx] * (0.99 ** gap) + 1.0
            self._freq_map[node] = float(self.fire_freq[idx])
            self.last[idx] = graph.clock
            self.activation[idx] = 1.

        # Resize forward to match current size (computed fresh).
        size = len(self.ids)
        if size > len(self.forward):
            self.forward.resize(size, refcheck=False)
        self.forward[:size] = 0.

        # 3. Edge-count forward potential.
        #    For each active source, check outgoing edges (fuzzy lag ±3).
        #    An edge is "active" when the source's current activation matches
        #    the edge's learned activation_center within ±ACT_TOLERANCE.
        #    Count active edges per destination node.
        active_counts = {}   # unweighted count for historical baseline
        support = {}
        new_pending = {}     # dst -> [(src, lag, edge_ref)]

        for source, src_tick in graph._sources.items():
            # Predict tick t+1, including the source just observed at t.
            lag = graph.clock + 1 - src_tick
            if lag < 1:
                continue
            src_idx = self.slot.get(source)
            if src_idx is None:
                continue
            src_act = float(self.activation[src_idx])

            # Merge nearby lag rows for fuzzy matching (±LAG_FUZZ).
            merged = {}  # dst -> (edge, edge_lag)
            for dl in range(-3, 4):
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
                if dst in graph.broken_events:
                    continue
                if dst not in self.slot:
                    if dst in graph.last:
                        self.register(dst, graph.last[dst])
                    else:
                        continue

                # Check activation-center match.
                if isinstance(edge, list):
                    center = edge[_EAC]
                else:
                    center = 1.0
                if center < 1e-6 or abs(src_act - center) > center * ACT_TOLERANCE:
                    continue

                # Edge is active — source activation matches learned center.
                active_counts[dst] = active_counts.get(dst, 0) + 1
                weight = (reliability(edge[_HITS], edge[_TRIALS])
                          if isinstance(edge, list) and len(edge) > _HITS else 1.)
                support[dst] = support.get(dst, 0.) + weight

                # Register as pending prediction for next-tick confirmation.
                if isinstance(edge, list):
                    if dst not in new_pending:
                        new_pending[dst] = []
                    new_pending[dst].append((source, edge_lag, edge))

                # Legacy signal for dashboard.
                dst_idx = self.slot[dst]
                self.signal[dst_idx] += ew(edge) * 0.01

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
            ratio = support[dst] / max(avg, 0.1)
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

    def base_scores(self, graph, blocked, controls):
        """Score = fwd * (1 + backward) - activation + inverse_freq.

        Forward: edge-count based, [0,1]. How many incoming edges are active.
        Backward: pull from downstream unvisited nodes, [0,1].
        Activation: decaying trace, [0,1]. Penalizes recently-fired nodes.
        Inverse frequency: 1/(1+fire_freq), [0,1]. Boosts rarely-fired nodes.
          fire_freq = decaying counter of fires (each fire +1.0, decays 0.99^gap).
          Frequently-fired nodes accumulate high counters, get low inv_freq.
        """
        from .potential import ew
        if not blocked and self._base is not None:
            return self._base

        # Ensure all active controls are registered so they receive noise.
        # Use graph.last if available, else clock 0 (high recency = unexplored).
        for ctrl in controls:
            if ctrl not in self.slot:
                self.register(ctrl, graph.last.get(ctrl, 0))

        size = len(self.ids)
        if not size:
            return np.empty(0)

        act = self.activation[:size]
        fwd = self.forward[:size]

        # Backward pull: each control's outgoing edges to high-recency
        # (old, unvisited) destinations create pull. The control that gates
        # the oldest unvisited nodes gets the strongest backward signal.
        # This is the tie-breaker: when multiple controls have similar
        # forward potential, pick the one that opens unexplored territory.
        recency = 1 - np.exp((self.last[:size] - graph.clock) / 128)
        pull = np.zeros(size)

        recency_map = {}
        for i in np.flatnonzero(recency > 0.1):
            recency_map[self.ids[i]] = float(recency[i])

        # Compute backward pull for ALL registered controls, not just
        # those with forward signal. Check outgoing edges at small lags.
        # Build per-source index to avoid scanning all rows per control.
        ctrl_set = set(controls) - set(blocked)
        for (src, lag), row in graph.rows.items():
            if src not in ctrl_set or lag < 1 or src not in self.slot:
                continue
            total = sum(ew(e) for e in row.values())
            if total <= 0:
                continue
            cidx = self.slot[src]
            for dst, edge in row.items():
                r = recency_map.get(dst)
                if r is not None:
                    pull[cidx] += (ew(edge) / total) * r / lag ** .5

        # All signals normalized to [0, 1]:
        #   forward:      already [0, 1] from 1 - exp(-ratio)
        #   backward:     squashed to [0, 1]
        #   activation:   already [0, 1] (set to 1.0, decays)
        #   inverse_freq: 1/(1+fire_freq); rarely-fired nodes ≈ 1, frequent ≈ 0
        #   noise:        uniform [0.01, 1.0] — exploration, can beat any signal
        #
        # Normalize base to [0, 1] by dividing by max, preserving relative
        # differences. Clamping destroyed forward signal differentiation.
        backward_raw = pull + 0.01 * recency
        backward = 1. - np.exp(-backward_raw)
        inv_freq = 1. / (1. + self.fire_freq[:size])
        base = fwd * (1. + backward) - act + inv_freq
        base = np.clip(base, 0., None)  # floor at 0, no ceiling
        bmax = base.max()
        if bmax > 0:
            base /= bmax  # normalize to [0, 1]
        if not blocked:
            self._base = base
        return base

    def candidates(self, graph, blocked, inactive, controls, before=None):
        from .potential import BASE, STATE_NODES
        base = self.base_scores(graph, blocked, controls)
        size = len(base)
        noise = 0.01 + 0.99 * np.random.random(size)
        scores = base + noise

        for n in (*inactive, *blocked):
            if n in self.slot:
                scores[self.slot[n]] = 0.
        if scores.max() <= 0.:
            return {}
        # Keep normalization and noise draws unchanged, but only rank actions.
        above = [i for i, node in enumerate(self.ids) if node < BASE and node not in STATE_NODES and scores[i] > 0.]
        if before is not None:
            before.update((self.ids[i], float(base[i])) for i in above)
        return {self.ids[i]: float(scores[i]) for i in above}
