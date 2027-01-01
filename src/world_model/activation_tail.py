"""Delayed edge votes with exponential persistence. Transient per reader."""
from math import exp, isfinite, log1p, sqrt
import numpy as np
from .activation_use import reinforce_observed
from .novelty import effective_novelty, observation_value, DISCOUNT


# See docs/GRAPH_DESIGN.md for units, defaults and the learning boundary.
MATCH_SIGMA = 0.03
FORECAST_TOLERANCE = 0.01  # counted trials only, independent of soft votes
DEFAULT_EXPLORATION = .25
RECOVERY_FLOOR = .65
RECOVERY_POWER = 1.0
NOISE_MIN, NOISE_MAX = 0.01, 1.0
# Per decision, independent of how many actions are eligible.
FACTOR_CHANCE = 0.03
FACTOR_OCTAVES = 4
UNIFORM_CHANCE = 0.02
CONTROL_SPIKE_CHANCE = 0.001
MAX_SPIKE_CHANCE = 0.01
PREDICTABLE_SPIKE_BUDGET = .20  # per decision at exploration=.5 and full pressure
STREAM_JITTER_FRACTION = 0.05
INHIBITION_GAIN = .5
INHIBITION_LEAD_TICKS = 4.0
MIN_TIMING_HITS = 2
SUPPORT_RATE = .02
SUPPORT_FLOOR = .1
EDGE_USE_SHARE = .75
USE_GAIN = .35
FEATURE_NAMES = ("support", "effective_novelty", "activation", "inhibition", "expected_support", "utility", "uncertainty")


def prediction_uncertainty(votes):
    """One minus the top-two forward margin. Missing evidence means uncertainty."""
    if len(votes) < 2:
        return 1. - float(votes[0]) if len(votes) else 1.
    second, first = np.partition(votes, -2)[-2:]
    return 1. - min(1., max(0., float(first - second)))


def repetition_pressure(features, eligible, leader):
    """Share of eligible forward votes for the pre-noise leader, gated by memory."""
    support, novelty, activation, _ = features[leader, :4]
    total = sum(float(features[i, 0]) for i, _ in eligible)
    if total <= 0.:
        return 0.
    return max(0., min(1., float(support / total * activation * (1. - novelty))))


def saturated_sources(graph):
    """Yield one pressure and its live adjacency row per active source."""
    from .potential import PRIOR_TRIALS
    paths = graph.novelty_paths
    if paths is None:
        return
    for src in graph._tick_active:
        repeats = graph.use[src] - 1
        if repeats <= 0 or src in graph.broken_events:
            continue
        row = graph.rows.get((src, 1))
        if not row:
            continue
        # Familiarity can accumulate even when the next symbol varies.
        maturity = repeats / (repeats + PRIOR_TRIALS)
        saturation = 1. - paths.reachable.get(src, 1.)
        pressure = graph.activity(src) * maturity * saturation
        if pressure > 0.:
            yield min(1., pressure), row


def local_control_weights(sources, alternatives):
    """Pressure-weighted local novelty. Inspect existing edges without allocating any."""
    from .potential import ew
    total = sum(pressure for pressure, _ in sources)
    weights = []
    for node in alternatives:
        novelty = 0.
        for pressure, row in sources:
            count = ew(row[node]) if node in row else 0.
            novelty += pressure / sqrt(1. + count)
        weights.append(novelty / total)
    return weights


def timing_match(relative_error):
    return exp(-0.5 * (relative_error / MATCH_SIGMA) ** 2)


SCORE_SCALE = "activation_use_v17"
SCORING_SLIDERS = ('discovery_use', 'loop_pressure', 'novelty_reach')


def alternative_pressure(amount, support, share, discovery, uncertainty):
    """Extra expected alternative spikes per decision at unit noise scale."""
    return amount * support * share * (1.-discovery) * (1.-uncertainty)
# Independent of the four-hop prospective novelty projection.
CREDIT_WINDOW = 16
EXPLOIT_FLOOR = .25


def bound(value):
    """Map nonnegative evidence to the streaming decision scale."""
    return value / (1. + value)


def factors(features):
    """Forecast, exploration value, common gate and prior-relative positive spike."""
    support, novelty, activation, inhibition = np.clip(features[:, :4],0.,1.).T
    expected = features[:, 4] if features.shape[1] >= 5 else 0.
    spike = np.maximum(support-expected,0.) / (SUPPORT_FLOOR+support+expected)
    recovery = RECOVERY_FLOOR + (1.-RECOVERY_FLOOR)*(1.-activation)**RECOVERY_POWER
    discovery = .5*spike + .5*novelty
    if features.shape[1] >= 6:
        # A useful path can raise exploration only within remaining headroom.
        discovery += USE_GAIN * np.clip(features[:, 5], 0., 1.) * (1. - discovery)
    uncertainty = np.clip(features[:, 6], 0., 1.) if features.shape[1] >= 7 else 0.
    explore = np.sqrt(support + (1.-support)*uncertainty) * discovery
    gate = recovery * (1.-INHIBITION_GAIN*inhibition)
    # Uncertain links get a development allowance. Mature predictions
    # must lead to observed use to retain the full exploitation score.
    exploit = support
    if features.shape[1] >= 6:
        utility = np.clip(features[:, 5], 0., 1.)
        evidence = uncertainty + (1.-uncertainty)*utility
        exploit = support * (EXPLOIT_FLOOR + (1.-EXPLOIT_FLOOR)*evidence)
    return exploit, explore, gate, spike


def score_features(features, powers=None, exploration=DEFAULT_EXPLORATION):
    exploit, explore, gate, _ = factors(features)
    if powers is not None:
        exploit, explore, gate = exploit**powers[0], explore**powers[1], gate**powers[2]
    return ((1.-exploration)*exploit + exploration*explore)*gate


def sample_powers(rng, chance=FACTOR_CHANCE):
    """Log-uniform draws allow equal chances of dampening and amplifying."""
    return tuple(2. ** rng.uniform(-FACTOR_OCTAVES, FACTOR_OCTAVES)
                 if rng.random() < chance else 1. for _ in range(3))


class ActivationTail:
    def __init__(self, half_life):
        self.experiment = None
        self.set_half_life(half_life)
        self.clear()

    def set_half_life(self, half_life):
        if not isfinite(half_life) or not 0 <= half_life <= 4096:
            raise ValueError('Activation half-life must be 0 to 4096 ticks')
        self.half_life = half_life
        self.decay = 2.0**(-1/half_life) if half_life else 0.

    def support_history(self):
        saved = self._support_map.copy()
        saved.update(zip(self.ids, self.expected[:len(self.ids)].tolist()))
        return saved

    def clear(self):
        self._support_map = self.support_history() if hasattr(self, 'expected') else {}
        self._sample_tick = None
        self.wait_tick = None
        self.wait_count = 0
        self.trace = []  # strongest confirmed path into each current activation
        self.last_decision = {}
        self.content_slots = None
        self.realized = {}
        self.uncertainty = {}
        self.improvement = {}
        self.utility = {}  # transient vote-weighted evidence, never checkpointed
        self.expected = np.zeros(512)
        self.prior = np.zeros(512)
        self._credit = []
        prev_avg_incoming = getattr(self, '_avg_incoming_map', {})
        prev_freq_map = getattr(self, '_freq_map', {})
        self._base = None
        self.features = None
        self.slot = {}
        self.ids = []
        self.rates = np.full(512, self.decay)
        self.activation = np.zeros(512)       # direct activation trace, decays
        self.forward = np.zeros(512)          # weighted forward support, fresh each tick
        self.last = np.zeros(512)             # last activation time
        self.cs_incoming = np.zeros(512)      # connection strength (dashboard/trim)
        self.avg_incoming = np.zeros(512)     # EMA of active incoming edge count
        self.fire_freq = np.zeros(512)        # EMA of activation level at fire time
        self._avg_incoming_map = prev_avg_incoming
        self._freq_map = prev_freq_map
        self._delayed = {}  # completion tick -> predicted literal chunks
        self._pending = {}  # dst -> forecasts with their pre-observation source paths

    def register(self, node, last):
        idx = len(self.ids)
        if idx == len(self.activation):
            for arr in (self.rates, self.activation, self.forward, self.expected, self.prior,
                        self.last, self.cs_incoming,
                        self.avg_incoming, self.fire_freq):
                arr.resize(2*idx, refcheck=False)
        self.content_slots = None
        self.ids.append(node)
        self.trace.append(())
        self.slot[node] = idx
        self.rates[idx] = self.decay
        self.last[idx] = last
        self.expected[idx] = self.prior[idx] = self._support_map.get(node, 0.)
        if node in self._avg_incoming_map:
            self.avg_incoming[idx] = self._avg_incoming_map[node]
        if node in self._freq_map:
            self.fire_freq[idx] = self._freq_map[node]
        return idx

    def compact(self, graph):
        rates = self.rates
        ids, slot = self.ids, self.slot
        prior, tick = self.prior, self._sample_tick
        trace, realized, utility = self.trace, self.realized, self.utility
        uncertainty, improvement = self.uncertainty, self.improvement
        old_act, old_fwd, old_cs, old_ai, old_ff = (
            self.activation, self.forward,
            self.cs_incoming, self.avg_incoming,
            self.fire_freq)
        self.clear()
        self._sample_tick = tick
        self.realized = realized
        self.utility = utility
        self.uncertainty, self.improvement = uncertainty, improvement
        for history in (self._support_map, self._avg_incoming_map, self._freq_map):
            for node in history.keys() - graph.last.keys():
                del history[node]
        for node in ids:
            if node in graph.last:
                idx = self.register(node, graph.last[node])
                old_idx = slot[node]
                self.prior[idx] = prior[old_idx]
                self.trace[idx] = trace[old_idx]
                self.rates[idx] = rates[old_idx]
                self.activation[idx] = old_act[old_idx]
                self.forward[idx] = old_fwd[old_idx]
                self.cs_incoming[idx] = old_cs[old_idx]
                self.avg_incoming[idx] = old_ai[old_idx]
                self.fire_freq[idx] = old_ff[old_idx]

    def record_wait(self, tick):
        # No progress through the graph since the previous passive win.
        self.wait_count = self.wait_count + 1 if self.wait_tick == tick else 1
        self.wait_tick = tick

    def wait_factor(self, tick):
        return 1. / (1. + self.wait_count) if self.wait_tick == tick else 1.

    def discovery(self, byte, length, occurrences):
        # Strict votes exist even on unscored feeds. Recall cannot earn credit.
        forecasts = self._pending.get(byte, ())
        support = sum(p[3] for p in forecasts) / (sum(p[5] for p in forecasts) + 1.)
        return observation_value(support, length, occurrences)

    def _observe_credit(self, graph, observation):
        """One update per internal hit from the first uninterrupted external read."""
        from .potential import reinforce_observation
        keep = []
        for tick, hits, total, count in self._credit:
            age = graph.clock - tick
            if observation is not None:
                total += observation
                count += 1
            if age < CREDIT_WINDOW and (observation is not None or count == 0):
                keep.append((tick, hits, total, count))
                continue
            # Discount time to the first byte only. Equal discoveries earn
            # identical credit whether one or four bytes arrived.
            first_delay = age - count + int(observation is not None)
            value = (total / count) * DISCOUNT ** first_delay if count else 0.
            for edge in hits:
                reinforce_observation(edge, value)
            graph.stats['novelty_delayed' if count else 'novelty_expired'] += len(hits)
        self._credit = keep

    def step(self, graph, *, score_next=True, observation=None, previous=()):
        """Resolve previous trials and collect soft support for the next tick."""
        from .potential import (BASE, DEVELOPMENT_TICKS, CONTROLS, lag_spread, prediction_strength, trial_uncertainty, reinforce_observation, relative_use,
                                _EAC, _EC, _EW, _HITS, _TRIALS, _REALIZED, _USE, _MERGED)

        self._base = self.features = None
        self.activation *= self.rates
        self.cs_incoming *= self.decay

        # Resolve forecasts only after observation. Compound literal links
        # predict a start, so wait for the full contiguous byte suffix.
        self._observe_credit(graph, observation)
        credit = []
        observed = set(graph._tick_active)
        due = self._delayed.pop(graph.clock, [])
        for dst, predictions in self._pending.items():
            if dst in graph.chunks and len(graph.chunks[dst]) > 1:
                end = graph.clock + len(graph.chunks[dst]) - 1
                self._delayed.setdefault(end, []).append((dst, predictions))
            else:
                due.append((dst, predictions))
        # One observation can complete a byte and several literal predictions.
        # Count all trials but spend the use impulse only once.
        confirmed = []
        for n in observed:
            if n in self.slot:
                self.trace[self.slot[n]] = ()
        for dst, predictions in due:
            strength, chain = 0., ()
            hit = graph.tail.endswith(graph.chunks[dst]) if dst in graph.chunks else dst in observed
            for src, lag, edge, vote, prior_path, _, extended, source_activation in predictions:
                if graph.rows.get((src, lag), {}).get(dst) is not edge:
                    continue
                if len(edge) <= _HITS:
                    edge.extend([0] * (_HITS + 1 - len(edge)))
                edge[_TRIALS] += 1
                event = graph.events.get(src)
                if event and len(event) == 4:
                    prefix = 'or_'+event[3]
                    graph.stats[prefix+'_trials'] += 1
                    if hit:
                        graph.stats[prefix+'_hits'] += 1
                if extended:
                    graph.stats['tail_trials'] += 1
                    if hit:
                        graph.stats['tail_hits'] += 1
                if len(edge) > _MERGED and edge[_MERGED]:
                    graph.stats['timing_trials'] += 1
                    if hit:
                        graph.stats['timing_hits'] += 1
                if hit:
                    # Keep a compact trace for future forecasts. All live hits
                    # on this external byte compete for its single use budget.
                    payable = observation is not None and (0 <= dst < 256 or dst in graph.chunks)
                    if vote > strength or (payable and vote > 0.):
                        route = ((src,lag,dst,edge),) + prior_path[:CREDIT_WINDOW-1]
                        if vote > strength:
                            strength, chain = vote, route
                        if payable:
                            confirmed.append((vote * source_activation, route))
                    edge[_HITS] += 1
                    edge[_EC] += 1.0
                    if observation is None:
                        credit.append(edge)
                    else:
                        reinforce_observation(edge, observation)
                        graph.stats['novelty_direct'] += 1
                    if dst in self.slot:
                        self.cs_incoming[self.slot[dst]] += 1.0
                    graph.stats['edges_fired'] += 1
            if chain and dst in observed:
                self.trace[self.slot[dst]] = chain
        if observation is not None:
            reinforce_observed(graph, previous, graph._tick_active[0], confirmed,
                               observation, CREDIT_WINDOW)
        self._pending = {}

        if credit:
            self._credit.append((graph.clock, credit, 0., 0))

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
            # Developing compounds get a diminishing extension while their
            # recurrence interval is unknown. Do not change base impulse timing.
            count = graph.use[node]
            credit = graph.activation_use[node]
            factor = 1.
            if count > 1 and credit > 0 and self.half_life:
                interval = (graph.clock - graph.created.get(node, 0)) / count
                rarity = max(0., (interval-self.half_life)/(interval+self.half_life))
                factor += 3. * rarity * credit/(1.+credit)
            if node >= BASE and self.half_life:
                age = graph.clock - graph.created[node]
                grace = max(0., 1. - age / DEVELOPMENT_TICKS) / max(1, count)
                factor = max(factor, 1. + grace)
            self.rates[idx] = self.decay ** (1./factor)
            graph.stats['tail_activations'] += 1
            if factor > 1.:
                graph.stats['tail_extended'] += 1

        # Resize forward to match current size (computed fresh).
        size = len(self.ids)
        if size > len(self.forward):
            self.forward.resize(size, refcheck=False)
        self.forward[:size] = 0.

        experiment = self.experiment
        if experiment is not None:
            experiment.begin(graph)
        # Nearby lags share one vote per source and destination.
        active_counts = {}   # unweighted count for historical baseline
        support = {}
        counts, realized, used = {}, {}, {}
        self.uncertainty = {}
        self.improvement = {}
        baselines = {}
        def strength_for(dst, edge):
            if dst not in baselines:
                baselines[dst] = graph.chance_rate(dst)
            return prediction_strength(edge)

        def pool(dst, vote, edge, match):
            if match <= 1e-10:
                return
            support[dst] = support.get(dst, 0.) + vote
            counts[dst] = counts.get(dst,0.) + match
            self.uncertainty[dst] = self.uncertainty.get(dst,0.) + match*trial_uncertainty(edge)
            if len(edge)>_REALIZED:
                realized[dst] = realized.get(dst,0.) + vote * edge[_REALIZED]
            if len(edge) > _USE and edge[_USE]:
                local_use = relative_use(edge[_USE], edge[_EW])
                if graph.discovery_use:
                    confirmed = relative_use(edge[_USE], edge[_HITS]) * edge[_REALIZED]
                    local_use += graph.discovery_use * (confirmed - local_use)
                used[dst] = used.get(dst, 0.) + vote * local_use
        new_pending = {}

        # graph_run.load upgrades legacy scalar edges to rich lists.
        slots, broken = self.slot, graph.broken_events
        for source, src_tick in graph._sources.items():
            # Predict tick t+1, including the source just observed at t.
            lag = graph.clock + 1 - src_tick
            if lag < 1:
                continue
            src_idx = self.slot.get(source)
            if src_idx is None:
                continue
            src_act = float(self.activation[src_idx])
            rate = float(self.rates[src_idx])
            extended = lag > 1 and rate > self.decay

            for dst, (edge_lag, edge) in graph.timed_edges(source, lag).items():
                if dst in broken:
                    continue
                if dst not in slots:
                    if dst not in graph.last:
                        continue
                    self.register(dst, graph.last[dst])
                center = edge[_EAC]
                if center < 1e-6:
                    continue
                # Account for the activation variation expected from the
                # measured delay spread, including during strict confirmation.
                tolerance = 1. - rate ** (2*lag_spread(edge))
                error = max(0., abs(src_act-center)/center - tolerance)
                # An uninterrupted feed overwrites soft votes on the next
                # tick. Still open and resolve every strict forecast below.
                if not score_next and error > FORECAST_TOLERANCE:
                    continue
                match = timing_match(error) * (1. - graph.attenuation.get(source, 0.))
                precision = strength_for(dst, edge)
                vote = match * precision
                if score_next:
                    pool(dst,vote,edge,match)
                    if experiment is not None and vote > 1e-10:
                        experiment.vote(dst, edge, error, vote, precision)
                # Weak tails influence ranking without turning every nearby
                # tick into an additional measured miss for this edge.
                if error > FORECAST_TOLERANCE:
                    continue
                active_counts[dst] = active_counts.get(dst, 0) + 1

                # Register as pending prediction for next-tick confirmation.
                if isinstance(edge, list):
                    if dst not in new_pending:
                        new_pending[dst] = []
                    new_pending[dst].append((source, edge_lag, edge, vote, self.trace[src_idx], match, extended, src_act))

        self._pending = new_pending

        # A recall can vote at the learned lag but never opens a forecast,
        # supplies a target, creates an edge or refreshes lifetime counters.
        if score_next:
            for source, (strength, tick) in graph.induced.items():
                strength *= 1. - graph.attenuation.get(source, 0.)
                lag = graph.clock + 1 - tick
                for dst, (_, edge) in graph.timed_edges(source, lag).items():
                    if dst not in graph.last or dst in broken:
                        continue
                    if dst not in slots:
                        self.register(dst, graph.last[dst])
                    precision = strength_for(dst, edge)
                    vote = strength * precision
                    pool(dst,vote,edge,strength)
                    if experiment is not None:
                        experiment.vote(dst, edge, 0., vote, precision)
        self.realized = {n:v/support[n] for n,v in realized.items()}
        self.utility = {}
        for dst, value in support.items():
            mass_sum = counts[dst]
            self.forward[self.slot[dst]] = value / (mass_sum+1.)
            self.uncertainty[dst] /= mass_sum+1.
            # Gain includes the optimistic first observation. Actual hits
            # and trials remain separate from this policy estimate.
            baseline = baselines[dst]
            self.improvement[dst] = (value/mass_sum-baseline) / max(1e-12,1.-baseline)
            # The destination's own outgoing credit transfers across contexts.
            mass = graph.activation_use.get(dst, 0.)
            if mass or dst in used:
                local = used.get(dst, 0.) / value
                shared = relative_use(mass, graph.use.get(dst, 0))
                local_share = EDGE_USE_SHARE + graph.discovery_use * (1.-EDGE_USE_SHARE)
                self.utility[dst] = (local_share*local + (1.-local_share)*shared)**.5

        # Historical count stays available for older checkpoints and diagnostics.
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

    def temporal_inhibition(self, graph, control):
        """One vote per active source, across all surviving lags to a control."""
        from .potential import _EW, _EAC, _HITS, edge_weight, lag_center, lag_spread

        totals = {}
        future = {}
        due = set()
        for src, lag in graph.in_edges.get(control, ()):
            tick = graph._sources.get(src)
            if tick is None or src in graph.broken_events or src not in self.slot:
                continue
            edge = graph.rows.get((src, lag), {}).get(control)
            if edge is None:
                continue
            totals[src] = totals.get(src, 0.) + edge[_EW]
            # A source observed now predicts the next tick at lag one.
            distance = graph.clock + 1 - tick
            lead = lag_center(edge, lag) - distance
            center = edge[_EAC]
            if center < 1e-6:
                continue
            activation = float(self.activation[self.slot[src]])
            error = (activation - center) / center
            tolerance = 1. - self.rates[self.slot[src]] ** (2*lag_spread(edge))
            if graph.lag_matches(edge, lag, distance) and abs(error) <= FORECAST_TOLERANCE + tolerance:
                # A current prediction takes precedence over a later one.
                due.add(src)
                continue
            if (lead <= 0 or error <= FORECAST_TOLERANCE or
                    len(edge) <= _HITS or edge[_HITS] < MIN_TIMING_HITS):
                continue
            # Only a majority lag can contribute. Retain the strongest
            # candidate and include all other lags in its denominator.
            if src not in future or edge[_EW] > future[src][0][_EW]:
                future[src] = edge, lead, error, activation

        inhibition = squares = 0.
        for src, (edge, lead, error, activation) in future.items():
            if src in due:
                continue
            consistency = 2. * edge[_EW] / totals[src] - 1.
            if consistency <= 0.:
                continue
            early = 1. - exp(-lead / INHIBITION_LEAD_TICKS)
            vote = (bound(edge_weight(edge)) * consistency * activation *
                           early * (1. - timing_match(error)))
            inhibition += vote
            squares += vote * vote
        return squares / inhibition if inhibition else 0.

    def base_scores(self, graph, blocked, controls):
        """Build pre-decision features. Row indices follow self.ids for this tick."""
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

        # Exactly one update per scored tick. Scoring, threshold evaluation
        # and factor redraws all see the same prior, including after sleep.
        update_mean = self._sample_tick != graph.clock
        if update_mean:
            self._sample_tick = graph.clock
            self.prior[:size] = self.expected[:size]

        support = self.forward[:size]
        # All live nodes share the same feature. Selection still gates
        # actions to controls and writing to literals.
        mixed = effective_novelty(graph)
        novelty = np.fromiter((mixed.get(n, 0.) for n in self.ids), float, count=size)
        for node, value in self.realized.items():
            if node in self.slot:
                j = self.slot[node]
                novelty[j] += (1.-novelty[j]) * value
        inhibition = np.zeros(size)
        for control in controls:
            idx = self.slot[control]
            if support[idx] > 0.:
                inhibition[idx] = self.temporal_inhibition(graph, control)
        utility = np.zeros(size)
        for node, value in self.utility.items():
            if node in self.slot:
                utility[self.slot[node]] = value
        uncertainty = np.zeros(size)
        for node, value in self.uncertainty.items():
            if node in self.slot:
                uncertainty[self.slot[node]] = value
        features = np.column_stack((support, novelty, self.activation[:size], inhibition,
                                    self.prior[:size], utility, uncertainty))
        for node in graph.induced.keys() | graph.attenuation.keys():
            if node in self.slot:
                features[self.slot[node], 2] = graph.activity(node)
        for node, modulation in graph.focus.items():
            if node in self.slot:
                j = self.slot[node]
                value = features[j, 0]
                features[j, 0] = value + modulation * (1. - value if modulation > 0 and value else value)
        for control in controls:
            idx = self.slot[control]
            trace, load = graph.impulse_state(control)
            features[idx, 2] = max(trace, features[idx, 2])
            # A single use already has recovery. Accumulated repeats also
            # inhibit support, including during deterministic EOF selection.
            features[idx, 3] += (1.-features[idx, 3]) * bound(max(0., load - 1.))
        np.clip(features, 0., 1., out=features)
        base = score_features(features, exploration=graph.exploration)
        if update_mean:
            self.expected[:size] += SUPPORT_RATE * (support - self.expected[:size])
        if self.experiment is not None:
            base = self.experiment.apply(graph, features, base)
        if not blocked:
            self.features = features
            self._base = base
        return base

    def _content_slots(self, graph):
        return np.array([i for i,n in enumerate(self.ids)
                    if 0 <= n < 256 or n in graph.chunks or
                    (n in graph.events and n not in graph.broken_events)], dtype=np.intp)

    def candidates(self, graph, blocked, inactive, controls, before=None, *, thresholds=None, include_content=False):
        base = self.base_scores(graph, (), controls)
        excluded = set(inactive).union(blocked)
        eligible = [(self.slot[n], n) for n in sorted(controls) if n not in excluded]
        # Sparse impulses can supply initial evidence. Ordinary jitter cannot.
        unblocked = eligible
        # With no remaining input and no supported control, bootstrap a first action.
        supported = [(i,n) for i,n in eligible if self.experiment is not None or self.forward[i] > 0.]
        if supported or include_content:
            eligible = supported
        if self.features is not None:
            rows = self.features[[i for i,_ in unblocked]]
            exploit, explore, gate, spike = factors(rows)
            self.last_decision = {
                n: dict(prediction=float(self.forward[i]), prior=float(rows[k,4]),
                        baseline=graph.chance_rate(n), uncertainty=float(rows[k,6]),
                        improvement=self.improvement.get(n),
                        spike=float(spike[k]), novelty=float(rows[k,1]), utility=float(rows[k,5]),
                        current=float(rows[k,2]), inhibition=float(rows[k,3]),
                        focused=float(rows[k,0]), exploit=float(exploit[k]), explore=float(explore[k]),
                        gate=float(gate[k]), score=float(base[i]))
                for k,(i,n) in enumerate(unblocked)}
        # Keep the deterministic ranking. Only executable candidates set
        # the scale, so a strong compound cannot wash out action differences.
        peak = max((base[i] for i, _ in eligible), default=0.)
        scale = max(1., float(peak))
        # One experiment across all candidates. Preserve the original peak
        # so changing a factor does not accidentally turn off ordinary noise.
        explored = base
        noise_scale = 2.*graph.exploration
        if self.experiment is None and graph.exploration > 0 and eligible:
            powers = sample_powers(graph.random, FACTOR_CHANCE * noise_scale)
            if powers != (1., 1., 1.):
                indices = [i for i, _ in eligible]
                trial = score_features(self.features[indices], powers, graph.exploration)
                high = float(trial.max())
                if high > 0:
                    explored = base.copy()
                    explored[indices] = trial / high * peak
        # In a stream, noise affects whether time advances to the next
        # byte. Large positive offsets on every check can suppress all waits.
        noise = np.random.random(len(eligible)) if noise_scale else np.zeros(len(eligible))
        scores = {}
        for (i, node), draw in zip(eligible, noise):
            value = float(base[i])
            if before is not None:
                before[node] = value
            if thresholds is None and graph.exploration > 0:
                offset = scale * (NOISE_MIN + (NOISE_MAX - NOISE_MIN) * float(draw))
            elif graph.exploration > 0:
                offset = (2. * float(draw) - 1.) * STREAM_JITTER_FRACTION * thresholds[node]
            else:
                offset = 0.
            scores[node] = float(explored[i]) + noise_scale * offset

        # A control with no history needs a route into the graph even if
        # the leading control always scores 1. No task or buffer information.
        available = [n for n in controls if n in scores]
        if thresholds is None and available and graph.exploration > 0:
            candidate = graph.random.choice(sorted(available))
            scores[candidate] += scale * graph.random.random() * 2. * graph.exploration
        if thresholds is not None and graph.exploration > 0 and unblocked:
            leader, top = max(unblocked, key=lambda pair: base[pair[0]])
            pressure = repetition_pressure(self.features, eligible, leader) if peak > 0 else 0.
            extra = (MAX_SPIKE_CHANCE - CONTROL_SPIKE_CHANCE) * pressure ** 2
            # A recurring leader can dominate even after its own trace has
            # decayed. Competing controls share a bounded extra spike budget.
            if graph.loop_pressure and peak > 0. and len(unblocked) > 1:
                total = sum(float(self.forward[i]) for i,_ in unblocked)
                budget = alternative_pressure(graph.loop_pressure, float(self.forward[leader]),
                    float(self.forward[leader])/total if total else 0.,
                    self.realized.get(top, 0.), self.uncertainty.get(top, 1.))
                extra += budget / (len(unblocked)-1)
                graph.stats['alternative_budget'] += budget
                self.last_decision[top]['alternative_budget'] = budget
            graph.stats['pressure_checks'] += 1
            graph.stats['pressure_sum'] += pressure
            amplitude = None
            for i, node in unblocked:
                draw = graph.random.random() / noise_scale
                if draw >= CONTROL_SPIKE_CHANCE + (extra if node != top else 0.):
                    continue
                if amplitude is None:
                    # Measure ambiguity before novelty, inhibition or noise.
                    # Include passive votes whenever the reader permits idle decisions.
                    votes = self.forward[[j for j,_ in unblocked]]
                    if include_content:
                        if self.content_slots is None:
                            self.content_slots = self._content_slots(graph)
                        votes = np.concatenate((votes, self.forward[self.content_slots]))
                    uncertainty = prediction_uncertainty(votes)
                    amplitude = graph.exploration * (1. + uncertainty)
                if draw >= CONTROL_SPIKE_CHANCE:
                    graph.stats['adaptive_spikes'] += 1
                if node not in scores and before is not None:
                    before[node] = 0.
                scores[node] = scores.get(node, 0.) + amplitude * graph.random.uniform(1., 2.)
                graph.stats['control_spikes'] += 1
        elif thresholds is None and eligible and graph.exploration > 0 and graph.random.random() < UNIFORM_CHANCE * noise_scale:
            node = graph.random.choice(eligible)[1]
            scores[node] = max(scores.values()) + scale
        # Only the strongest passive node can win. Use the same policy scale
        # as controls, before normalizing the entire field for control spikes.
        if include_content:
            if self.content_slots is None:
                self.content_slots = self._content_slots(graph)
            if self.content_slots.size:
                j = self.content_slots[np.argmax(base[self.content_slots])]
                node = self.ids[j]
                # Discount only the passive bid. Forecasts and learned weights
                # stay intact, and a new activation restores the entire bid.
                factor = self.wait_factor(graph.clock)
                scores[node] = float(base[j]) * factor
                if factor < 1.:
                    graph.stats['passive_retries'] += 1
                if before is not None:
                    before[node] = scores[node]
        # Independent of control support, input boundaries and task labels.
        # Compare against the actual field after all ordinary exploration.
        if thresholds is not None and noise_scale > 0 and unblocked:
            # Overlapping patterns share a single draw. Only compute control
            # weights if that draw succeeds. No history outside the graph.
            sources = list(saturated_sources(graph))
            pressure = max((p for p, _ in sources), default=0.)
            graph.stats['predictable_checks'] += 1
            graph.stats['predictable_pressure_sum'] += pressure
            chance = PREDICTABLE_SPIKE_BUDGET * noise_scale * pressure
            if include_content and chance and self.wait_tick != graph.clock:
                # Reserve more uninterrupted reading for predictable continuations.
                # A stale forecast cannot suppress exploration after a wait.
                continuation = max((float(self.forward[self.slot[b]]) for b in range(256)
                                    if b in self.slot), default=0.)
                reduction = chance * min(1., max(0., continuation))
                graph.stats['spike_probability_withheld'] += reduction
                chance -= reduction
            if chance > 0. and graph.random.random() < chance:
                previous = max(0., max(scores.values(), default=0.))
                alternatives = [n for _, n in unblocked
                                if previous == 0. or scores.get(n, 0.) < previous]
                if alternatives:
                    weights = local_control_weights(sources, alternatives)
                    node = graph.random.choices(alternatives, weights=weights, k=1)[0]
                    if all(node not in row for _, row in sources):
                        graph.stats['local_unseen_spikes'] += 1
                    graph.stats['local_weighted_spikes'] += int(min(weights) < max(weights))
                    pulse = graph.exploration * (1. + pressure) * graph.random.uniform(1., 2.)
                    if node not in scores and before is not None:
                        before[node] = 0.
                    scores[node] = scores.get(node, 0.) + pulse
                    graph.stats['control_spikes'] += 1
                    graph.stats['predictable_spikes'] += 1
                    if scores[node] > previous:
                        graph.stats['predictable_wins'] += 1
        # Keep the exploration winner without flattening all spikes to a tie.
        peak = max(1., max(scores.values(), default=0.))
        result = {node:max(0., value)/peak for node,value in scores.items()}
        for node, detail in self.last_decision.items():
            detail['explored'] = result.get(node, 0.)
            detail['threshold'] = thresholds[node] if thresholds is not None else None
        return result
