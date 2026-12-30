"""Graph-only learner. One clock tick per byte, control or internal event."""
from collections import Counter, defaultdict
from heapq import nsmallest
import numpy as np
from math import exp, log, log1p, sqrt
from random import Random
from .activation_tail import ActivationTail, DEFAULT_EXPLORATION

SCAN, SUBMIT, CLEAR, ERASE = range(256, 260)
# Negative IDs keep all existing checkpoint IDs stable, including chunk 260.
WRITE_TOP, WRITE_SEQUENCE, WRITE_TEXT, APPEND_TEXT = -1, -2, -3, -4
CONTROLS = {WRITE_TOP: 'writeTop', WRITE_SEQUENCE: 'writeSequence',
            WRITE_TEXT: 'writeText', APPEND_TEXT: 'appendText', SCAN: 'scan', SUBMIT: 'submit', CLEAR: 'clear', ERASE: 'backspace'}
# Append only. Negative IDs never overlap saved literal or association IDs.
DECOMPOSE, WRITE_BYTE, FIRST_BYTE, LAST_BYTE, ISOLATE = range(-5, -10, -1)
EXTRA = (
    'decompose', 'writeByte', 'firstByte', 'lastByte', 'isolate',
    'joinText', 'joinTop', 'prependText', 'upperText', 'lowerText',
    'capitalizeText', 'space', 'lineBreak', 'rewind', 'readActivation',
    'readFiltered', 'writePivot', 'query_rank', 'recallSuffix', 'suppressContext',
    'query_forward', 'query_backward', 'query_direct', 'query_compare',
    'query_sequence', 'query_edge', 'rephrase', 'absorb', 'absorbWeak',
    'optionState', 'suppress', 'dampen', 'gate', 'contrast', 'refine',
    'probe', 'converge', 'bridge', 'cluster', 'sortByEdge', 'consensus',
    'histogram', 'equilibrate', 'spread', 'focusSpan',
    'frontHalf', 'backHalf',
    'selectRandom', 'promoteRandom',
    'moveLeft', 'moveRight', 'storeByte', 'incrementByte',
)
CONTROLS.update({-i: name for i, name in enumerate(EXTRA, 5)})
# Append-only registry. Preserve historical IDs for dormant saved edges.
_LEGACY_GROUPS = {
    'Stage': ('stageActive', 'stagePotential', 'stageCompound', 'stageActiveCompound',
              'stageRandom', 'stageNovel', 'stageOldest', 'stageConnected', 'stagePrevious'),
    'Activation': ('boostActive', 'boostRandom', 'boostOldest', 'boostStaged',
                   'boostPotential', 'suppressActive', 'suppressStaged', 'dampen', 'sharpen'),
    'Recall': ('scan', 'shiftOlder', 'shiftNewer', 'narrowBand', 'widenBand'),
    'Links': ('spreadForward', 'spreadBackward', 'spread', 'converge',
              'decompose', 'compose', 'isolate'),
    'Potential': ('boostPeak', 'boostWeak', 'flatten', 'pulseWave', 'shiftPhase', 'cycleWave'),
    'Tape': ('moveLeft', 'moveRight', 'storeByte', 'incrementByte'),
    'Output': ('firstByte', 'lastByte', 'clearStage', 'appendText', 'backspace', 'clear', 'submit'),
}
CONTROL_ID = {v:k for k,v in CONTROLS.items()}
# Allocate historical IDs before adding direct writers. Never reinterpret saved edges.
CONTROL_GROUPS = {
    'Write': tuple('append'+name[5:] for name in _LEGACY_GROUPS['Stage']),
    'Activation': tuple(name.replace('Staged','Output') for name in _LEGACY_GROUPS['Activation']),
    'Recall': ('scan','scanOlder','scanNewer'),
    'Links': _LEGACY_GROUPS['Links'],
    'Potential': ('boostPeak','boostWeak','flatten','pulseWave','pulsePairs'),
    'Output': ('keepFirst','keepLast','backspace','clear','submit'),
}
for group in (*_LEGACY_GROUPS.values(), *CONTROL_GROUPS.values()):
    for name in group:
        if name not in CONTROL_ID:
            node = min(CONTROLS) - 1
            CONTROLS[node] = name
            CONTROL_ID[name] = node
CONTROL_ID['clearText'] = CLEAR
ACTIVE_CONTROLS = tuple(CONTROL_ID[name] for group in CONTROL_GROUPS.values() for name in group)
INACTIVE_CONTROLS = frozenset(CONTROLS).difference(ACTIVE_CONTROLS)
WRITERS = frozenset(CONTROL_ID[name] for name in CONTROL_GROUPS['Write'])
# Stable, non-executable observation IDs outside the control registry.
BUFFER_EMPTY, BUFFER_NONEMPTY, STAGED_EMPTY, STAGED_NONEMPTY = range(-1004, -1000)
STATE_NODES = {BUFFER_EMPTY: 'bufferEmpty', BUFFER_NONEMPTY: 'bufferNonempty',
               STAGED_EMPTY: 'stagedEmpty', STAGED_NONEMPTY: 'stagedNonempty'}
BASE = 260
WINDOW = 6
WIDTH = 32
MAX_EVENTS_PER_TICK = 8
FORM_THRESHOLD = 4  # co-occurrences before compound node forms

# Rich edge fields: [weight, activation_center, connection_strength, edge_activation, created_tick]
_EW = 0  # weight (accumulated co-occurrence count)
_EAC = 1  # activation_center (source activation level when edge formed/reinforced)
_EC = 2  # connection_strength (confirmed prediction count)
_EA = 3  # edge_activation (current firing level, decays at node activation rate)


_CREATED = 4
# Optional fields allocated only when a prediction is resolved. Historical
# confirmations predate tracking and cannot supply a denominator.
_TRIALS, _HITS, _REALIZED, _USE = 5, 6, 7, 8
REALIZED_RATE = .2


def reinforce_observation(edge, value):
    if len(edge) == _REALIZED:
        edge.append(0.)
    edge[_REALIZED] += REALIZED_RATE * (value - edge[_REALIZED])


def edge_weight(edge):
    """Smoothed precision times logarithmic evidence. Unknown history is neutral."""
    if not isinstance(edge, list) or len(edge) <= _HITS:
        return 0.5
    hits = edge[_HITS]
    return (hits + 1.) / (edge[_TRIALS] + 2.) * (1. + log1p(hits))


RETENTION_SMOOTHING = 128  # graph ticks, including observations and controls
LEGACY_AGE = 2048  # estimated exposure for checkpoints without creation times


def prediction_precision(edge):
    if len(edge) <= _HITS:
        return .5
    return (edge[_HITS]+1.) / (edge[_TRIALS]+2.)


def usage_rate(mass, age):
    # A smoothed rate with a soft knee at one credit per 32 ticks.
    scaled = mass * 32.
    return scaled / (scaled + RETENTION_SMOOTHING + max(0, age))


def relative_use(mass, opportunities):
    # Saturate repeated credit, without penalizing a rarely available route for age.
    return mass / (1. + opportunities + mass)


def retention(use, observations, hits, trials, age):
    # No evidence of reliability until a forecast is actually confirmed.
    return (.50 * relative_use(use, observations) + .30 * hits / (trials + 2.)
            + .20 * usage_rate(observations, age))


def sleep_priority(score, age):
    """Temporary retention credit measured in graph ticks, independent of sleep count."""
    development = .05 * 2. ** (-max(0, age) / 8000.)
    return score + (1. - score) * development


def edge_usefulness(edge, lag, clock):
    """Shared ranking for incoming capacity and outgoing sleep trimming."""
    if not isinstance(edge, list):
        return .2 * usage_rate(edge, clock) / sqrt(lag)
    use = edge[_USE] if len(edge) > _USE else 0.
    hits, trials = (edge[_HITS],edge[_TRIALS]) if len(edge)>_HITS else (0.,0.)
    age = clock - (edge[_CREATED] if len(edge)>_CREATED else 0)
    return retention(use,edge[_EW]+edge[_EC],hits,trials,age) / sqrt(lag)


def formation_priority(edge, lag, clock):
    age = clock-edge[_CREATED]
    use = relative_use(edge[_USE],edge[_EW]) if len(edge)>_USE else 0.
    return usage_rate(edge[_EW], age) * prediction_precision(edge) * (1.+use) / (1.+lag)


def ew(edge):
    """Extract weight from an edge value (list or legacy int)."""
    return edge[_EW] if isinstance(edge, list) else float(edge)


class PotentialGraph:
    def __init__(self, limit=46000, edge_limit=1200000, edge_cap=2048,
                 exploration=DEFAULT_EXPLORATION, spontaneous=.15, seed=None, half_life=16,
                 form_threshold=FORM_THRESHOLD, sleep_trim=1.0, control_cap=None):
        # Accept legacy edge_limit and spontaneous keywords from older snapshots.
        self.limit, self.edge_cap = limit, edge_cap
        self.control_cap = control_cap
        self.max_edges = edge_cap  # per-node incoming edge cap, adjustable
        self.exploration = min(1.,max(0.,exploration))
        self.form_threshold = form_threshold
        self.sleep_trim = sleep_trim
        self.random = Random(seed)
        self.memory = ActivationTail(half_life)
        # Internal writes cannot age their own actuator. Keep the ordinary
        # graph clock for edge timing and literal recognition.
        self.impulse_clock = 0
        self.impulses = {}
        self.clock = self.links = 0
        self.next_id = BASE
        self.last = dict.fromkeys(range(BASE), 0)
        self.last.update(dict.fromkeys(CONTROLS, 0))
        self.created = dict.fromkeys(self.last, 0)
        self.use = Counter()
        self.activation_use = Counter()
        self.rows = defaultdict(dict)  # (source, lag) -> {dest: [w, center, cs, ea, created]}
        self.in_count = Counter()     # dest -> total incoming edge count
        self.in_edges = defaultdict(set)  # dest -> {(source, lag), ...} reverse index
        self.before_noise = None
        self.selected_rank = None
        self.focus = {}
        self.induced = {}
        self.attenuation = {}
        self._sources = {}   # node -> clock tick of last activation
        self._tick_active = []  # nodes activated this tick
        self.chunks = {}  # id -> literal bytes
        self.events = {}  # id -> (source, distance, destination)
        self.stats = Counter()
        # Per-action [observations, mean, sum of squared deviations].
        # Separate from transient activation. Shared by both environments.
        self.threshold_history = {}
        self.born = {}
        self.tail = b''
        self.previous_input = None
        self.avg_potential = {}  # EMA of raw potential per node
        # Diagnostics only. Never use provenance in selection or edge weights.
        self.read_pairs = set()
        self.index()

    def index(self):
        self.novelty_paths = None
        self.literal = {raw: i for i, raw in self.chunks.items()}
        self.pairs = {key: i for i, key in self.events.items()}
        self.by_endpoint = defaultdict(list)
        self.broken_events = set()
        # IDs increase at creation. Each constituent predates its parent.
        for event in sorted(self.events):
            self._index_event(event)

    def _index_event(self, event):
        src, lag, dst = self.events[event]
        if any(n not in self.last or n in self.broken_events for n in (src, dst)):
            self.broken_events.add(event)
            return
        self.by_endpoint[dst].append((src, lag, event))

    def _match_events(self, endpoints):
        """Recognize directed patterns. Never dispatch or replay their parts."""
        found = []
        seen = set(endpoints)
        frontier = list(seen)
        while frontier and len(found) < MAX_EVENTS_PER_TICK:
            matches = []
            for dst in frontier:
                # Learned chunk lags refer to the beginning of the sequence.
                end = self.clock - (len(self.chunks[dst])-1 if dst in self.chunks else 0)
                for src, lag, node in self.by_endpoint.get(dst, ()):
                    if node not in seen and self._sources.get(src) == end - lag:
                        matches.append((lag, node))
                        seen.add(node)
            frontier = [n for _, n in sorted(matches)[:MAX_EVENTS_PER_TICK-len(found)]]
            found.extend(frontier)
        return found

    def _source_horizon(self):
        """Max lookback ticks: where activation decays below 0.1% of peak."""
        d = self.memory.decay
        if d > 0 and d < 1:
            return max(1, int(log(0.001) / log(d)))
        return 1

    def boundary(self):
        self.impulses.clear()
        self.memory.clear()
        self.focus = {}
        self.induced = {}
        self.attenuation = {}
        self._sources.clear()
        self._tick_active = []
        self.tail = b''
        self.previous_input = None

    def label(self, i):
        if i in STATE_NODES:
            return '<' + STATE_NODES[i] + '>'
        if i in CONTROLS:
            return '<' + CONTROLS[i] + '>'
        if i in self.events:
            return 'event ' + str(self.events[i])
        if i not in self.last:
            return f'retired #{i}'
        return repr(bytes([i]) if 0 <= i < 256 else self.chunks[i])

    @staticmethod
    def lag_window(lag):
        # Short transitions remain distinct on both sides of the boundary.
        if lag <= 3:
            return (lag,)
        return range(max(4, lag - 3), lag + 4)

    def connect(self, source, distance, dest):
        """Single observation outside a batched activation."""
        self._observe_edge(source, distance, dest)
        self.trim_incoming(dest)
        self.novelty_paths = None
        self.memory._base = self.memory.features = None

    def _observe_edge(self, source, distance, dest):
        if distance < 1:
            raise ValueError("Edges require a positive lag")
        # Get source activation level for the activation_center field.
        src_act = self.memory.decay ** (distance - 1)
        if self.memory.half_life and source in self.memory.slot:
            src_act = float(self.memory.activation[self.memory.slot[source]])

        # Use the same temporal resolution for formation and prediction.
        existing_row = None
        existing_lag = None
        for check_lag in self.lag_window(distance):
            row = self.rows.get((source, check_lag))
            if row and dest in row:
                existing_row = row
                existing_lag = check_lag
                break

        if existing_row is not None:
            # Reinforce existing edge.
            edge = existing_row[dest]
            edge[_EW] += 1.0
            alpha = 0.1
            edge[_EAC] += alpha * (max(src_act, 0.01) - edge[_EAC])
            edge[_EA] = 1.0
            # Used pathways get another opportunity when a vacancy opens.
            if edge[_EW] == self.form_threshold or (len(edge)>_USE and edge[_USE]>0
                    and edge[_EW]>self.form_threshold and edge[_EW] % self.form_threshold == 0):
                self._try_form(source, existing_lag, dest)
        else:
            row = self.rows[source, distance]
            row[dest] = [1.0, max(src_act, 0.01), 0.0, 1.0, self.clock]
            self.links += 1
            self.in_count[dest] += 1
            self.in_edges[dest].add((source, distance))
            self.stats['edge_candidates'] += 1
            existing_lag = distance
        return existing_lag

    def trim_incoming(self, dest):
        """Rank all observations for this destination after reinforcement."""
        limit = self.control_cap if self.control_cap and dest in ACTIVE_CONTROLS else self.max_edges
        if not limit:
            return
        incoming = self.in_edges.get(dest, ())
        if self.in_count[dest] != len(incoming):
            incoming = self._repair_incoming(dest)
        if len(incoming) <= limit:
            return
        try:
            discard = self._rank_discard(dest, incoming, len(incoming) - limit)
        except KeyError as exc:
            # Ranking is read-only. Retry once, before removing any real edges.
            if exc.args != (dest,):
                raise
            incoming = self._repair_incoming(dest)
            if len(incoming) <= limit:
                return
            discard = self._rank_discard(dest, incoming, len(incoming) - limit)
        excess = len(discard)
        rejected = 0
        for key in discard:
            row = self.rows[key]
            edge = row.pop(dest)
            if len(edge) > _CREATED and edge[_CREATED] == self.clock:
                rejected += 1
            if not row:
                del self.rows[key]
            incoming.remove(key)
            self.read_pairs.discard((*key, dest))
        self.links -= excess
        self.in_count[dest] = len(incoming)
        self.stats['edge_rejected'] += rejected
        self.stats['edge_displaced'] += excess - rejected

    def _repair_incoming(self, dest):
        """Reconstruct a damaged reverse bucket from authoritative forward rows."""
        live = {key for key, row in self.rows.items() if dest in row}
        for key in self.in_edges.get(dest, set()) - live:
            self.read_pairs.discard((*key, dest))
        self.in_edges[dest] = live
        self.in_count[dest] = len(live)
        self.links = sum(map(len, self.rows.values()))
        self.novelty_paths = None
        self.stats['incoming_repairs'] += 1
        return live

    def _rank_discard(self, dest, incoming, excess):
        def priority(key):
            src, lag = key
            edge = self.rows.get(key, {})[dest]
            return (edge_usefulness(edge, lag, self.clock), -lag, -src)

        if excess <= 8:
            discard = nsmallest(excess, incoming, key=priority)
        else:
            # Partition on usefulness, resolving only boundary ties by lag and ID.
            keys = list(incoming)
            scores = np.fromiter((edge_usefulness(self.rows.get(k, {})[dest], k[1], self.clock)
                                  for k in keys), float, count=len(keys))
            threshold = np.partition(scores, excess-1)[excess-1]
            discard = [keys[i] for i in np.flatnonzero(scores < threshold)]
            tied = (keys[i] for i in np.flatnonzero(scores == threshold))
            discard.extend(nsmallest(excess-len(discard), tied,
                                     key=lambda k: (-k[1], -k[0])))
        return discard

    def _try_form(self, source, distance, dest):
        """Form a compound node when an edge crosses the formation threshold.

        Chunks form at lag 1 when both endpoints are literal.
        Events form at all lags with probability 1/lag.
        """
        if len(self.last) >= self.limit:
            return
        if distance == 1 and (0 <= source < 256 or source in self.chunks) \
                and (0 <= dest < 256 or dest in self.chunks):
            head = bytes([source]) if 0 <= source < 256 else self.chunks[source]
            tail = bytes([dest]) if 0 <= dest < 256 else self.chunks[dest]
            raw = head + tail
            if len(raw) <= WIDTH and raw not in self.literal:
                self.promote(raw, 'active_chunks')
        else:
            edge = self.rows[source,distance][dest]
            use = relative_use(edge[_USE], edge[_EW]) if len(edge)>_USE else 0.
            if self.random.random() >= (1.+use) / distance:
                return
            key = (source, distance, dest)
            if key not in self.pairs:
                self.promote(key, 'active_events')

    def decay_edges(self, n_steps=100):
        """Batch decay of edge activation field. Activation_center is stable."""
        ea_factor = self.memory.decay ** n_steps if self.memory.half_life else 0.
        for row in self.rows.values():
            for edge in row.values():
                if isinstance(edge, list):
                    edge[_EA] *= ea_factor

    def promote(self, key, source):
        if len(self.last) >= self.limit:
            return
        i = self.next_id
        self.next_id += 1
        if isinstance(key, bytes):
            self.chunks[i] = key
            self.literal[key] = i
        else:
            self.events[i] = key
            self.pairs[key] = i
            self._index_event(i)
        self.last[i] = self.clock
        self.created[i] = self.clock
        self.born[i] = source
        self.stats['formed'] += 1
        self.stats[source] += 1

    def impulse_state(self, node):
        if node not in self.impulses:
            return 0., 0.
        tick, load = self.impulses[node]
        age = self.impulse_clock - tick
        return self.memory.decay ** age, load * 2. ** (-age / 4.)

    def activity(self, node):
        """Effective activation. Observed traces remain untouched by controls."""
        idx = self.memory.slot.get(node)
        observed = float(self.memory.activation[idx]) if idx is not None else 0.
        if not self.memory.half_life and node in self._sources:
            observed = 1. / (1 + self.clock - self._sources[node])
        induced = self.induced.get(node, (0., 0))[0]
        return max(observed, induced) * (1. - self.attenuation.get(node, 0.))

    def _advance_impulses(self, recall):
        decay = self.memory.decay or .88
        self.induced = {n:(v*decay, tick) for n,(v,tick) in self.induced.items()
                        if v*decay > .001 and n in self.last and n not in self.broken_events}
        self.attenuation = {n:v*.88 for n,v in self.attenuation.items() if v > .02}
        items = recall.items() if isinstance(recall, dict) else ((n, 1.) for n in recall)
        for n, strength in items:
            if n not in self.last or n in self.broken_events or n in CONTROLS or n in STATE_NODES:
                continue
            self.attenuation.pop(n, None)
            self.induced[n] = (min(1., max(self.activity(n), strength)), self.clock)
            if n not in self.memory.slot:
                self.memory.register(n, self.last[n])

    def activate(self, i, external=False, *, recall=(), score_next=True):
        self.clock += 1
        if external or i in CONTROLS:
            self.impulse_clock += 1
            if i in CONTROLS:
                # Integrate repeated use with a four-impulse half-life.
                _, load = self.impulse_state(i)
                self.impulses[i] = (self.impulse_clock, load + 1.)
        if self.focus:
            self.focus = {n:w*.88 for n,w in self.focus.items() if abs(w)>.02}
        self._advance_impulses(recall)
        self.induced.pop(i, None)
        self.attenuation.pop(i, None)
        active = [i]
        if 0 <= i < 256:
            self.tail = (self.tail + bytes([i]))[-WIDTH:]
            for size in range(len(self.tail), 1, -1):
                chunk = self.literal.get(self.tail[-size:])
                if chunk is not None:
                    active.append(chunk)
                    break
        else:
            self.tail = b''
        # Read the old lag-one count and longest already-known literal before
        # learning this byte. The predecessor can be a byte or a control.
        observation = None
        if external and 0 <= i < 256 and self.memory.half_life:
            prev = self._tick_active[0] if self._tick_active else None
            edge = self.rows.get((prev, 1), {}).get(i)
            length = len(self.chunks[active[1]]) if len(active) > 1 else 1
            observation = self.memory.discovery(i, length, edge[_EW] if edge else 0.)
        # The new pair can activate immediately but cannot predict its own birth.
        if external and self.previous_input is not None:
            pair = bytes((self.previous_input, i))
            if pair not in self.literal and len(self.last) < self.limit:
                self.promote(pair, 'input_pairs')
                self.stats['read_formed'] += 1
                if len(active) == 1:
                    active.append(self.literal[pair])
        self.previous_input = i if external else None
        has_chunk = len(active) > 1 and active[1] in self.chunks
        matches = self._match_events(active)
        active.extend(matches)
        self.stats['event_matches'] += len(matches)
        for dest in active:
            self.last[dest] = self.clock
            self.use[dest] += 1
            if has_chunk and dest == i and i != active[1]:
                for src in self._tick_active:
                    if 0 <= src < 256 and self._sources.get(src) == self.clock - 1:
                        matched = self._observe_edge(src, 1, dest)
                        if external:
                            self.read_pairs.add((src, matched, dest))
                        self.trim_incoming(dest)
                        break
                continue
            # Predict a literal compound at its START. It becomes a source
            # only when its final byte has actually been observed.
            offset = len(self.chunks[dest])-1 if dest in self.chunks else 0
            for src, src_tick in self._sources.items():
                lag = self.clock - src_tick - offset
                if lag < 1:
                    continue
                matched = self._observe_edge(src, lag, dest)
                if external and dest < BASE and matched is not None:
                    self.read_pairs.add((src, matched, dest))
            self.trim_incoming(dest)
        # Update sources with this tick's activations, then prune stale entries.
        for node in active:
            self._sources[node] = self.clock
        self._tick_active = active
        if self.memory.half_life:
            self.memory.step(self, score_next=score_next, observation=observation)
            # Prune sources whose activation has decayed below 0.1%.
            if self.clock % 64 == 0:
                cutoff = self.clock - self._source_horizon()
                self._sources = {n: t for n, t in self._sources.items()
                                 if t >= cutoff}
        if external:
            self.stats['external_bytes'] += 1
            if len(active) > 1 and active[1] in self.chunks:
                self.stats['chunk_hits'] += 1

    def potentials(self):
        """Read the same noise-free potential used by action selection."""
        if self.memory.half_life and self._sources:
            base = self.memory.base_scores(self, (), ACTIVE_CONTROLS)
            return {node: float(base[i]) for i, node in enumerate(self.memory.ids)}
        # Compatibility path for lag-only graphs.
        scores = defaultdict(float)
        for src, src_tick in self._sources.items():
            lag = self.clock + 1 - src_tick
            if lag < 1:
                continue
            merged = {}
            for check_lag in self.lag_window(lag):
                row = self.rows.get((src, check_lag))
                if row:
                    for dest, edge in row.items():
                        w = ew(edge)
                        if dest not in merged or w > ew(merged[dest]):
                            merged[dest] = edge
            if merged:
                total = sum(ew(e) for e in merged.values())
                if total > 0:
                    weight = 1 / (total * lag**.5)
                    for dest, edge in merged.items():
                        scores[dest] += ew(edge) * weight
        # Update per-node EMA and normalize by running average.
        # Nodes seen for the first time keep their raw score (no baseline yet).
        alpha = 0.01
        avg = self.avg_potential
        for node, raw in scores.items():
            prev = avg.get(node)
            if prev is None:
                avg[node] = raw
            else:
                avg[node] = prev + alpha * (raw - prev)
                if avg[node] > 1e-12:
                    scores[node] = raw / avg[node]
        for source, (strength, tick) in self.induced.items():
            for dst, edge in self.rows.get((source, self.clock + 1 - tick), {}).items():
                scores[dst] += strength * edge_weight(edge)
        for node, value in self.focus.items():
            if node in self.last:
                if value < 0:
                    scores[node] *= max(0., 1+value)
                else:
                    scores[node] += value
        return {n:v/(1.+v) for n,v in scores.items()}

    def select(self, blocked=(), *, thresholds=None, allow_wait=False):
        before = {}
        allowed = set(ACTIVE_CONTROLS).difference(blocked)
        if not allowed:
            raise ValueError('No eligible graph control')
        if thresholds is not None or (self.memory.half_life and self._sources):
            options = dict(thresholds=thresholds,include_content=True) if allow_wait else (
                dict(thresholds=thresholds) if thresholds is not None else {})
            scores = self.memory.candidates(self, blocked, INACTIVE_CONTROLS,
                                            ACTIVE_CONTROLS, before, **options)
        else:
            scores = {n:v for n,v in self.potentials().items() if n in allowed or
                      (allow_wait and (0 <= n < 256 or n in self.chunks or
                                      n in self.events and n not in self.broken_events))}
        if not scores:
            if allow_wait:
                self.before_noise = self.selected_rank = None
                return None
            scores = {(self.random.choice(sorted(allowed)) if self.exploration else min(allowed)): 1.0}

        # One winner. Exact ties favor observation while input is available.
        # Break control ties only, without changing any score or threshold.
        def winner(values):
            peak = max(values.values())
            ties = [n for n,v in values.items() if v == peak]
            for n in ties:
                if n not in allowed:
                    return n
            if len(ties)>1 and self.exploration:
                return self.random.choice(sorted(ties))
            return min(ties)

        selected = winner(scores)
        if allow_wait and (selected not in allowed or scores[selected] <= 0.):
            self.before_noise = self.selected_rank = None
            self.stats['content_wins' if scores[selected]>0 else 'silent_waits'] += 1
            return None
        self.before_noise = None
        if before:
            self.before_noise = winner(before)
            if selected not in before:
                raise ValueError('Selected node missing its pre-exploration score')
            if before[selected] == max(before.values()) and self.before_noise in allowed:
                self.before_noise = selected
        if thresholds is not None:
            if scores[selected] <= thresholds[selected]:
                key = 'below_threshold_fires' if allow_wait else 'end_of_input_fallbacks'
            elif before[selected] <= thresholds[selected]:
                key = 'noise_assisted_fires'
            else:
                key = 'deterministic_fires'
            self.stats[key] += 1
        self.selected_rank = (1 + sum(v > before[selected] for v in before.values())
                              if before else None)
        if self.memory.half_life and before and self.memory.last_decision:
            # Compare the two pre-noise policies over the same eligible actions.
            detail = self.memory.last_decision
            best = max(d['focused'] * d['gate'] for d in detail.values())
            winner = detail.get(self.before_noise)
            if best > 0 and winner:
                self.stats['policy_comparisons'] += 1
                self.stats['policy_changes'] += int(winner['focused'] * winner['gate'] + 1e-8 < best)
        return selected

    def recent_literal(self):
        # Prefer the most recently activated literal.
        for node in reversed(self._tick_active):
            if node in self.chunks:
                return self.chunks[node]
            if 0 <= node < 256:
                return bytes([node])
        # Fall back to most recent source that is a literal.
        for node, _ in sorted(self._sources.items(), key=lambda x: x[1], reverse=True):
            if node in self.chunks:
                return self.chunks[node]
            if 0 <= node < 256:
                return bytes([node])
        return b''

    def write_candidate(self, control, buffer):
        if control == WRITE_TEXT:
            if self.focus and max(self.focus.values()) > 0:
                node = max(self.focus, key=self.focus.get)
                if 0 <= node < 256:
                    return bytes([node])
                if node in self.chunks:
                    return self.chunks[node]
            return self.recent_literal()
        scores = self.potentials()
        choices = [n for n in scores if 0 <= n < 256 and scores[n] > 0]
        if control == WRITE_SEQUENCE:
            # The context is already in the graph. Prefer predicted compounds.
            sequences = [n for n in scores if n in self.chunks and scores[n] > 0]
            if sequences:
                choices = sequences
        if not choices:
            recent = self.recent_literal()
            return recent[-1:] if control == WRITE_TOP else recent
        i = max(choices, key=scores.get)
        return self.chunks[i] if i in self.chunks else bytes([i])

    def fire(self, i, *, recall=()):
        """Internal targets change graph activity only. Reader owns text output."""
        self.stats['actions'] += 1
        if i in self.chunks:
            self.tail = b''
            for byte in self.chunks[i]:
                self.activate(byte)
            return
        self.activate(i, recall=recall)
        if i in CONTROLS:
            self.stats[CONTROLS[i]] += 1

    def _drop_nodes(self, budget, *, sleeping=False):
        # Score each learned node independently. A surviving parent with a
        # missing constituent goes dormant and competes again at the next sleep.
        strength, hits, trials = Counter(), Counter(), Counter()
        for (src, _), row in self.rows.items():
            for dst, edge in row.items():
                if not isinstance(edge, list):
                    continue
                strength[src] += edge[_EC]
                strength[dst] += edge[_EC]
                if len(edge) > _HITS:
                    hits[src] += edge[_HITS]
                    trials[src] += edge[_TRIALS]

        def node_priority(i):
            age = self.clock - self.created[i]
            priority = retention(self.activation_use[i], self.use[i]+strength[i],
                                 hits[i], trials[i], age)
            if sleeping:
                priority = sleep_priority(priority, age)
            return (priority, -age, i)

        drop = set(sorted((i for i in self.last if i >= BASE), key=node_priority)[:budget])
        if sleeping:
            self.stats['first_sleep_removed'] += len(drop.intersection(self.born))
        for i in drop:
            self.created.pop(i)
            self.avg_potential.pop(i, None)
            self.focus.pop(i, None)
            self.induced.pop(i, None)
            self.attenuation.pop(i, None)
            self.last.pop(i)
            self.use.pop(i, None)
            self.activation_use.pop(i, None)
            self.chunks.pop(i, None)
            self.events.pop(i, None)
            self.born.pop(i, None)
        for node in drop:
            self._sources.pop(node, None)
        self.index()
        for node in self.broken_events:
            self._sources.pop(node, None)
        self._tick_active = [n for n in self._tick_active if n in self.last and n not in self.broken_events]

        return drop

    def fit_state_nodes(self):
        """Make room on full legacy graphs without running a sleep cycle."""
        if len(self.last) <= self.limit:
            return
        drop = self._drop_nodes(len(self.last) - self.limit)
        if len(self.last) > self.limit:
            raise ValueError('Not enough learned nodes for graph state')
        for key, row in list(self.rows.items()):
            for dst in list(row) if key[0] in drop else drop.intersection(row):
                del row[dst]
                self.in_edges[dst].discard(key)
                self.in_count[dst] -= 1
                self.links -= 1
            if not row:
                del self.rows[key]
        self.read_pairs = {p for p in self.read_pairs if p[0] not in drop and p[2] not in drop}
        self.stats['state_migration_removed'] += len(drop)
        self.novelty_paths = None
        self.memory.compact(self)

    def sleep(self):
        """Bounded consolidation. No outcomes, gradients or reward labels."""
        self.stats['sleeps'] += 1
        self.stats['sleep_tested'] += sum(
            self.use[i] > 0 for i, source in self.born.items()
            if source in ('sleep_chunks', 'sleep_events'))

        # Batch-decay edge metadata before trimming.
        self.decay_edges(500)

        learned = len(self.chunks) + len(self.events)
        prior_pairs, prior_literals = self.pairs, self.literal
        drop = self._drop_nodes(max(1, int(learned * self.sleep_trim / 100)), sleeping=True)

        # Compare outgoing links with the same score used for incoming capacity.
        node_edges = defaultdict(list)
        for key, row in self.rows.items():
            src = key[0]
            if src in drop:
                continue
            for dst, edge in row.items():
                if dst not in drop:
                    act = edge_usefulness(edge, key[1], self.clock)
                    if isinstance(edge, list) and len(edge) > _CREATED:
                        act = sleep_priority(act, self.clock - edge[_CREATED])
                    node_edges[src].append((key, dst, act))

        trim_rate = .75 * self.sleep_trim / 100
        to_remove = set()
        for src, edges in node_edges.items():
            # Round the percentage: a single reliable link must not lose
            # 100% of its source's outgoing connections at every sleep.
            n_pct = round(len(edges) * trim_rate)
            n_over = max(0, len(edges) - self.max_edges) if self.max_edges else 0
            n_trim = max(n_pct, n_over)
            edges.sort(key=lambda x: (x[2], -x[0][1], -x[1]))
            for key, dst, w in edges[:n_trim]:
                to_remove.add((key, dst))

        candidates = {}
        observed = set()
        self.links = 0
        trimmed = 0
        for key, row in list(self.rows.items()):
            src, lag = key
            if src in drop:
                del self.rows[key]
                continue
            kept = {}
            for dst, edge in row.items():
                if dst in drop or (key, dst) in to_remove:
                    if (key, dst) in to_remove:
                        trimmed += 1
                    continue
                kept[dst] = edge
                w = ew(edge)
                if w < self.form_threshold or src in self.broken_events or dst in self.broken_events:
                    continue
                if lag == 1 and (0 <= src < 256 or src in self.chunks) and 0 <= dst < 256:
                    raw = (bytes([src]) if 0 <= src < 256 else self.chunks[src]) + bytes([dst])
                    if len(raw) <= WIDTH and raw not in prior_literals:
                        candidates[raw] = max(candidates.get(raw,0.), formation_priority(edge, len(raw)-1, self.clock))
                        if (src, lag, dst) in self.read_pairs:
                            observed.add(raw)
                elif key+(dst,) not in prior_pairs:
                    candidates[key+(dst,)] = formation_priority(edge, lag, self.clock)
                    if (src, lag, dst) in self.read_pairs:
                        observed.add((src, lag, dst))
            if kept:
                self.rows[key] = kept
                self.links += len(kept)
            else:
                del self.rows[key]
        self.read_pairs.clear()
        self.stats['removed'] += len(drop)
        self.stats['edges_trimmed'] += trimmed
        self.stats['retained'] += len(self.born)
        self.born.clear()
        room = max(0, min(100, self.limit-len(self.last)))
        for key in sorted(candidates, key=candidates.get, reverse=True)[:room]:
            self.promote(key, 'sleep_chunks' if isinstance(key, bytes) else 'sleep_events')
            if key in observed:
                self.stats['read_formed'] += 1
        # Rebuild incoming edge counts and reverse index after trimming.
        self.in_count = Counter()
        self.in_edges = defaultdict(set)
        for key, row in self.rows.items():
            for dst in row:
                self.in_count[dst] += 1
                self.in_edges[dst].add(key)
        self.novelty_paths = None
        self.memory.compact(self)
