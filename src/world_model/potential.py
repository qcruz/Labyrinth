"""Graph-only learner. One clock tick per byte, control or internal event."""
from collections import Counter, defaultdict
from heapq import heapify, heappop, nsmallest
import numpy as np
from math import exp, log1p, sqrt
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
# Freeze the original registry above before retiring or appending operations.
CONTROL_GROUPS['Potential'] = ('boostPeak', 'boostWeak', 'flatten')
CONTROL_GROUPS['Write'] += ('appendRecent',)
CONTROL_GROUPS['Output'] += ('removeFirst', 'reverse')
for name in ('appendRecent', 'removeFirst', 'reverse'):
    node = min(CONTROLS) - 1
    CONTROL_ID[name] = node
    CONTROLS[node] = name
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
MAX_LITERAL_BYTES = 48 * 1024 * 1024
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
# The row lag is a stable address. Only variable-delay edges need moments.
_LAG_MEAN, _LAG_M2, _MERGED = 9, 10, 11
MAX_LAG_OFFSET = 6


def lag_center(edge, anchor):
    return edge[_LAG_MEAN] if isinstance(edge, list) and len(edge)>_LAG_M2 else anchor


def lag_spread(edge):
    if not isinstance(edge, list) or len(edge) <= _LAG_M2:
        return 0.
    return sqrt(max(0., edge[_LAG_M2] / edge[_EW]))


def record_lag(edge, anchor, distance):
    # Welford update after incrementing the ordinary occurrence count.
    if len(edge) <= _LAG_M2:
        if distance == anchor:
            return
        edge.extend([0.] * (_LAG_MEAN-len(edge)))
        edge.extend([float(anchor), 0.])
    delta = distance - edge[_LAG_MEAN]
    edge[_LAG_MEAN] += delta / edge[_EW]
    edge[_LAG_M2] += delta * (distance - edge[_LAG_MEAN])



def reinforce_observation(edge, value):
    if len(edge) == _REALIZED:
        edge.append(0.)
    edge[_REALIZED] += REALIZED_RATE * (value - edge[_REALIZED])


def edge_weight(edge):
    """Evidence-weighted prediction, with extra weight only for measured hits."""
    hits = edge[_HITS] if isinstance(edge, list) and len(edge) > _HITS else 0.
    return prediction_strength(edge) * (1. + log1p(hits))


DEVELOPMENT_TICKS = 8000
RETENTION_SMOOTHING = 128  # graph ticks, including observations and controls
LEGACY_AGE = 2048  # estimated exposure for checkpoints without creation times


PRIOR_TRIALS = 4.
BASELINE_TICKS = 32.
BASELINE_RATE = 1. / (256 + len(ACTIVE_CONTROLS))


def prediction_precision(edge, baseline=None):
    """One observed occurrence is the prior. Never add it to measured trials."""
    if not isinstance(edge, list) or len(edge) <= _HITS:
        return 1.
    return (edge[_HITS] + 1.) / (edge[_TRIALS] + 1.)


def trial_uncertainty(edge):
    trials = edge[_TRIALS] if isinstance(edge, list) and len(edge) > _HITS else 0
    return PRIOR_TRIALS / (PRIOR_TRIALS + trials + 1.)


def prediction_strength(edge):
    """Precision times confidence, simplified to one division per vote."""
    if not isinstance(edge, list) or len(edge) <= _HITS:
        return 1. / (1. + PRIOR_TRIALS)
    return (edge[_HITS] + 1.) / (edge[_TRIALS] + 1. + PRIOR_TRIALS)


def usage_rate(mass, age):
    # A smoothed rate with a soft knee at one credit per 32 ticks.
    scaled = mass * 32.
    return scaled / (scaled + RETENTION_SMOOTHING + max(0, age))


def relative_use(mass, opportunities):
    # Saturate repeated credit, without penalizing a rarely available route for age.
    return mass / (1. + opportunities + mass)


def retention(use, observations, hits, trials, age, *, opportunities=None):
    # No evidence of reliability until a forecast is actually confirmed.
    if opportunities is None:
        opportunities = observations
    return (.60 * relative_use(use, opportunities) + .30 * hits / (trials + 2.)
            + .10 * usage_rate(observations, age))


def unsupported(edge, lag, clock):
    """Retire only distant singletons with no confirmation or path credit."""
    return (lag > 3 and isinstance(edge, list) and len(edge) > _CREATED
            and edge[_EW] == 1 and clock-edge[_CREATED] >= 32 and not edge[_EC]
            and (len(edge) <= _HITS or not edge[_HITS])
            and (len(edge) <= _USE or not edge[_USE]))


def sleep_priority(score, age):
    """Temporary retention credit measured in graph ticks, independent of sleep count."""
    development = .05 * 2. ** (-max(0, age) / DEVELOPMENT_TICKS)
    return score + (1. - score) * development


def edge_usefulness(edge, lag, clock):
    """Shared ranking for incoming capacity and outgoing sleep trimming."""
    if not isinstance(edge, list):
        return .2 * usage_rate(edge, clock) / sqrt(lag)
    use = edge[_USE] if len(edge) > _USE else 0.
    hits, trials = (edge[_HITS],edge[_TRIALS]) if len(edge)>_HITS else (0.,0.)
    age = clock - (edge[_CREATED] if len(edge)>_CREATED else 0)
    return retention(use,edge[_EW]+edge[_EC],hits,trials,age) / sqrt(lag)


def formation_priority(edge, lag, clock, baseline):
    age = clock-edge[_CREATED]
    use = relative_use(edge[_USE],edge[_EW]) if len(edge)>_USE else 0.
    return usage_rate(edge[_EW], age) * prediction_strength(edge) * (1.+use) / (1.+lag)


def ew(edge):
    """Extract weight from an edge value (list or legacy int)."""
    return edge[_EW] if isinstance(edge, list) else float(edge)


class CapacityStop(RuntimeError):
    """A complete observation cannot fit after consolidation."""


class PotentialGraph:
    def __init__(self, limit=65536, edge_limit=3000000, edge_cap=3072,
                 exploration=DEFAULT_EXPLORATION, spontaneous=.15, seed=None, half_life=16,
                 form_threshold=FORM_THRESHOLD, sleep_trim=10.0, control_cap=None, edge_trim=20.0,
                 discovery_use=0., loop_pressure=0., novelty_reach=0., sleep_every=200):
        # Accept legacy edge_limit and spontaneous keywords from older snapshots.
        self.limit, self.edge_cap = limit, edge_cap
        self.control_cap = min(100000, edge_cap*2) if control_cap is None else control_cap
        self.max_edges = edge_cap  # per-node incoming edge cap, adjustable
        self.exploration = min(1.,max(0.,exploration))
        self.sleep_every = sleep_every
        for name, value in dict(discovery_use=discovery_use, loop_pressure=loop_pressure,
                                novelty_reach=novelty_reach).items():
            if not 0 <= value <= 1:
                raise ValueError(f'{name} must be between 0 and 1')
            setattr(self, name, value)
        self.form_threshold = form_threshold
        self.sleep_trim = sleep_trim
        self.edge_trim = edge_trim
        self.random = Random(seed)
        self.memory = ActivationTail(half_life)
        # Internal writes cannot age their own actuator. Keep the ordinary
        # graph clock for edge timing and literal recognition.
        self.impulse_clock = 0
        self.impulses = {}
        self.clock = self.links = 0
        self.next_id = BASE
        # Historical control IDs stay decodable without seeding dormant nodes.
        self.last = dict.fromkeys(range(256), 0)
        self.last.update(dict.fromkeys(ACTIVE_CONTROLS, 0))
        # Separate recency from observed evidence. At most one marker per live node.
        self.last_recall = {}  # node -> (graph tick, recalling control)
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
        self.events = {}  # id -> (source, distance, destination) or (left, 0, right, method)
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
        self.literal_bytes = sum(map(len, self.chunks.values()))
        self.literal = {raw: i for i, raw in self.chunks.items()}
        self.pairs = {key[:3]: i for i, key in self.events.items()}
        self.by_endpoint = defaultdict(list)
        self.broken_events = set()
        # IDs increase at creation. Each constituent predates its parent.
        for event in sorted(self.events):
            self._index_event(event)

    def _index_event(self, event):
        src, lag, dst = self.events[event][:3]
        if any(n not in self.last or n in self.broken_events for n in (src, dst)):
            self.broken_events.add(event)
            return
        if lag == 0:
            self.by_endpoint[src].append((dst, lag, event))
        self.by_endpoint[dst].append((src, lag, event))

    def _match_events(self, endpoints):
        """Recognize directed patterns. Never dispatch or replay their parts."""
        found = []
        alternatives = 0
        seen = set(endpoints)
        frontier = list(seen)
        while frontier and len(found) < MAX_EVENTS_PER_TICK:
            matches = []
            for dst in frontier:
                # Learned chunk lags refer to the beginning of the sequence.
                end = self.clock - (len(self.chunks[dst])-1 if dst in self.chunks else 0)
                for src, lag, node in self.by_endpoint.get(dst, ()):
                    if lag == 0:
                        if node not in seen:
                            matches.append((0, node))
                            seen.add(node)
                        continue
                    tick = self._sources.get(src)
                    if node in seen or tick is None:
                        continue
                    edge = self.rows.get((src, lag), {}).get(dst)
                    if self.lag_matches(edge, lag, end-tick):
                        matches.append((lag, node))
                        seen.add(node)
            frontier = []
            for lag, n in sorted(matches):
                if not lag:
                    if alternatives >= 2:
                        continue
                    alternatives += 1
                frontier.append(n)
                if len(frontier) + len(found) == MAX_EVENTS_PER_TICK:
                    break
            found.extend(frontier)
        return found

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
        # Candidate lookup only. Adjacency has distinct composition semantics.
        if lag <= 1:
            return (lag,)
        return range(max(2, lag-MAX_LAG_OFFSET), lag+MAX_LAG_OFFSET+1)

    @staticmethod
    def lag_matches(edge, anchor, distance):
        if distance <= 1 or anchor == 1:
            return distance == anchor
        if abs(distance-anchor) > MAX_LAG_OFFSET:
            return False
        if not isinstance(edge, list) or len(edge) <= _LAG_M2:
            return anchor == distance
        return abs(distance-edge[_LAG_MEAN]) <= .5 + 2*lag_spread(edge)

    def timed_edges(self, source, distance):
        """One matching edge per destination for forecasts and induced recall."""
        best = {}
        for anchor in self.lag_window(distance):
            row = self.rows.get((source, anchor))
            if not row:
                continue
            for dst, edge in row.items():
                if not self.lag_matches(edge, anchor, distance):
                    continue
                if dst not in best or ew(edge) > ew(best[dst][1]):
                    best[dst] = (anchor, edge)
        return best

    def connect(self, source, distance, dest):
        """Single observation outside a batched activation."""
        self._observe_edge(source, distance, dest)
        self.trim_incoming(dest)
        self.novelty_paths = None
        self.memory._base = self.memory.features = None

    def _admit_new(self, source, lag):
        # Only sample new distant compound links. Never sample reinforcement.
        if lag <= 3 or source < BASE or not self.memory.half_life:
            return True
        slot = self.memory.slot.get(source)
        level = (float(self.memory.activation[slot]) if slot is not None
                 else self.memory.decay ** (lag-1))
        if self.random.random() < level:
            return True
        self.stats['formation_skipped'] += 1
        return False

    def _observe_edge(self, source, distance, dest, *, sample=False):
        if distance < 1:
            raise ValueError("Edges require a positive lag")
        # Admit small timing variations even before an exact edge has
        # variance. Distinct delay modes can still form separate edges.
        existing_lag = None
        nearest = float('inf')
        for check_lag in self.lag_window(distance):
            row = self.rows.get((source, check_lag))
            if not row or dest not in row:
                continue
            candidate = row[dest]
            delta = abs(distance-lag_center(candidate, check_lag))
            if delta < nearest and (distance == check_lag or delta <= 1. + 2*lag_spread(candidate)):
                existing_lag, nearest = check_lag, delta
                if not delta:
                    break

        if sample and existing_lag is None and not self._admit_new(source, distance):
            return None
        return self._record_edge(source, distance, dest, existing_lag)

    def _record_edge(self, source, distance, dest, existing_lag):
        # Get source activation level for the activation_center field.
        src_act = self.memory.decay ** (distance - 1)
        if self.memory.half_life and source in self.memory.slot:
            src_act = float(self.memory.activation[self.memory.slot[source]])

        if existing_lag is not None:
            # Reinforce existing edge.
            edge = self.rows[source, existing_lag][dest]
            edge[_EW] += 1.0
            record_lag(edge, existing_lag, distance)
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
            if self.novelty_paths is not None:
                self.novelty_paths.changed.add(dest)
            self.stats['edge_candidates'] += 1
            existing_lag = distance
        return existing_lag

    def _observe_capped(self, dest, ordered, limit, external):
        """Reinforce matches first, then allocate only surviving new edges.

        All first observations have the same age and evidence. Their priority
        therefore decreases with lag, then source ID. The first loss rules
        out every remaining newcomer, even when an older edge was displaced.
        """
        incoming = self.in_edges[dest]
        if (len(incoming) != self.in_count[dest] or
                any(dest not in self.rows.get(key, ()) for key in incoming)):
            incoming = self._repair_incoming(dest)
            if len(incoming) > limit:
                # Repair can uncover additional live edges. Reinforce them
                # before returning to the ordinary over-cap ranking path.
                for src, tick in self._sources.items():
                    anchor = self._observe_edge(src, self.clock-tick, dest, sample=True)
                    if external and dest < BASE and anchor is not None:
                        self.read_pairs.add((src, anchor, dest))
                self.trim_incoming(dest)
                return
        matches = {}
        for src, anchor in incoming:
            tick = self._sources.get(src)
            if tick is None:
                continue
            lag = self.clock - tick
            if (lag == 1) != (anchor == 1) or abs(lag-anchor) > MAX_LAG_OFFSET:
                continue
            edge = self.rows[src, anchor][dest]
            delta = abs(lag-lag_center(edge, anchor))
            if anchor != lag and delta > 1. + 2*lag_spread(edge):
                continue
            if src not in matches or (delta, anchor) < matches[src]:
                matches[src] = (delta, anchor)

        # Preserve the source iteration order for stochastic compound formation.
        record_read = external and dest < BASE
        if matches:
            for src, tick in self._sources.items():
                if src in matches:
                    anchor = matches[src][1]
                    self._record_edge(src, self.clock-tick, dest, anchor)
                    if record_read:
                        self.read_pairs.add((src, anchor, dest))

        vacancies = limit - len(incoming)
        weakest = [(edge_usefulness(self.rows[key][dest], key[1], self.clock),
                    -key[1], -key[0]) for key in incoming]
        heapify(weakest)
        fresh = retention(0., 1., 0., 0., 0)
        discard = []
        admitted = filtered = 0
        for src, lag in ordered:
            if src in matches:
                continue
            if admitted >= vacancies:
                if not weakest or (fresh / sqrt(lag), -lag, -src) <= weakest[0]:
                    break
            if not self._admit_new(src, lag):
                filtered += 1
                continue
            if admitted >= vacancies:
                _, neg_lag, neg_src = heappop(weakest)
                discard.append((-neg_src, -neg_lag))
            self._record_edge(src, lag, dest, None)
            if record_read:
                self.read_pairs.add((src, lag, dest))
            admitted += 1

        skipped = len(ordered) - len(matches) - admitted - filtered
        self.stats['edge_candidates'] += skipped
        self.stats['edge_rejected'] += skipped
        self.stats['edge_allocations_avoided'] += skipped
        if discard:
            self._discard_incoming(dest, incoming, discard)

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
        self._discard_incoming(dest, incoming, discard)

    def _discard_incoming(self, dest, incoming, discard):
        excess = len(discard)
        if self.novelty_paths is not None:
            self.novelty_paths.changed.add(dest)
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
        if isinstance(key, bytes) and self.literal_bytes + len(key) > MAX_LITERAL_BYTES:
            return
        i = self.next_id
        self.next_id += 1
        if isinstance(key, bytes):
            self.literal_bytes += len(key)
            self.chunks[i] = key
            self.literal[key] = i
        else:
            self.events[i] = key
            self.pairs[key[:3]] = i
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

    def last_access(self, node):
        marker = self.last_recall.get(node)
        return max(self.last[node], marker[0]) if marker else self.last[node]

    def _advance_impulses(self, recall, control):
        writing = CONTROLS.get(control, '').startswith('append')
        decay = self.memory.decay or .88
        self.induced = {n:(v*decay, tick) for n,(v,tick) in self.induced.items()
                        if v*decay > .001 and n in self.last and n not in self.broken_events}
        self.attenuation = {n:v*.88 for n,v in self.attenuation.items() if v > .02}
        items = recall.items() if isinstance(recall, dict) else ((n, 1.) for n in recall)
        for n, strength in items:
            if n not in self.last or n in self.broken_events or n in CONTROLS or n in STATE_NODES:
                continue
            if strength <= 0:
                continue
            self.last_recall[n] = (self.clock, control)
            if writing and n in self.induced:
                # A copy of an internally active node records access but cannot
                # keep its own signal alive or undo an explicit suppression.
                strength = self.induced[n][0]
            else:
                self.attenuation.pop(n, None)
                strength = min(1., max(self.activity(n), strength))
            self.induced[n] = (strength, self.clock)
            if n not in self.memory.slot:
                self.memory.register(n, self.last[n])

    def reserve_literals(self, prefix, target=None, external=False):
        """Reserve one complete observation before changing the graph clock."""
        width = len(prefix)
        if (width * (width + 1)//2 - 1 > MAX_LITERAL_BYTES or
                (width > self.limit - len(self.last) and
                 width - 1 > self.limit - sum(n < BASE for n in self.last))):
            raise CapacityStop("input suffixes exceed the graph budget")
        while True:
            missing = payload = 0
            for start in range(len(prefix)-1):
                if prefix[start:] not in self.literal:
                    missing += 1
                    payload += len(prefix)-start
            sources = tuple(self._adjacent_sources(target, external)) if target is not None else ()
            missing += sum((src, 1, target) not in self.pairs for src in sources)
            if len(self.last)+missing <= self.limit and self.literal_bytes+payload <= MAX_LITERAL_BYTES:
                return sources
            before = len(self.last)
            self.sleep(pressure=True)
            self.stats['node_pressure_sleeps'] += 1
            if len(self.last) >= before:
                raise CapacityStop("observation and adjacent events exceed the graph budget")

    def _adjacent_sources(self, target, external):
        """Extend actual impulses and their emissions without replaying controls.

        A control follows every literal ending on the previous tick. Extend
        these left-associated events through subsequent controls and writes,
        including the transition back to input. Literal input handles its own
        suffixes. Never continue a prior stream indefinitely across reads.
        """
        if not self._tick_active:
            return
        control = target in CONTROLS
        previous = self._tick_active[0]
        if not control and previous not in CONTROLS and external and self.previous_input is not None:
            return
        for src in self._tick_active:
            if self._sources.get(src) != self.clock:
                continue
            if src in self.events:
                _, lag, end = self.events[src][:3]
                if lag != 1 or end != previous:
                    continue
            elif not control and src not in CONTROLS:
                continue
            yield src

    def _adjacent_events(self, sources, target):
        result = []
        for src in sources:
            key = (src, 1, target)
            node = self.pairs.get(key)
            if node is None:
                self.promote(key, 'active_events')
                node = self.pairs[key]
                self.stats['adjacent_formed'] += 1
            else:
                self.stats['adjacent_reused'] += 1
            result.append(node)
        return result

    def activate(self, i, external=False, *, recall=(), score_next=True, prefix=None, symbol_costs=None):
        sources = self.reserve_literals(prefix or b'', i, external)
        if prefix is not None:
            if external and len(prefix)>1 and self.memory.half_life:
                # Read the prior forward vector before observing the new byte.
                # An unsupported prediction counts as a miss. Ties use byte ID.
                slots, forward = self.memory.slot, self.memory.forward
                best = max(range(256), key=lambda b: forward[slots[b]] if b in slots else 0.)
                self.stats['byte_trials'] += 1
                self.stats['byte_trial_edges'] += self.links
                self.stats['byte_trial_nodes'] += len(self.last)
                if best == i and i in slots and forward[slots[i]] > 0:
                    self.stats['byte_hits'] += 1
        self.clock += 1
        if external or i in CONTROLS:
            self.impulse_clock += 1
            if i in CONTROLS:
                # Integrate repeated use with a four-impulse half-life.
                _, load = self.impulse_state(i)
                self.impulses[i] = (self.impulse_clock, load + 1.)
        if self.focus:
            self.focus = {n:w*.88 for n,w in self.focus.items() if abs(w)>.02}
        self._advance_impulses(recall, i)
        self.induced.pop(i, None)
        self.attenuation.pop(i, None)
        active = [i]
        if 0 <= i < 256:
            self.tail = prefix if prefix is not None else (self.tail + bytes([i]))[-WIDTH:]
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
        if prefix is not None:
            # Discovery above used only pre-existing matches. Every suffix
            # now fires once, sharing the ordinary literal ID and edge rows.
            del active[1:]
            measure = external and symbol_costs is not None
            if measure:
                symbols = symbol_costs[-1] + 1
            for start in range(len(prefix)-1):
                raw = prefix[start:]
                if raw not in self.literal:
                    if external:
                        self.promote(raw, 'input_pairs' if len(raw)==2 else 'input_chunks')
                        self.stats['read_formed'] += 1
                    else:
                        self.promote(raw, 'output_chunks')
                elif measure:
                    # Only existing suffixes qualify. This also works when
                    # sleep has removed intermediate, shorter literals.
                    symbols = min(symbols, symbol_costs[start] + 1)
                active.append(self.literal[raw])
            if measure:
                # A longer match can replace several earlier symbols.
                self.stats['compression_bytes'] += 1
                self.stats['compression_symbols'] += symbols - symbol_costs[-1]
                symbol_costs.append(symbols)
        elif external and self.previous_input is not None:
            pair = bytes((self.previous_input, i))
            if pair not in self.literal and len(self.last) + len(sources) < self.limit:
                self.promote(pair, 'input_pairs')
                self.stats['read_formed'] += 1
                if len(active) == 1 and pair in self.literal:
                    active.append(self.literal[pair])
        adjacent = self._adjacent_events(sources, i)
        self.previous_input = i if external else None
        has_chunk = len(active) > 1 and active[1] in self.chunks
        matches = self._match_events(active)
        # Recognize every contiguous event even beyond the associative
        # match budget. Its defining edge is already observed at target i.
        contiguous = set(adjacent)
        active.extend(adjacent)
        active.extend(n for n in matches if n not in contiguous)
        self.stats['event_matches'] += len(set(matches) | contiguous)
        ordered = None
        for dest in active:
            self.last[dest] = self.clock
            self.use[dest] += 1
            event = self.events.get(dest)
            if event and len(event) == 4:
                self.stats['or_'+event[3]+'_active'] += 1
            if dest in contiguous:
                # Like literal suffixes these become sources immediately.
                # Avoid the cross product of all overlapping destinations.
                continue
            if prefix is not None and dest in self.chunks:
                # One adjacent predecessor at the literal start. Avoid a
                # Cartesian product of overlapping suffixes on every byte.
                width = len(self.chunks[dest])
                if width < len(prefix):
                    src = prefix[-width-1]
                    if self._sources.get(src) == self.clock-width:
                        self._observe_edge(src, 1, dest)
                        self.trim_incoming(dest)
                continue
            if prefix is None and has_chunk and dest == i and i != active[1]:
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
            limit = self.control_cap if self.control_cap and dest in ACTIVE_CONTROLS else self.max_edges
            if not offset and limit and len(self._sources) > limit and self.in_count[dest] <= limit:
                if ordered is None:
                    ordered = sorted(((src, self.clock-tick) for src, tick in self._sources.items()),
                                     key=lambda pair: (pair[1], pair[0]))
                self._observe_capped(dest, ordered, limit, external)
                continue
            for src, src_tick in self._sources.items():
                lag = self.clock - src_tick - offset
                if lag < 1:
                    continue
                matched = self._observe_edge(src, lag, dest, sample=True)
                if external and dest < BASE and matched is not None:
                    self.read_pairs.add((src, matched, dest))
            self.trim_incoming(dest)
        # Update sources with this tick's activations, then prune stale entries.
        for node in active:
            self._sources[node] = self.clock
        previous = self._tick_active
        self._tick_active = active
        if self.memory.half_life:
            self.memory.step(self, score_next=score_next, observation=observation,
                             previous=previous)
            # Prune sources whose activation has decayed below 0.1%.
            if self.clock % 64 == 0:
                self._sources = {n: t for n, t in self._sources.items()
                                 if n in self.memory.slot and self.memory.activation[self.memory.slot[n]] >= .001}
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
            merged = {dst: edge for dst, (_, edge) in self.timed_edges(src, lag).items()}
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
            if self.memory.half_life:
                self.memory.record_wait(self.clock)
            return None
        if allow_wait and self.memory.wait_tick == self.clock:
            self.stats['retry_controls'] += 1
            self.stats['retry_submits'] += int(selected == SUBMIT)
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
            best = max(d['exploit'] * d['gate'] for d in detail.values())
            winner = detail.get(self.before_noise)
            if best > 0 and winner:
                self.stats['policy_comparisons'] += 1
                self.stats['policy_changes'] += int(winner['exploit'] * winner['gate'] + 1e-8 < best)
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

    def fire(self, i, *, recall=(), emitted=b'', capacity_check=None):
        """Internal targets change graph activity only. Reader owns text output."""
        self.stats['actions'] += 1
        if i in self.chunks:
            self.tail = b''
            for byte in self.chunks[i]:
                self.activate(byte)
            return
        self.activate(i, recall=() if emitted else recall)
        if i in CONTROLS:
            self.stats[CONTROLS[i]] += 1
        if emitted:
            # Record retrieval without pre-activating future bytes of the write.
            for node in recall:
                if node in self.last:
                    self.last_recall[node] = (self.clock, i)
            for width, byte in enumerate(emitted, 1):
                if capacity_check is not None:
                    capacity_check(self, width)
                # Each emission has its own prefix. Never replay the buffer,
                # advance the input cursor, or pay discovery for a draft.
                self.activate(byte, external=False, prefix=emitted[:width],
                              score_next=width == len(emitted))
                self.stats['output_ticks'] += 1

    def chance_rate(self, dst):
        """Chance of observing this destination on a random tick of its life."""
        lifetime = max(1, self.clock - self.created[dst] + int(dst >= BASE))
        # Shrink short histories toward one uniformly drawn base symbol.
        return (min(lifetime, self.use[dst]) + BASELINE_TICKS*BASELINE_RATE) / (lifetime+BASELINE_TICKS)

    def below_chance(self, dst, edge):
        # A conservative margin prevents a few missed rare events from
        # triggering automatic deletion. This is a heuristic, not a p-value.
        if (not isinstance(edge, list) or len(edge) <= _HITS or
                self.clock-edge[_CREATED] < 32 or edge[_TRIALS] < 8):
            return False
        p = self.chance_rate(dst)
        expected = edge[_TRIALS]*p
        return expected-edge[_HITS] > 2*sqrt(expected*(1.-p))

    def retention_order(self, *, sleeping=True, experiment="baseline"):
        """Return weakest first and the subset eligible for early recycling."""
        connected = set()
        # Rank individual nodes before charging dependent removals to the quota.
        strength, hits, trials = Counter(), Counter(), Counter()
        expected = Counter()
        youngest = {}
        for (src, _), row in self.rows.items():
            if row:
                connected.add(src)
                connected.update(row)
            for dst, edge in row.items():
                if not isinstance(edge, list):
                    continue
                if len(edge) > _CREATED and edge[_CREATED] > self.clock - DEVELOPMENT_TICKS:
                    # One temporary allowance per endpoint, independent of fanout.
                    born = edge[_CREATED]
                    if born > youngest.get(src, -1):
                        youngest[src] = born
                    if born > youngest.get(dst, -1):
                        youngest[dst] = born
                strength[src] += edge[_EC]
                strength[dst] += edge[_EC]
                if len(edge) > _HITS:
                    hits[src] += edge[_HITS]
                    trials[src] += edge[_TRIALS]
                    if sleeping and edge[_TRIALS]:
                        expected[src] += edge[_TRIALS]*self.chance_rate(dst)

        idle = set()
        if sleeping:
            referenced = {n for event in self.events.values() for n in event[::2]}
            idle = {i for i in self.last if i >= BASE
                    and self.clock - self.created[i] >= DEVELOPMENT_TICKS
                    and i not in connected and i not in referenced and i not in self.last_recall
                    and not self.use[i] and not self.activation_use[i]}

        # Optional sleep study. Ordinary workers leave all three switches off.
        length = sleeping and experiment in ('length', 'combined')
        opportunity = sleeping and experiment in ('opportunity', 'combined')
        redundant = set()
        if sleeping and experiment in ('redundancy', 'combined'):
            # Co-ending nested spans with the same sole adjacent successor.
            # Preserve both endpoints of each family and any independent evidence.
            families = defaultdict(list)
            for i, raw in self.chunks.items():
                row = self.rows.get((i,1))
                if not row or len(row) != 1 or not self.use[i]:
                    continue
                dst = next(iter(row))
                families[self.last[i], dst].append(i)
            for group in families.values():
                if len(group) < 3:
                    continue
                group.sort(key=lambda i: len(self.chunks[i]))
                longest = self.chunks[group[-1]]
                for i in group[1:-1]:
                    if self.activation_use[i] or not longest.endswith(self.chunks[i]):
                        continue
                    edge = next(iter(self.rows[i,1].values()))
                    immediate = edge[_HITS] if isinstance(edge,list) and len(edge)>_HITS else 0
                    if hits[i] <= immediate:
                        redundant.add(i)

        def node_priority(i):
            age = self.clock - self.created[i]
            priority = retention(self.activation_use[i], self.use[i]+strength[i],
                                 hits[i], trials[i], age, opportunities=self.use[i])
            width = len(self.chunks.get(i,b'')) if length else 0
            scale = 1. + 3. * width / (width + 64.)
            if sleeping:
                # Give repeated above-chance forecasts a bounded retention boost.
                repeats = max(0, self.use[i] - 1)
                maturity = repeats / (repeats + PRIOR_TRIALS)
                lift = max(0., hits[i] - expected[i]) / (hits[i] + expected[i] + PRIOR_TRIALS)
                priority += (1. - priority) * .25 * maturity * lift
                priority = sleep_priority(priority, age / scale)
                if opportunity and self.use[i] and self.use[i] <= 2 and i not in self.broken_events:
                    # Finite grace decays even when the pattern never recurs.
                    priority += (1.-priority)*.025*2.**(-age/DEVELOPMENT_TICKS)/(1.+trials[i])
            # Spend the stricter quota on unproven one-offs first.
            unproven = (sleeping and age >= 32 and self.use[i] <= 1
                        and not self.activation_use[i] and not strength[i]
                        and not hits[i] and i not in self.last_recall)
            # Pool expected hits over actual outgoing forecasts. Only rank
            # nodes by this signal, since overlapping forecasts are correlated.
            weak = sleeping and age >= 32 and trials[i] >= 8 and hits[i] < expected[i]
            if opportunity and self.use[i] and trials[i] < 2 and age < DEVELOPMENT_TICKS:
                unproven = False
            # Current activity and new incident links buy development time,
            # never prediction hits. Protection ends as the trace and link age.
            if i not in self.broken_events:
                activity = min(1., max(0., self.activity(i)))
                youth = 1. - (self.clock - youngest[i])/DEVELOPMENT_TICKS if i in youngest else 0.
                if activity or youth:
                    idle.discard(i)
                    priority += (1.-priority) * (.35*activity + .05*youth)
                    if activity >= .5 or youth >= .5:
                        unproven = False
                    if activity >= .5:
                        weak = False
            return (i not in idle, not weak, i not in redundant, not unproven, priority, -age, i)

        return sorted((i for i in self.last if i >= BASE), key=node_priority), idle

    def _drop_nodes(self, budget, *, sleeping=False):
        # index() already marks transitive failures in older checkpoints.
        drop = set(self.broken_events)
        idle = set()
        orphaned = len(drop)
        cascaded = 0
        if len(drop) < budget:
            order, idle = self.retention_order(sleeping=sleeping)
            # Temporary reverse lookup for this trim only. Both operands
            # must exist even for OR events. A shared descendant costs one slot.
            dependents = defaultdict(list)
            for node, event in self.events.items():
                if node in drop:
                    continue
                for child in event[:3:2]:
                    if child >= BASE:
                        dependents[child].append(node)
            for root in order:
                if len(drop) >= budget:
                    break
                if root in drop:
                    continue
                drop.add(root)
                pending = [root]
                # Finish the last cascade even if it exceeds the target.
                while pending:
                    for parent in dependents.get(pending.pop(), ()):
                        if parent not in drop:
                            drop.add(parent)
                            pending.append(parent)
                            cascaded += 1
                            if self.activation_use[parent] > 0:
                                self.stats['credited_cascade_losses'] += 1
        self.stats['orphaned_removed'] += orphaned
        self.stats['cascade_removed'] += cascaded
        self.stats['cascade_over_budget'] += max(0, len(drop) - budget)
        if sleeping:
            self.stats['idle_removed'] += len(drop & idle)
            self.stats['first_sleep_removed'] += len(drop.intersection(self.born))
        for i in drop:
            self.created.pop(i)
            self.last_recall.pop(i, None)
            self.avg_potential.pop(i, None)
            self.focus.pop(i, None)
            self.induced.pop(i, None)
            self.attenuation.pop(i, None)
            self.last.pop(i)
            self.use.pop(i, None)
            self.activation_use.pop(i, None)
            self.chunks.pop(i, None)
            event = self.events.pop(i, None)
            if event and len(event) == 4:
                self.stats['or_'+event[3]+'_removed'] += 1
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

    def sleep_edge_cuts(self, drop, edge_trim):
        """Rank one source at a time. Count cap losses before additional percentage losses."""
        by_source = defaultdict(list)
        for key in self.rows:
            if key[0] not in drop:
                by_source[key[0]].append(key)
        for keys in by_source.values():
            edges = []
            for key in keys:
                for dst, edge in self.rows[key].items():
                    if dst in drop:
                        continue
                    if unsupported(edge, key[1], self.clock) or self.below_chance(dst, edge):
                        # Stream these losses separately to avoid collecting
                        # millions of temporary deletion records during sleep.
                        continue
                    score = edge_usefulness(edge, key[1], self.clock)
                    if isinstance(edge, list) and len(edge) > _CREATED:
                        score = sleep_priority(score, self.clock - edge[_CREATED])
                    weak = (isinstance(edge, list) and len(edge) > _HITS
                            and self.clock-edge[_CREATED] >= 32 and edge[_TRIALS] >= 8
                            and edge[_HITS] < edge[_TRIALS]*self.chance_rate(dst))
                    edges.append((key, dst, score, weak))
            over = max(0, len(edges) - self.max_edges) if self.max_edges else 0
            count = max(over, round(len(edges) * (edge_trim / 100)))
            if count:
                edges.sort(key=lambda x: (not x[3], x[2], -x[0][1], -x[1]))
                for index, (key, dst, score, _) in enumerate(edges[:count]):
                    yield key, dst, index < over, score

    def sleep(self, *, pressure=False):
        """Bounded consolidation. No outcomes, gradients or reward labels."""
        self.stats['sleeps'] += 1
        self.stats['sleep_tested'] += sum(
            self.use[i] > 0 for i, source in self.born.items()
            if source in ('sleep_chunks', 'sleep_events', 'sleep_or'))

        # Batch-decay edge metadata before trimming.
        self.decay_edges(500)

        learned = len(self.chunks) + len(self.events)
        prior_pairs, prior_literals = self.pairs, self.literal
        drop = self._drop_nodes(max(1, int(learned * self.sleep_trim / 100)), sleeping=True)

        to_remove = set()
        cap_losses = credited_cap = credited_pct = 0
        rate = max(35., self.edge_trim) if pressure else self.edge_trim
        for key, dst, at_cap, _ in self.sleep_edge_cuts(drop, rate):
            to_remove.add((key, dst))
            cap_losses += at_cap
            edge = self.rows[key][dst]
            if isinstance(edge, list) and len(edge) > _USE and edge[_USE] > 0:
                if at_cap:
                    credited_cap += 1
                else:
                    credited_pct += 1
        self.stats['edges_cap_trimmed'] += cap_losses
        self.stats['credited_cap_trimmed'] += credited_cap
        self.stats['credited_pct_trimmed'] += credited_pct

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
                if unsupported(edge, lag, self.clock):
                    trimmed += 1
                    self.stats['unsupported_removed'] += 1
                    continue
                if self.below_chance(dst, edge):
                    trimmed += 1
                    self.stats['below_chance_removed'] += 1
                    continue
                kept[dst] = edge
                w = ew(edge)
                if w < self.form_threshold or src in self.broken_events or dst in self.broken_events:
                    continue
                if lag == 1 and (0 <= src < 256 or src in self.chunks) and 0 <= dst < 256:
                    raw = (bytes([src]) if 0 <= src < 256 else self.chunks[src]) + bytes([dst])
                    if len(raw) <= WIDTH and raw not in prior_literals:
                        candidates[raw] = max(candidates.get(raw,0.), formation_priority(edge, len(raw)-1, self.clock, self.chance_rate(dst)))
                        if (src, lag, dst) in self.read_pairs:
                            observed.add(raw)
                elif key+(dst,) not in prior_pairs:
                    candidates[key+(dst,)] = formation_priority(edge, lag, self.clock, self.chance_rate(dst))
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
        room = 0 if pressure else max(0, min(100, self.limit-len(self.last)))
        from .consolidation import consolidate, discover
        if not pressure:
            consolidate(self, candidates)
        # Rebuild after merging so proposals see only retained predictions.
        self.in_count = Counter()
        self.in_edges = defaultdict(set)
        for key, row in self.rows.items():
            for dst in row:
                self.in_count[dst] += 1
                self.in_edges[dst].add(key)
        room -= discover(self, room)
        for key in sorted(candidates, key=candidates.get, reverse=True)[:room]:
            self.promote(key, 'sleep_chunks' if isinstance(key, bytes) else 'sleep_events')
            if key in observed:
                self.stats['read_formed'] += 1
        self.novelty_paths = None
        self.memory.compact(self)
