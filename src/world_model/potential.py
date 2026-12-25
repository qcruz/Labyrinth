"""Graph-only learner. One clock tick per byte, control or internal event."""
from collections import Counter, defaultdict
from math import exp, log
from random import Random
from .activation_tail import ActivationTail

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
)
CONTROLS.update({-i: name for i, name in enumerate(EXTRA, 5)})
CONTROL_ID = {v:k for k,v in CONTROLS.items()}
CONTROL_ID['clearText'] = CLEAR

# Keep old control IDs valid in saved edges and associative compounds.
CONTROL_GROUPS = {
    'Broad': ('scan', 'spread', 'gate', 'promoteRandom'),
    'Sequence': ('focusSpan', 'decompose', 'writeText', 'writeSequence', 'writeTop'),
    'Byte': ('isolate', 'firstByte', 'lastByte', 'writeByte', 'selectRandom'),
    'Buffer': ('appendText', 'backspace', 'frontHalf', 'backHalf', 'clear', 'submit'),
}
ACTIVE_CONTROLS = tuple(CONTROL_ID[name] for group in CONTROL_GROUPS.values() for name in group)
INACTIVE_CONTROLS = frozenset(CONTROLS).difference(ACTIVE_CONTROLS)
WRITERS = frozenset(CONTROL_ID[name] for name in (
    'writeTop', 'writeSequence', 'appendText', 'writeByte', 'selectRandom',
    'readActivation', 'readFiltered', 'writePivot', 'query_rank', 'joinText',
    'joinTop', 'prependText', 'space', 'lineBreak'))
BASE = 260
WINDOW = 6
WIDTH = 32
FORM_THRESHOLD = 4  # co-occurrences before compound node forms

# Rich edge fields: [weight, activation_center, connection_strength, edge_activation]
_EW = 0  # weight (accumulated co-occurrence count)
_EAC = 1  # activation_center (source activation level when edge formed/reinforced)
_EC = 2  # connection_strength (confirmed prediction count)
_EA = 3  # edge_activation (current firing level, decays at node activation rate)


def ew(edge):
    """Extract weight from an edge value (list or legacy int)."""
    return edge[_EW] if isinstance(edge, list) else float(edge)


def _pressure_fn(size, limit):
    """Re-export capacity.pressure for activation_tail without circular import."""
    from .capacity import pressure
    return pressure(size, limit)


def _row_total(row):
    """Sum of weights in a row."""
    return sum(ew(e) for e in row.values())


class PotentialGraph:
    def __init__(self, limit=46000, edge_limit=1200000, edge_cap=2048,
                 exploration=.5, spontaneous=.15, seed=None, half_life=16,
                 form_threshold=FORM_THRESHOLD, sleep_trim=0.5):
        self.limit, self.edge_limit, self.edge_cap = limit, edge_limit, edge_cap
        self.max_edges = edge_cap  # per-node incoming edge cap, adjustable
        self.exploration, self.spontaneous = exploration, spontaneous
        self.form_threshold = form_threshold
        self.sleep_trim = sleep_trim
        self.random = Random(seed)
        self.memory = ActivationTail(half_life)
        self.clock = self.links = 0
        self.next_id = BASE
        self.last = dict.fromkeys(range(BASE), 0)
        self.last.update(dict.fromkeys(CONTROLS, 0))
        self.use = Counter()
        self.rows = defaultdict(dict)  # (source, lag) -> {dest: [w, r, cs, ea]}
        self.in_count = Counter()     # dest -> total incoming edge count
        self.in_edges = defaultdict(set)  # dest -> {(source, lag), ...} reverse index
        self.focus = {}
        self._sources = {}   # node -> clock tick of last activation
        self._tick_active = []  # nodes activated this tick
        self.chunks = {}  # id -> literal bytes
        self.events = {}  # id -> (source, distance, destination)
        self.stats = Counter()
        self.born = {}
        self.tail = b''
        self.previous_input = None
        self.avg_potential = {}  # EMA of raw potential per node
        # Diagnostics only. Never use provenance in selection or edge weights.
        self.read_pairs = set()
        self.index()

    def index(self):
        self.literal = {raw: i for i, raw in self.chunks.items()}
        self.pairs = {key: i for i, key in self.events.items()}

    def _source_horizon(self):
        """Max lookback ticks: where activation decays below 0.1% of peak."""
        d = self.memory.decay
        if d > 0 and d < 1:
            return max(1, int(log(0.001) / log(d)))
        return 1

    def boundary(self):
        self.memory.clear()
        self.focus = {}
        self._sources.clear()
        self._tick_active = []
        self.tail = b''
        self.previous_input = None

    def label(self, i):
        if i in CONTROLS:
            return '<' + CONTROLS[i] + '>'
        if i in self.events:
            return 'event ' + str(self.events[i])
        return repr(bytes([i]) if 0 <= i < 256 else self.chunks[i])

    _LAG_FUZZ = 3  # edges within ±3 lags of an existing edge reinforce it

    def connect(self, source, distance, dest):
        if source == dest:
            return  # no self-edges
        # Get source activation level for the activation_center field.
        src_act = 0.0
        if self.memory.half_life and source in self.memory.slot:
            src_act = float(self.memory.activation[self.memory.slot[source]])

        # Fuzzy dedup: check if source→dest already exists within ±LAG_FUZZ.
        existing_row = None
        existing_lag = None
        for dl in range(-self._LAG_FUZZ, self._LAG_FUZZ + 1):
            check_lag = distance + dl
            if check_lag < 1:
                continue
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
            if edge[_EW] == self.form_threshold:
                self._try_form(source, existing_lag, dest)
        else:
            # New edge. Enforce incoming edge cap on dest.
            if self.max_edges and self.in_count[dest] >= self.max_edges:
                self._evict_weakest_incoming(dest)
            row = self.rows[source, distance]
            row[dest] = [1.0, max(src_act, 0.01), 0.0, 1.0]
            self.links += 1
            self.in_count[dest] += 1
            self.in_edges[dest].add((source, distance))

    def _evict_weakest_incoming(self, dest):
        """Remove the weakest incoming edge to dest using reverse index."""
        weakest_key = None
        weakest_strength = float('inf')
        for key in self.in_edges.get(dest, ()):
            row = self.rows.get(key)
            if row and dest in row:
                edge = row[dest]
                s = (edge[_EW] + edge[_EC]) if isinstance(edge, list) else float(edge)
                if s < weakest_strength:
                    weakest_strength = s
                    weakest_key = key
        if weakest_key is not None:
            del self.rows[weakest_key][dest]
            if not self.rows[weakest_key]:
                del self.rows[weakest_key]
            self.links -= 1
            self.in_count[dest] -= 1
            self.in_edges[dest].discard(weakest_key)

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
        elif self.random.random() < 1.0 / distance:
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
        self.last[i] = self.clock
        self.born[i] = source
        self.stats['formed'] += 1
        self.stats[source] += 1

    def activate(self, i, external=False):
        self.clock += 1
        if self.focus:
            self.focus = {n:w*.88 for n,w in self.focus.items() if abs(w)>.02}
        active = [i]
        # The alphabet already exists. Allocate a new adjacent pair once,
        # only within a continuous external observation.
        if external and self.previous_input is not None:
            pair = bytes((self.previous_input, i))
            if pair not in self.literal and len(self.last) < self.limit:
                self.promote(pair, 'input_pairs')
                self.stats['read_formed'] += 1
        self.previous_input = i if external else None
        if 0 <= i < 256:
            self.tail = (self.tail + bytes([i]))[-WIDTH:]
            for size in range(len(self.tail), 1, -1):
                chunk = self.literal.get(self.tail[-size:])
                if chunk is not None:
                    active.append(chunk)
                    break
        else:
            self.tail = b''
        # A lagged pair is an event, never a literal string or executable command.
        # Find the closest matching event using source recency from _sources.
        best_event = None
        best_lag = 0
        for src, src_tick in self._sources.items():
            lag = self.clock - src_tick
            if lag < 1:
                continue
            if best_event is not None and lag >= best_lag:
                continue
            event = self.pairs.get((src, lag, i))
            if event is not None:
                best_event = event
                best_lag = lag
        if best_event is not None:
            active.append(best_event)
        # When a chunk covers the current byte, only the chunk receives
        # incoming edges — the raw byte still enters _sources as a source.
        has_chunk = len(active) > 1 and active[1] in self.chunks
        for dest in active:
            self.last[dest] = self.clock
            self.use[dest] += 1
            if has_chunk and dest == i and i != active[1]:
                continue  # chunk absorbs inbound edges
            # Predict a literal compound at its START. It becomes a source
            # only when its final byte has actually been observed.
            offset = len(self.chunks[dest])-1 if dest in self.chunks else 0
            for src, src_tick in self._sources.items():
                lag = self.clock - src_tick - offset
                if lag < 1:
                    continue
                self.connect(src, lag, dest)
                if external and dest < BASE and dest in self.rows[src, lag]:
                    self.read_pairs.add((src, lag, dest))
        # Update sources with this tick's activations, then prune stale entries.
        for node in active:
            self._sources[node] = self.clock
        self._tick_active = active
        if self.memory.half_life:
            self.memory.step(self)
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
        """Phase-aligned votes from recent sources, weighted by lag."""
        scores = defaultdict(float)
        for src, src_tick in self._sources.items():
            lag = self.clock - src_tick
            if lag < 1:
                continue
            # Fuzzy lag matching: check ±3.
            merged = {}
            for dl in range(-3, 4):
                check_lag = lag + dl
                if check_lag < 1:
                    continue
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
        for node, value in self.focus.items():
            if node in self.last:
                if value < 0:
                    scores[node] *= max(0., 1+value)
                else:
                    scores[node] += value
        return scores

    def select(self, blocked=()):
        if self.memory.half_life and self._sources:
            scores = self.memory.candidates(self, blocked, INACTIVE_CONTROLS, ACTIVE_CONTROLS)
        else:
            scores = self.potentials()
        # Only actionable nodes: controls (256-275) and raw bytes (0-255).
        # Chunks/events contribute to forward potential but are never selected.
        scores = {i: v for i, v in scores.items() if i < BASE}
        for i in INACTIVE_CONTROLS:
            scores.pop(i, None)
        for i in blocked:
            scores.pop(i, None)
        if not scores:
            scores = {self.random.randrange(256): 1.0}

        # Tie-breaking only — the graph structure determines the winner.
        # Exploration noise is already in the scores from candidates().
        for i in scores:
            scores[i] += self.random.random() * 1e-8
        return max(scores, key=scores.get)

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
        if control == WRITE_SEQUENCE and buffer:
            # Use the buffer suffix as context, without replaying it into memory.
            continuation = Counter()
            for lag, byte in enumerate(reversed(buffer[-WINDOW:]), 1):
                row = self.rows.get((byte, lag))
                if row:
                    total = _row_total(row)
                    if total > 0:
                        for dest, edge in row.items():
                            if 0 <= dest < 256 or dest in self.chunks:
                                continuation[dest] += ew(edge) / (total * lag**.5)
            if continuation:
                scores = continuation
        choices = [n for n in scores if 0 <= n < 256 or n in self.chunks]
        if not choices:
            return self.recent_literal()
        i = max(choices, key=scores.get)
        return self.chunks[i] if i in self.chunks else bytes([i])

    def fire(self, i):
        """Internal targets change graph activity only. Reader owns text output."""
        self.stats['actions'] += 1
        if i in self.chunks:
            self.tail = b''
            for byte in self.chunks[i]:
                self.activate(byte)
            return
        self.activate(i)
        if i in CONTROLS:
            self.stats[CONTROLS[i]] += 1

    def sleep(self):
        """Bounded consolidation. No outcomes, gradients or reward labels."""
        self.stats['sleeps'] += 1
        self.stats['sleep_tested'] += sum(
            self.use[i] > 0 for i, source in self.born.items()
            if source in ('sleep_chunks', 'sleep_events'))

        # Batch-decay edge metadata before trimming.
        self.decay_edges(1000)

        # Half a percent of learned nodes. Keep the constituents of live
        # associations intact. Nodes with high connection strength (confirmed
        # predictions across their edges) are retained — they represent
        # reliable compression patterns.
        referenced = set()
        for src, _, dst in self.events.values():
            referenced.update((src, dst))
        # Compute total connection strength per node (src + dst edges).
        node_cs = defaultdict(float)
        node_edges = defaultdict(int)
        for (src, _), row in self.rows.items():
            for dst, edge in row.items():
                cs = edge[_EC] if isinstance(edge, list) else 0.0
                node_cs[src] += cs
                node_cs[dst] += cs
                node_edges[src] += 1
                node_edges[dst] += 1
        learned = len(self.chunks) + len(self.events)
        eligible = (i for i in self.last if i >= BASE and i not in referenced)
        budget = max(1, int(learned * self.sleep_trim / 100))
        # Retain nodes with high use + connection strength + edge count.
        drop = set(sorted(eligible, key=lambda i: (self.use[i] + node_cs[i] + node_edges[i], i))[:budget])
        for i in drop:
            self.focus.pop(i, None)
            self.last.pop(i)
            self.use.pop(i, None)
            self.chunks.pop(i, None)
            self.events.pop(i, None)
            self.born.pop(i, None)
        for node in drop:
            self._sources.pop(node, None)

        # Per-node percentile edge trimming: each source node loses its
        # least-activated edges every cycle, freeing budget for new connections.
        # Activation count = co-occurrence weight + spread fire count.
        from collections import defaultdict as _dd
        node_edges = _dd(list)  # src -> [(key, dst, activation_count)]
        for key, row in self.rows.items():
            src = key[0]
            if src in drop:
                continue
            for dst, edge in row.items():
                if dst not in drop:
                    act = edge[_EW] + edge[_EC] if isinstance(edge, list) else float(edge)
                    node_edges[src].append((key, dst, act))

        trim_rate = self.sleep_trim / 100
        to_remove = set()
        for src, edges in node_edges.items():
            n_pct = max(1, int(len(edges) * trim_rate))
            n_over = max(0, len(edges) - self.max_edges) if self.max_edges else 0
            n_trim = max(n_pct, n_over)
            edges.sort(key=lambda x: x[2])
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
                if w < 4:
                    continue
                if lag == 1 and (0 <= src < 256 or src in self.chunks) and 0 <= dst < 256:
                    raw = (bytes([src]) if 0 <= src < 256 else self.chunks[src]) + bytes([dst])
                    if len(raw) <= WIDTH and raw not in self.literal:
                        candidates[raw] = w/len(raw)
                        if (src, lag, dst) in self.read_pairs:
                            observed.add(raw)
                elif dst < BASE and key+(dst,) not in self.pairs:
                    candidates[key+(dst,)] = w/(lag+1)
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
        room = max(0, min(200, self.limit-len(self.last)))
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
        self.index()
        self.memory.compact(self)
