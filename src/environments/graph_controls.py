"""Text controls for both graph readers. No answer access or tool dispatch."""
from collections import Counter, deque
from . import text_edits
from src.world_model.potential import (CONTROL_ID as ID, CONTROLS, WRITERS, WINDOW,
    WRITE_TOP, WRITE_SEQUENCE, WRITE_TEXT, APPEND_TEXT, CLEAR, ERASE,
    WRITE_BYTE, DECOMPOSE, FIRST_BYTE, LAST_BYTE, ISOLATE, SCAN, SUBMIT, ew)

EDITS = {ID[k[1:-1]]: k for k in text_edits.EDITS}
STAGE_OPS = {ID['focusSpan'], WRITE_TEXT, DECOMPOSE, FIRST_BYTE, LAST_BYTE, ISOLATE}
MODIFY = WRITERS | STAGE_OPS | set(EDITS) | {CLEAR}
NEED_DRAFT = {ID[k] for k in ('clear','backspace','frontHalf','backHalf','upperText','lowerText',
    'capitalizeText','absorb','absorbWeak','joinTop','joinText','prependText')}
NEED_STAGE = {APPEND_TEXT, ID['joinText'], ID['prependText']}


def literal(g, n):
    if 0 <= n < 256:
        return bytes([n])
    return g.chunks.get(n, b'')


def parts(g, root):
    """Expand nested associations in order, never interpreting controls."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n in g.events:
            a, _, b = g.events[n]
            stack.extend((b, a))
        else:
            yield from literal(g, n)


def fanout(g, seeds, distances=(1,)):
    weight, support = Counter(), Counter()
    for src in dict.fromkeys(seeds):
        seen = set()
        for d in distances:
            row = g.rows.get((src,d), {})
            for dst, edge in row.items():
                if 0 <= dst < 256 or dst in g.chunks:
                    weight[dst] += ew(edge) / d
                    seen.add(dst)
        support.update(seen)
    return weight, support


def route(g, start, end):
    queue = deque([[start]])
    seen = {start}
    while queue and len(seen) <= 512:
        path = queue.popleft()
        if path[-1] == end:
            return Counter(path)
        row = g.rows.get((path[-1],1), {})
        ranked = sorted(row.items(), key=lambda x: ew(x[1]), reverse=True)[:16]
        for dst, _ in ranked:
            if dst not in seen and literal(g, dst):
                seen.add(dst)
                queue.append(path + [dst])
    return Counter()


def query(reader, name):
    """Return literal activation weights, never executable operations."""
    g = reader.graph
    draft = bytes(reader.buffer) or reader.staged or reader.raw
    # Compare graph IDs as integers. Compound IDs exceed the byte range.
    seeds = tuple(draft[-WINDOW:])
    scores = Counter({i:w for i,w in g.potentials().items() if literal(g,i)})
    active = [i for i,_ in scores.most_common(16)] or list(dict.fromkeys(seeds))
    if not active:
        return Counter()
    if name == 'optionState':
        return Counter(reader.options)
    if name == 'query_backward':
        anchor = seeds[-1] if seeds else active[0]
        return Counter({a:ew(row[anchor]) for (a,d),row in g.rows.items()
                        if d == 1 and anchor in row and literal(g,a)})
    if name == 'query_forward':
        return fanout(g,seeds[-1:])[0]
    if name in ('recallSuffix','query_sequence'):
        seq = reader.raw if name == 'recallSuffix' else draft
        for size in range(min(32,len(seq)),1,-1):
            src = g.literal.get(seq[-size:])
            if src is not None:
                nxt = fanout(g,[src])[0]
                if nxt:
                    return nxt
        votes = Counter()
        for lag,src in enumerate(reversed(seq[-WINDOW:]),1):
            votes.update(fanout(g,[src],(lag,))[0])
        return votes
    if name == 'bridge':
        return route(g, active[0], active[-1])
    if name == 'readActivation':
        return scores
    if name in ('gate','contrast'):
        mean = sum(scores.values())/max(1,len(scores))
        return Counter({n:v for n,v in scores.items() if v>=mean}) if name=='gate' else Counter(
            {n:v if v>=mean else v*.25 for n,v in scores.items()})
    if name == 'spread':
        return fanout(g,active[:4])[0]
    if name in ('query_direct','query_rank','query_edge','probe','query_compare','rephrase','writePivot'):
        votes, support = fanout(g, seeds, range(1,WINDOW+1) if name=='query_edge' else (1,))
        if name == 'probe':
            return fanout(g,[i for i,_ in votes.most_common(8)])[0]
        if name in ('rephrase','query_compare','writePivot'):
            if name=='writePivot':
                return support
            return Counter({i:v for i,v in votes.items() if support[i]>=2 and
                            (name!='rephrase' or i not in seeds)})
        return votes
    votes, support = fanout(g,active)
    if name == 'readFiltered':
        return Counter({n:v for n,v in votes.items() if support[n]>=2})
    if name == 'converge':
        return Counter({n:v*support[n] for n,v in votes.items()})
    degree = Counter({n:support[n] for n in active})
    if name == 'sortByEdge':
        return degree
    if name == 'cluster':
        return Counter({n:scores[n]*(1+degree[n]) for n in active})
    if name == 'consensus':
        return Counter({n:scores[n] for n in active if degree[n]>=max(1,sum(degree.values())/len(active))})
    if name == 'equilibrate':
        return Counter({n:votes[n]/max(1,degree[n]) for n in active})
    if name == 'histogram':
        return Counter({n:sum(v<=votes[n] for v in (votes[k] for k in active))/len(active)
                        for n in active})
    if name == 'refine':
        mean = sum(votes.values())/max(1,len(votes))
        return Counter({n:v for n,v in votes.items() if v>=mean})
    raise ValueError(name)


class BufferControls:
    def reset_controls(self):
        self.staged = b''
        self.undo = deque(maxlen=10)
        self.graph.focus.clear()

    def blocked(self):
        return set()  # All controls always selectable; they fail silently if prerequisites aren't met

    def _active_literals(self):
        g = self.graph
        return {n: float(g.memory.activation[idx]) for n in g._sources
                if literal(g, n) and (idx := g.memory.slot.get(n)) is not None
                and g.memory.activation[idx] > 0}

    def apply(self, i):
        """Resolve against the pre-action state. Return bytes to append."""
        g = self.graph
        name = CONTROLS[i]
        self.recall = ()
        if i in MODIFY:
            self.undo.append((bytes(self.buffer), self.staged))
        if name == 'focusSpan':
            # Uniform byte endpoint. Use the longest known local suffix, with
            # one raw byte as fallback. Never look at the environment answer.
            if self.raw:
                end = g.random.randrange(1, len(self.raw)+1)
                for start in range(max(0, end-8), end):
                    span = self.raw[start:end]
                    node = span[0] if len(span)==1 else g.literal.get(span)
                    if node is not None:
                        self.staged = span
                        g.focus = {node: 1.}
                        self.recall = (node,)
                        break
        elif i == WRITE_TEXT:
            self.staged = g.write_candidate(i,self.buffer)
        elif i == APPEND_TEXT:
            data,self.staged = self.staged,b''
            return data
        elif i == WRITE_SEQUENCE:
            return g.write_candidate(i,self.buffer)
        elif i == WRITE_TOP:
            return g.write_candidate(i,self.buffer)
        elif i in (DECOMPOSE, FIRST_BYTE, LAST_BYTE, ISOLATE, WRITE_BYTE):
            raw = self.staged
            if not raw:
                event = next((n for n in reversed(g._tick_active) if n in g.events), None)
                if event is not None:
                    raw = bytes(parts(g, event))
            raw = raw or g.recent_literal()
            if not raw:
                return b''
            if i == WRITE_BYTE:
                if self.staged:
                    return self.staged[:1]
                weights = g.potentials()
                return bytes([max(dict.fromkeys(raw), key=lambda b: weights.get(b,0))])
            if i == DECOMPOSE:
                self.staged = raw
            elif i == FIRST_BYTE:
                self.staged = raw[:1]
            elif i == LAST_BYTE:
                self.staged = raw[-1:]
            else:
                self.staged = bytes([g.random.choice(raw)])
            if i == ISOLATE:
                g.suppress_sources(set(raw).difference(self.staged))
            self.recall = tuple(dict.fromkeys(self.staged))
            # Retain an explicit staging hint for writeText.
            g.focus = dict.fromkeys(self.staged,1.)
        elif name in ('frontHalf', 'backHalf'):
            mid = -(-len(self.buffer) // 2)  # ceiling division
            if name == 'frontHalf':
                del self.buffer[mid:]
            else:
                del self.buffer[:mid]
        elif i == CLEAR:
            self.buffer.clear()
            self.staged = b''
            g.focus.clear()
        elif name == 'rewind':
            if self.undo:
                self.buffer[:], self.staged = self.undo.pop()
        elif i in EDITS:
            if i == ERASE:
                del self.buffer[-1:]
            elif name in ('joinText','prependText'):
                data,self.staged = self.staged,b''
                if name == 'joinText':
                    return data
                self.buffer[:0] = data
            elif name == 'joinTop':
                return g.write_candidate(WRITE_TOP,self.buffer)
            elif name == 'space':
                return b' '
            elif name == 'lineBreak':
                return b'\n'
            else:
                text = self.buffer.decode('utf8','surrogateescape')
                self.buffer[:] = text_edits.edit(EDITS[i],text).encode('utf8','surrogateescape')
        elif name in ('absorb','absorbWeak'):
            if name == 'absorb':
                for byte in self.buffer:
                    g.activate(byte)
            g.focus = dict.fromkeys(self.buffer, .1 if name=='absorbWeak' else 1.)
        elif name == 'selectRandom':
            scores = g.potentials()
            pool = sorted((n for n in scores if 0 <= n < 256 and scores[n] > 0),
                          key=scores.get, reverse=True)
            if not pool:
                return self.raw[-1:]
            return bytes([g.random.choice(pool[:max(8, len(pool)//4)])])
        elif name in ('promoteRandom', 'gate', 'spread'):
            active = self._active_literals()
            if not g.memory.half_life:
                active = {n: v for n, v in g.potentials().items() if literal(g,n) and v > 0}
            if not active:
                return b''
            if name == 'gate':
                mean = sum(active.values()) / len(active)
                g.suppress_sources([n for n, v in active.items() if v < mean])
                ranked = Counter({n:v for n,v in active.items() if v >= mean}).most_common(32)
            elif name == 'spread':
                # A bounded one-hop recall, ranked by the graph's current
                # potential among literal neighbors of the strongest sources.
                seeds = Counter(active).most_common(4)
                neighbors, _ = fanout(g, [n for n, _ in seeds], range(1, WINDOW+1))
                scores = g.potentials()
                ranked = Counter({n:scores[n] for n in neighbors
                                  if scores.get(n, 0) > 0}).most_common(8)
                self.recall = tuple(n for n, _ in ranked)
            else:
                pick = g.random.choice(list(active))
                ranked = [(pick, 1.)]
                self.recall = (pick,)
            g.focus = dict(ranked)
        elif name in ('suppress','suppressContext','dampen'):
            context = self.options if name == 'suppress' else self.raw
            g.focus = {n:-.5 if name=='dampen' else -1. for n in g.potentials()
                       if literal(g,n) and (name=='dampen' or literal(g,n) in context)}
        elif i not in (SCAN,SUBMIT):
            ranked = [(n,v) for n,v in query(self,name).most_common(32) if v>0]
            if name in ('readActivation','readFiltered','writePivot','query_rank'):
                if name in ('readActivation','readFiltered'):
                    self.buffer.clear()
                    if ranked:
                        ranked = [(n,v) for n,v in ranked if v>=.65*ranked[0][1]]
                limit = {'writePivot':1,'query_rank':5}.get(name,32)
                return b''.join(literal(g,n) for n,_ in ranked[:limit])
            scale = max(1.,ranked[0][1]) if ranked else 1.
            g.focus = {n:v/scale for n,v in ranked}
        return b''
