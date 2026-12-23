"""Byte segmentation over the same nodes and edges as the control environment."""
from collections import Counter, deque


def cover(data, matches):
    """Fewest symbols covering this frame, preferring longer ties."""
    costs = [0] * (len(data) + 1)
    picks = {}
    for pos in reversed(range(len(data))):
        chunk = min(matches(data, pos), key=lambda c: (costs[pos+len(c)], -len(c)))
        costs[pos] = 1 + costs[pos+len(chunk)]
        picks[pos] = chunk
    pos = 0
    while pos < len(data):
        yield picks[pos]
        pos += len(picks[pos])


def label(raw):
    # Keep displayable chunks readable and reserve a namespace for incomplete UTF-8.
    text = raw.decode('utf8', errors='replace')
    if (text.encode() != raw or not text.isprintable() or text.startswith(('«', '\ue000'))):
        return '\ue000' + raw.hex()
    return text


def raw_bytes(name):
    return bytes.fromhex(name[1:]) if name.startswith('\ue000') else name.encode()


class Shutter:
    """Derived matching index. Learned chunks and adjacency counts live in the graph."""
    alphabet = {label(bytes([i])) for i in range(256)}

    def __init__(self, wm, counts=None):
        self.counts = Counter(counts or {})
        self.refresh(wm)

    def refresh(self, wm):
        wm._compound_tokens.intersection_update(wm.vocab)
        self.names = {raw_bytes(t): t for t in self.alphabet | wm._compound_tokens}
        self.widths = sorted(set(map(len, self.names)))

    def matches(self, data, pos):
        for size in self.widths:
            if pos + size > len(data):
                break
            chunk = data[pos:pos+size]
            if chunk in self.names:
                yield chunk

    def segment(self, tokens):
        data = tokens if isinstance(tokens, bytes) else ' '.join(tokens).encode('utf8')
        for i in range(0, len(data), 512):
            yield [self.names[b] for b in cover(data[i:i+512], self.matches)]

    def learn(self, wm, tokens, *, preceding=None):
        if not self.alphabet.issubset(wm.vocab):
            wm.register_prompt_tokens(sorted(self.alphabet))
        for chunks in self.segment(tokens):
            wm.observe_sequence(chunks, index_sequence=False)
            self.counts['bytes'] += sum(len(raw_bytes(t)) for t in chunks)
            self.counts['symbols'] += len(chunks)
            if preceding and len(preceding) % 512 and chunks:
                # Link a split question across submission without replaying its prompt.
                tail = preceding[-(len(preceding) % 512):]
                previous = next(self.segment(tail))[-1]
                wm.observe_sequence([previous, chunks[0]], index_sequence=False)
                chunks = [previous, *chunks]
                preceding = None
            for a, b in zip(chunks, chunks[1:]):
                edge = wm._edges.get((wm.vocab.get(a), wm.vocab.get(b)))
                if edge is None:
                    continue
                if len(edge) == 7:
                    edge.append(0)
                if len(edge) == 8:
                    edge.append(self.counts['bytes'])
                edge[7] += 1
                edge[8] = self.counts['bytes']

    def activate(self, wm, tokens):
        # Share the activation bands with literal tokens. Keep the latter directly readable.
        # Full-frame learning, bounded direct activation for per-action simulations.
        recent = deque((c for frame in self.segment(tokens) for c in frame), maxlen=8)
        for distance, name in enumerate(reversed(recent)):
            i = wm.vocab.get(name)
            if i is not None:
                wm._ctx_activation[i] = max(wm._ctx_activation.get(i, 0), 0.6 * 0.97**distance)
                wm._ctx_activation_count[i] = wm._ctx_activation_count.get(i, 0) + 1

    def consolidate(self, wm, pressure=0.):
        new = {}
        for (a, b), edge in wm._edges.items():
            if len(edge) < 8 or edge[7] < 4:
                continue
            chunk = raw_bytes(wm.reverse_vocab[a]) + raw_bytes(wm.reverse_vocab[b])
            # Control pre-teaching advances graph time between training and sleep.
            # Age directed evidence only on byte exposure, with a 1 MB half-life.
            age = self.counts['bytes'] - edge[8] if len(edge) > 8 else 0
            support = edge[7] * 0.5**(age / 1_000_000)
            if len(chunk) <= 32 and support > len(chunk) * (1 + pressure) and chunk not in self.names:
                name = label(chunk)
                new[name] = new.get(name, 0) + support / len(chunk)
            edge[7] = 0
        before = len(wm.vocab)
        promoted = 0
        for token in sorted(new, key=lambda t: (-new[t], t)):
            i = wm._get_or_create(token)
            if i is None:
                continue
            promoted += 1
            wm._node_recency[i] = 1.0
            wm._compound_tokens.add(token)
        self.counts['promotions'] += promoted
        self.refresh(wm)
        return dict(recompose_compounds_created=promoted, recompose_nodes_created=len(wm.vocab)-before)
