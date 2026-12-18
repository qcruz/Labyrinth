"""Experimental byte shutter. Run on an isolated graph, never a text checkpoint."""
from .capacity import trim
from .shutter import cover
from .token_graph_world_model import TokenGraphWorldModel


class ByteGraph(TokenGraphWorldModel):
    alphabet = tuple(bytes([i]) for i in range(256))
    max_width = 32

    def __init__(self):
        super().__init__(context_window=2)
        self.register_prompt_tokens(self.alphabet)

    def matches(self, data, start):
        """All known scales at this offset, including overlapping matches."""
        for end in range(start+1, min(start+self.max_width, len(data))+1):
            chunk = data[start:end]
            if chunk in self.vocab:
                yield chunk

    def shutter(self, data):
        """Shortest lossless cover of one input frame. Prefer longer ties."""
        if not isinstance(data, bytes):
            raise TypeError("Expected a byte frame")
        yield from cover(data, self.matches)

    def ingest(self, data):
        chunks = list(self.shutter(data))
        if chunks:
            # Keep graph statistics only. No per-exposure positional postings.
            self.observe_sequence(chunks, index_sequence=False)
        for left, right in zip(chunks, chunks[1:]):
            edge = self._edges.get((self.vocab[left], self.vocab[right]))
            if edge is None:
                continue
            # Ordinary co-occurrence is symmetric. Field 7 counts forward adjacency.
            if len(edge) == 7:
                edge.append(0)
            edge[7] += 1
        return len(chunks)

    def consolidate_bytes(self, limit=0, max_new=None, min_hits=4):
        if limit and limit < len(self.alphabet):
            raise ValueError("Byte graph requires all 256 byte nodes")
        candidates = {}
        for (a, b), edge in self._edges.items():
            if len(edge) <= 7 or edge[7] < min_hits:
                continue
            chunk = self.reverse_vocab[a] + self.reverse_vocab[b]
            if len(chunk) <= self.max_width and chunk not in self.vocab:
                # Each observed pair saves one symbol. Charge for its byte label.
                gain = edge[7] * edge[3] - len(chunk)
                if gain > 0:
                    candidates[chunk] = max(candidates.get(chunk, 0), gain)
            edge[7] = 0
        chosen = sorted(candidates, key=lambda c: (-candidates[c], c))[:max_new]
        created = 0
        for chunk in chosen:
            i = self._get_or_create(chunk)
            if i is None:
                break
            created += 1
            self._node_recency[i] = 1.0
            self._compound_tokens.add(chunk)
        stats = trim(self, limit, protected=self.alphabet)
        return dict(created=created, **stats)
