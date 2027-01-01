"""Internal graph impulses shared by training and sandbox. No prompt access."""
from collections import Counter
from src.world_model.potential import (CONTROL_ID as ID, CONTROLS, ACTIVE_CONTROLS,
                                       WINDOW, edge_weight)

CAP = 32
BANDS = {'scanOlder': (0., .5), 'scan': (.5, .8), 'scanNewer': (.8, 1.)}


def literal(g, n):
    return bytes([n]) if 0 <= n < 256 else g.chunks.get(n, b'')


def neighbors(g, seeds, backward=False):
    """Sum reliable, short links. Count distinct sources for convergence."""
    weights, counts = Counter(), Counter()
    for seed in set(seeds):
        seen = set()
        if backward:
            edges = ((src, lag, edge)
                     for src, lag in g.in_edges.get(seed, ()) if lag <= WINDOW
                     if (edge := g.rows.get((src, lag), {}).get(seed)) is not None)
        else:
            edges = ((dst, lag, edge) for lag in range(1, WINDOW+1)
                     for dst, edge in g.rows.get((seed, lag), {}).items())
        for node, lag, edge in edges:
            if node in ACTIVE_CONTROLS or literal(g, node) or (node in g.events and node not in g.broken_events):
                strength = edge_weight(edge)
                weights[node] += strength / (1. + strength) / lag
                seen.add(node)
        counts.update(seen)
    return Counter({n:v/(1.+v) for n,v in weights.items()}), counts


class BufferControls:
    def reset_controls(self):
        self.graph.focus.clear()
        self.graph.induced.clear()
        self.graph.attenuation.clear()
        self.graph.memory._base = None

    def blocked(self):
        blocked = set()
        if not self.buffer:
            blocked.update(('backspace', 'clear'))
            blocked.update(('appendConnected','appendPrevious','boostOutput','suppressOutput',
                            'spreadForward','spreadBackward','decompose','compose','isolate'))
        if len(self.buffer) < 2:
            blocked.update(('keepFirst','keepLast','removeFirst','reverse','compose','converge'))
        elif len(set(self.buffer)) < 2:
            blocked.update(('converge','reverse'))
        if not self.graph.chunks:
            blocked.update(('appendCompound','appendActiveCompound'))
        return {ID[n] for n in blocked}

    def _active(self):
        g = self.graph
        return {n:a for n in g._sources.keys() | g.induced.keys()
                if (literal(g,n) or (n in g.events and n not in g.broken_events))
                and (a := g.activity(n)) > 0}

    def _seeds(self):
        seeds = set(bytes(self.buffer))
        node = self.graph.literal.get(bytes(self.buffer))
        if node is not None:
            seeds.add(node)
        return seeds

    def _write(self, name):
        g = self.graph
        if name == 'appendRecent':
            # Direct graph activations include emitted bytes, never induced recall.
            return max((b for b in range(256) if g.use[b]), key=g.last.get, default=None)
        if name in ('appendConnected', 'appendPrevious'):
            votes, _ = neighbors(g, self._seeds(), name == 'appendPrevious')
            ranks = {n:v for n,v in votes.items() if literal(g,n)}
        elif name in ('appendActive', 'appendActiveCompound', 'appendRandom'):
            active = self._active()
            ranks = {n:v for n,v in active.items()
                     if (n in g.chunks if name == 'appendActiveCompound' else 0 <= n < 256)}
            if ranks and name == 'appendRandom':
                return g.random.choice(sorted(ranks))
        elif name == 'appendOldest':
            return self._oldest(literals=True)
        else:
            scores = g.potentials()
            if name == 'appendNovel':
                from src.world_model.novelty import effective_novelty, retrieval_novelty
                novelty = effective_novelty(g)
                ranks = {n:weight for n,v in scores.items() if v > 0 and literal(g,n)
                         and (weight := retrieval_novelty(g, n, novelty.get(n, 0.))) > 0}
            else:
                ranks = {n:v for n,v in scores.items() if v > 0 and
                         (n in g.chunks if name == 'appendCompound' else 0 <= n < 256)}
        # Preserve the selected node even when its spelling repeats bytes.
        # Only observation breaks score ties. A write cannot make itself win ties.
        return max(ranks, key=lambda n:(ranks[n], g.last[n], -n), default=None)

    def _oldest(self, literals=False):
        g = self.graph
        if literals:
            # Exclude stale history outside the live activation and forecast.
            candidates = self._active().keys() | {n for n, v in g.potentials().items() if v > 0}
            return min((n for n in candidates if g.use[n] and literal(g, n)),
                       key=lambda n: (g.last_access(n), n), default=None)
        return min((n for n in g.last if g.use[n] and n not in g.broken_events
                    and (literal(g,n) or n in g.events)),
                   key=g.last_access, default=None)

    def _modulate(self, name):
        g = self.graph
        scores = g.potentials()
        # Rank within each population so control modulation survives a dense
        # literal vocabulary. A bounded gain never creates evidence from zero.
        changed = False
        for population in (ACTIVE_CONTROLS, range(256), g.chunks):
            ranked = sorted((n for n in population if scores.get(n,0.) > 0),
                            key=lambda n:(-scores[n], n))[:CAP]
            for rank, n in enumerate(ranked):
                position = rank / max(1, len(ranked)-1)
                if name == 'flatten':
                    gain = position - .5
                elif name == 'boostPeak':
                    gain = .5 * (1-position)
                else:
                    gain = .5 * position
                changed |= g.focus.get(n, 0.) != gain
                g.focus[n] = gain
        return changed

    def apply(self, i):
        """Compute one pre-action impulse. Writers append graph literals directly to the sole output buffer."""
        g = self.graph
        name = CONTROLS[i]
        self.recall = {}
        if i not in ACTIVE_CONTROLS:
            raise ValueError(f'Dormant graph control {name}')
        def no_effect():
            g.stats['no_effect_' + name] += 1
            return b''

        if name.startswith('append'):
            node = self._write(name)
            if node is None:
                return no_effect()
            value = literal(g, node)
            self.recall = dict.fromkeys((node, *value), 1.)
            return value
        if name == 'submit':
            return b''
        if name in ('boostPeak','boostWeak','flatten'):
            return b'' if self._modulate(name) else no_effect()
        if name in ('clear','backspace','keepFirst','keepLast','removeFirst','reverse'):
            before = bytes(self.buffer)
            if name == 'clear':
                self.buffer.clear()
            elif name == 'backspace':
                del self.buffer[-1:]
            elif name == 'keepFirst':
                del self.buffer[1:]
            elif name == 'keepLast':
                del self.buffer[:-1]
            elif name == 'removeFirst':
                del self.buffer[:1]
            else:
                self.buffer.reverse()
            return b'' if self.buffer != before else no_effect()
        changed = self._activate(name)
        return b'' if changed or self.recall else no_effect()

    def _activate(self, name):
        g, active = self.graph, self._active()
        seeds = self._seeds()
        if name in ('boostOutput','decompose'):
            self.recall = dict.fromkeys(seeds if name == 'boostOutput' else bytes(self.buffer), 1.)
        elif name == 'compose':
            # Recall known literal spans, longest first, without minting nodes.
            for size in range(min(len(self.buffer), max(map(len,g.literal),default=0)), 1, -1):
                for start in range(len(self.buffer)-size+1):
                    node = g.literal.get(bytes(self.buffer[start:start+size]))
                    if node is not None:
                        self.recall[node] = 1.
                        if len(self.recall) == CAP:
                            return
        elif name in ('spread','spreadForward','spreadBackward','converge'):
            if name == 'spread':
                seeds = [n for n,_ in Counter(active).most_common(4)]
            if name == 'converge':
                seeds = set(bytes(self.buffer))
            votes, counts = neighbors(g, seeds, name == 'spreadBackward')
            if name == 'converge':
                votes = Counter({n:v for n,v in votes.items() if counts[n] >= 2})
            # Control links influence supported bids, never recall or execute.
            changed = False
            for ctrl in ACTIVE_CONTROLS:
                strength = votes.pop(ctrl, 0.)
                if strength:
                    gain = .5 * strength
                    changed |= g.focus.get(ctrl, 0.) != gain
                    g.focus[ctrl] = gain
                    g.stats['linked_control_focus'] += 1
            top = votes.most_common(8)
            self.recall = {n:v/top[0][1] for n,v in top}
            return changed
        elif name in BANDS:
            lo, hi = BANDS[name]
            band = ((n,v) for n,v in active.items() if lo < v <= hi)
            for n,v in sorted(band, key=lambda pair:abs(pair[1]-(lo+hi)/2))[:CAP]:
                self.recall[n] = v + .5 * (1.-v)
        elif name in ('suppressActive','suppressOutput','isolate','dampen','sharpen'):
            if name == 'suppressActive':
                targets = [max(active, key=active.get)] if active else []
            elif name == 'suppressOutput':
                targets = seeds
            elif name == 'isolate':
                targets = active.keys() - seeds
            else:
                targets = active
            changed = False
            for n in targets:
                amount = (1.-active[n] if name == 'sharpen' else
                          .5 if name == 'dampen' else 1.)
                changed |= g.attenuation.get(n, 0.) != amount
                g.attenuation[n] = amount
            return changed
        else:
            pick = None
            if name == 'boostOldest':
                pick = self._oldest()
            elif name == 'boostPotential':
                scores = g.potentials()
                pick = max((n for n,v in scores.items() if v > 0 and
                            (literal(g,n) or n in g.events and n not in g.broken_events)),
                           key=scores.get, default=None)
            elif active:
                pick = g.random.choice(sorted(active)) if name == 'boostRandom' else max(active,key=active.get)
            if pick is not None:
                self.recall[pick] = 1.
