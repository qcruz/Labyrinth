"""Passive, bounded telemetry. Never used to score graph nodes."""
from src.world_model.potential import CONTROLS


def add(row, key, n=1):
    row[key] = row.get(key, 0) + n


class SelectionMetrics:
    def __init__(self, state, mode):
        self.data = state.setdefault('selection', {}).setdefault(
            mode, dict(total={}, pages={}, recent=[]))
        self.page = None
        self.data.setdefault('successes', {})
        self.trace = []

    def start(self, page):
        self.page = page
        self.trace.clear()

    def record(self, graph, action, emitted, buffer):
        # Capture post-action state before submit resets the reader.
        self.trace.append(dict(control=graph.label(action), rank=graph.selected_rank,
                               emitted=repr(emitted[:48]), buffer=repr(bytes(buffer[:48])),
                               length=len(buffer), action=graph.stats['actions']))

    def discovery(self, page, control, reach, new_nodes):
        """Pair the pre-action estimate with the following external read interval."""
        for row in (self.data['total'], self.data['pages'].setdefault(page, {})):
            counts = row.setdefault('controls', {}).setdefault(CONTROLS[control], {})
            add(counts, 'samples')
            add(counts, 'reach_sum', float(reach))
            add(counts, 'external_nodes', new_nodes)

    def finish(self, decisions, outcome, forced):
        # Compare whole rounds once. Counting a pass once per action would
        # disproportionately reward long trajectories.
        action_pass = outcome in ('control_pass', 'write_pass')
        success = action_pass or outcome in ('passes', 'commands')
        if success and self.trace:
            history = self.data['successes'].setdefault(self.page, [])
            history.append(dict(forced=forced, steps=list(self.trace)))
            del history[:-5]
        paired = bool(decisions) and all(a is not None for a, b in decisions)
        changed = sum(a != b for a, b in decisions if a is not None)
        group = ('changed' if changed else 'same') if paired else 'unpaired'
        for row in (self.data['total'], self.data['pages'].setdefault(self.page, {})):
            add(row, 'rounds')
            add(row, 'success', int(success))
            add(row, 'bytes', int(outcome == 'byte'))
            add(row, 'forced', int(forced))
            add(row, group)
            add(row, group + '_success', int(success))
            if action_pass:
                add(row, outcome + 'es')
                add(row, group + '_' + outcome + 'es')
            elif outcome == 'no_submit':
                add(row, 'no_submit')
            elif outcome != 'byte':
                add(row, group + '_submits')
            for before, actual in decisions:
                if before is None:
                    continue
                add(row, 'paired')
                add(row, 'flips', int(before != actual))
                if actual in CONTROLS:
                    counts = row.setdefault('controls', {}).setdefault(CONTROLS[actual], {})
                    add(counts, 'same' if before == actual else 'changed')
        recent = self.data['recent']
        recent.append(dict(page=self.page, outcome=outcome, forced=forced, steps=list(decisions)))
        del recent[:-12]

    def report(self, reader):
        def labels(steps):
            label = reader.graph.label
            return [(label(a) if a is not None else None, label(b)) for a, b in steps]
        return dict(total=self.data['total'], pages=self.data['pages'],
                    successes=self.data['successes'],
                    recent=[dict(item, steps=labels(item['steps'])) for item in self.data['recent']],
                    pending=labels(reader.decisions) if reader.telemetry is self else [])


def graph_records(g):
    """One bounded-memory scan of the surviving graph, shared with edge health."""
    from src.world_model.potential import _EW, _EC, _EA, _CREATED, _TRIALS, _HITS, STATE_NODES, ACTIVE_CONTROLS, lag_center, lag_spread

    def label(node, depth=0):
        if node in g.events:
            if depth >= 2:
                return f'event #{node}'
            a, lag, b = g.events[node][:3]
            if lag == 0:
                return f'({label(a, depth+1)} OR {label(b, depth+1)})'
            return f'({label(a, depth+1)} → {label(b, depth+1)}, +{lag})'
        if node in CONTROLS:
            return CONTROLS[node]
        if node == 32:
            return 'Space'
        return g.label(node)

    records = []

    def node_record(title, nodes, values, unit):
        node = max(nodes, key=lambda i: (values.get(i, 0), -i), default=None)
        if node is not None and values.get(node, 0) > 0:
            records.append(dict(title=title, name=label(node), value=values[node],
                                unit=unit, detail=f'Node #{node}'))

    node_record('Most activated node', g.last, g.use, 'activations')
    node_record('Most activated control', CONTROLS, g.use, 'activations')
    node_record('Most activated byte sequence', g.chunks, g.use, 'activations')
    node_record('Most activated association', g.events, g.use, 'activations')

    groups = {}
    by_node = {}
    for title, nodes in [('Bytes', range(256)), ('Controls', ACTIVE_CONTROLS),
                         ('Legacy states', STATE_NODES.keys() & g.last.keys()), ('Byte sequences', g.chunks),
                         ('Associations', g.events), ('Inactive controls', (CONTROLS.keys() & g.last.keys()) - set(ACTIVE_CONTROLS))]:
        group = dict(nodes=len(nodes), used=sum(g.use[n] > 0 for n in nodes),
                     incoming=0, outgoing=0, in_strength=0, out_strength=0,
                     hits=0, trials=0, control_hits=0, control_trials=0)
        groups[title] = group
        by_node.update(dict.fromkeys(nodes, group))
    links = {}
    longest = strongest = common = ctrl_best = None
    max_cs = max_weight = max_ctrl = 0
    max_age = -1
    confirmed = live = ctrl_edges = paths = 0
    max_ea = ctrl_total = 0.
    ages, control_ages = [0]*4, [0]*4
    for (src, lag), row in g.rows.items():
        origin = by_node[src]
        origin['outgoing'] += len(row)
        links[src] = links.get(src, 0) + len(row)
        for dst, edge in row.items():
            links[dst] = links.get(dst, 0) + 1
            cs, weight, ea = edge[_EC], edge[_EW], edge[_EA]
            target = by_node[dst]
            target['incoming'] += 1
            target['in_strength'] += cs
            origin['out_strength'] += cs
            if len(edge) > _HITS:
                origin['hits'] += edge[_HITS]
                origin['trials'] += edge[_TRIALS]
                if target is groups['Controls']:
                    origin['control_hits'] += edge[_HITS]
                    origin['control_trials'] += edge[_TRIALS]
            age = g.clock - edge[_CREATED]
            bucket = 0 if age < 100 else 1 if age < 1000 else 2 if age < 10000 else 3
            ages[bucket] += 1
            if cs > 0:
                confirmed += 1
            if ea > .01:
                live += 1
                max_ea = max(max_ea, ea)
            if cs > max_cs:
                max_cs, strongest = cs, (src, lag, dst, edge)
            if weight > max_weight:
                max_weight, common = weight, (src, lag, dst, edge)
            if age > max_age:
                max_age, longest = age, (src, lag, dst, edge)
            if dst in CONTROLS:
                ctrl_edges += 1
                ctrl_total += cs
                if src in CONTROLS:
                    paths += 1
                    control_ages[bucket] += 1
                    if cs > max_ctrl:
                        max_ctrl, ctrl_best = cs, (src, lag, dst, edge)

    def edge_record(title, item, value, unit):
        if item is None:
            return
        src, lag, dst, edge = item
        records.append(dict(title=title, name=f'{label(src)} → {label(dst)}',
                            value=value, unit=unit,
                            detail=f'#{src} → #{dst} · mean lag {lag_center(edge,lag):.2f} · SD {lag_spread(edge):.2f} · age {g.clock-edge[_CREATED]:,} ticks'))

    edge_record('Strongest edge', strongest, max_cs, 'confirmed predictions')
    edge_record('Most frequent edge', common, max_weight, 'co-occurrences')
    edge_record('Strongest control pair', ctrl_best, max_ctrl, 'confirmed predictions')
    edge_record('Oldest edge', longest, max_age, 'ticks')
    node_record('Most connected node', g.last, links, 'incident edges')
    health = dict(cs_nonzero=confirmed, cs_max=max_cs, ea_live=live, ea_max=round(max_ea, 4),
                  ctrl_edges=ctrl_edges, ctrl_cs_total=ctrl_total,
                  fire_rate=round(100*confirmed/max(1, g.links), 1))
    groups.pop('Inactive controls')
    return dict(action=g.stats['actions'], clock=g.clock, records=records, health=health,
                groups=groups, dormant=len(g.broken_events),
                ages=ages, control_ages=control_ages, links=g.links, paths=paths)
