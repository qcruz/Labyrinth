"""Read-only graph snapshot review. Run with python3 -m scripts.graph_sleep_review."""
import argparse
from collections import Counter
import json
from random import Random

from scripts import graph_run
from src.world_model.potential import _EC, _HITS, _TRIALS, _USE, CONTROLS, lag_center, lag_spread, unsupported


def review(g, node_pct, edge_pct, seed):
    order, idle = g.retention_order()
    drop = set(order[:max(1, int(len(order) * node_pct / 100))])
    ranks = {n: i for i, n in enumerate(order, 1)}
    rng = Random(seed)

    def sample(ids, count):
        return rng.sample(sorted(ids), min(count, len(ids)))

    chosen = (sample(g.chunks, 3) + sample(g.events, 5))
    chosen += sample([i for i in g.events if g.activation_use[i] and i not in chosen], 2)
    details = {i: dict(node=i, label=g.label(i), age=g.clock-g.created[i],
                       activations=g.use[i], credit=g.activation_use[i],
                       incoming=len(g.in_edges.get(i, ())), outgoing=0, hits=0, trials=0,
                       last_recall=g.last_recall.get(i), rank=ranks[i], retired=i in drop)
               for i in chosen}
    losses = {k: Counter(edges=0, confirmed=0, credited=0)
              for k in ('incident', 'capacity', 'percentage', 'unsupported', 'below_chance')}

    def record(reason, edge):
        row = losses[reason]
        row['edges'] += 1
        row['confirmed'] += edge[_EC] > 0
        if len(edge) > _USE and edge[_USE] > 0:
            row['credited'] += 1
            return True
        return False

    for (src, lag), row in g.rows.items():
        if src in details:
            detail = details[src]
            detail['outgoing'] += len(row)
            for edge in row.values():
                if len(edge) > _HITS:
                    detail['hits'] += edge[_HITS]
                    detail['trials'] += edge[_TRIALS]
        for dst, edge in row.items():
            if src in drop or dst in drop:
                record('incident', edge)
            elif unsupported(edge, lag, g.clock):
                record('unsupported', edge)
            elif g.below_chance(dst, edge):
                record('below_chance', edge)

    examples = []
    credited = 0
    for key, dst, at_cap, score in g.sleep_edge_cuts(drop, edge_pct):
        edge = g.rows[key][dst]
        if record('capacity' if at_cap else 'percentage', edge):
            credited += 1
            # Reservoir sample independent of graph row ordering.
            slot = credited - 1 if credited <= 5 else rng.randrange(credited)
            if slot < 5:
                example = dict(source=key[0], lag=key[1], destination=dst, score=score,
                               mean_lag=lag_center(edge,key[1]), lag_sd=lag_spread(edge),
                               credit=edge[_USE], hits=edge[_HITS], trials=edge[_TRIALS],
                               reason='capacity' if at_cap else 'percentage')
                examples[slot:slot+1] = [example]
    broken = set(g.broken_events)
    for i in sorted(g.events):
        if i not in drop and any(n in drop or n in broken for n in g.events[i][::2]):
            broken.add(i)
    for detail in details.values():
        if detail['last_recall']:
            tick, ctrl = detail['last_recall']
            detail['last_recall'] = [tick, CONTROLS[ctrl]]
    return dict(actions=g.stats['actions'], seed=seed, node_pct=node_pct, edge_pct=edge_pct,
                learned=len(order), edges=g.links, idle=len(idle), removed=len(drop),
                idle_removed=len(drop & idle), activated_removed=sum(g.use[n]>0 for n in drop),
                recalled_removed=len(drop.intersection(g.last_recall)),
                credited_removed=sum(g.activation_use[n]>0 for n in drop),
                newly_dormant=len(broken - g.broken_events), losses=losses,
                sampled_nodes=list(details.values()), sampled_credited_losses=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, help='Default to saved action count')
    parser.add_argument('--nodes', type=float, help='Override node percentage for this preview')
    parser.add_argument('--edges', type=float, help='Override edge percentage for this preview')
    args = parser.parse_args()
    if ((args.nodes is not None and not .1 <= args.nodes <= 20)
            or (args.edges is not None and not 0 <= args.edges <= 20)):
        parser.error('Use 0.1–20 for nodes and 0–20 for edges.')
    graph, _ = graph_run.load()
    print(json.dumps(review(graph, graph.sleep_trim if args.nodes is None else args.nodes,
                            graph.edge_trim if args.edges is None else args.edges,
                            graph.stats['actions'] if args.seed is None else args.seed), indent=2))


if __name__ == '__main__':
    main()
