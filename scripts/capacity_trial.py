"""Read-only paired graph trials. Run with python3 -m scripts.capacity_trial."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from scripts.sandbox_eval import compare, panel_id, probe, probe_questions
from scripts.train_focused import build_an
from scripts.train_incremental import ENABLED_CONTROLS
from src.tools.text_gen import TextGenTool
from src.world_model import TokenGraphWorldModel
from src.world_model.capacity import budgets


def maintain(graph, mode, nodes, links):
    return graph.sleepstate(consolidate=mode in ('full', 'no-promotion'),
                            recompose=mode in ('full', 'no-transitive'),
                            decompose=mode != 'rank-only', forget=mode != 'rank-only',
                            forget_chance=1., node_limit=nodes, edge_limit=links)


def sizes(graph):
    return dict(nodes=len(graph.vocab), primary=len(graph._edges), splits=graph.split_count,
                links=len(graph._edges) + graph.split_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/incremental_v44_rewhead.pt'))
    parser.add_argument('--nodes', type=int, default=15000)
    parser.add_argument('--links', type=int, default=1200000)
    parser.add_argument('--mode', choices=['full','no-transitive','no-promotion','rank-only'], default='full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--panel', type=Path, help='Frozen JSON list including id, context_tokens and answer')
    parser.add_argument('--freeze-panel', type=Path, help='Create a new panel file, never overwrite')
    args = parser.parse_args()
    budgets(dict(wm_node_limit=args.nodes, wm_edge_limit=args.links))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    questions = (json.loads(args.panel.read_text()) if args.panel else
                 probe_questions(rng=random.Random(args.seed)))
    if not questions or len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Expected distinct questions')
    if args.freeze_panel:
        with args.freeze_panel.open('x') as stream:
            json.dump(questions, stream)
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ckpt.pop('wm_state'))
    an, scorer = build_an(wm), build_an(wm)
    an.load_state_dict(ckpt['an_state'])
    scorer.load_state_dict(ckpt['scoring_an_state'])
    text = TextGenTool()
    if ckpt.get('textgen_state'):
        text.load_state_dict(ckpt['textgen_state'])

    def evaluate():
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        result = probe(wm, an, text, ENABLED_CONTROLS, questions, scorer)
        if len(result) != len(questions):
            raise ValueError('Incomplete evaluation')
        return result

    print(json.dumps(dict(epoch=ckpt['epoch'], seed=args.seed, panel=panel_id(questions),
                          mode=args.mode, before=sizes(wm))), flush=True)
    before = evaluate()
    start = time.monotonic()
    stats = maintain(wm, args.mode, args.nodes, args.links)
    print(json.dumps(dict(after=sizes(wm), sleep_seconds=time.monotonic()-start,
                          removed_nodes=stats['capacity_nodes_removed'],
                          removed_links=stats['capacity_edges_removed'])), flush=True)
    assert not args.nodes or len(wm.vocab) <= args.nodes
    assert not args.links or sizes(wm)['links'] <= args.links
    comparison = compare(before, evaluate())
    comparison.pop('ids')
    print(json.dumps(comparison))


if __name__ == '__main__':
    main()
