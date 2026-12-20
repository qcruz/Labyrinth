"""Read-only activation and routing diagnostic. Run with python3 -m scripts.audit_activation."""
import json
import random
from collections import ChainMap, Counter
from pathlib import Path

import torch

from scripts.train_incremental import CKPT_PATH, ENABLED_CONTROLS
from scripts.sandbox_eval import ProbeEnv
from src.data_generators.replay_labels import answer, media, normalize
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.world_model.token_graph_world_model import TokenGraphWorldModel

MOVES = """gate isolate dampen suppress contrast refine probe converge equilibrate spread
bridge cluster consensus histogram query_direct query_compare query_sequence query_edge
query_rank readActivation readFiltered writePivot writeSequence sortByEdge""".split()


def audit(wm, questions, kind):
    env = ProbeEnv(max_rounds=1)
    env.set_tools(wm, teach_controls=False)
    env._enabled_controls = set(ENABLED_CONTROLS)
    stats, changes, wins, ranks = Counter(), Counter(), Counter(), Counter()
    excluded = set(ALL_CONTROL_TOKENS)
    edges = wm._edges
    for q in questions:
        target = answer(q)
        idx = wm.vocab.get(target)
        wm.reset_memory()
        env.question = dict(q, answer=target)
        env.reset()
        wm.activate_context(env.get_initial_context())
        initial = wm._ctx_activation.copy()
        counts = wm._ctx_activation_count.copy()
        stats['known'] += int(idx is not None)
        stats['active'] += int(initial.get(idx, 0) > 0)
        stats['adjacent'] += int(any(idx in wm._neighbors.get(wm.vocab.get(t), ()) for t in q['context_tokens']))
        reached = visible = False
        top = set()
        for name in ['baseline'] + MOVES:
            wm._edges = ChainMap({}, edges) if name == "refine" else edges
            wm._ctx_activation = initial.copy()
            wm._ctx_activation_count = counts.copy()
            env.reset()
            if name != 'baseline':
                control = '«' + name + '»'
                assert control in ENABLED_CONTROLS
                env.step(env.options.index(control))
            act = wm._ctx_activation
            order = sorted((i for i in act if wm.reverse_vocab.get(i) not in excluded),
                           key=act.get, reverse=True)
            first = wm.reverse_vocab.get(order[0]) if order else None
            if name == 'baseline':
                base = first
                stats['top10'] += int(idx in order[:10])
            draft = env._tool_input()
            changes[name] += int(any(act.get(i) != initial.get(i) for i in act.keys() | initial.keys()
                                     if wm.reverse_vocab.get(i) not in excluded) or bool(draft))
            ranks[name] += int(first != base)
            top.add(first)
            visible |= act.get(idx, 0) > 0
            hit = first == target or draft == [target]
            wins[name] += int(hit)
            reached |= hit
        stats['any_top_or_single_draft'] += int(reached)
        stats['any_active'] += int(visible)
        stats['distinct_top_sum'] += len(top)
        # Address-based controls need a populated draft. Compare both ways of
        # seeding one, keeping each alternative separate from the previous one.
        seeded = set()
        for seed in ('readActivation', 'writeTop'):
            for move in ('query_direct','query_sequence','query_compare','query_rank','probe','writeSequence'):
                wm._ctx_activation = initial.copy()
                wm._ctx_activation_count = counts.copy()
                env.reset()
                env.step(env.options.index('«'+seed+'»'))
                wm.step_decay_activation()
                env.step(env.options.index('«'+move+'»'))
                active = wm._ctx_activation
                best = max((i for i in active if wm.reverse_vocab.get(i) not in excluded),
                           key=active.get, default=None)
                if active.get(idx,0) > 0:
                    seeded.add('seed_active')
                if idx is not None and best == idx:
                    seeded.add('seed_top')
                draft = env._tool_input()
                if target in draft:
                    seeded.add('seed_draft_contains')
                if draft == [target]:
                    seeded.add('seed_exact_draft')
        stats.update(seeded)
        wm._edges = edges
    return dict(kind=kind, n=len(questions), counts=stats, changed=changes, changed_top=ranks, hits=wins)


def main():
    torch.set_num_threads(1)
    random.seed(42)
    torch.manual_seed(42)
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ckpt.pop('wm_state'))
    g = wm.internal_observations
    print(json.dumps(dict(epoch=ckpt['epoch'], enabled=len(ENABLED_CONTROLS),
          disabled=sorted(set(ALL_CONTROL_TOKENS)-ENABLED_CONTROLS),
          observations=g.get('count',0), retained=len(g.get('events',{})),
          nodes=len(g.get('nodes',{})), associations=sum(map(len,g.get('associations',{}).values())),
          context_edges=len(g.get('context_edges',{})),
          signals={k:round(v,2) for k,v in g.get('nodes',{}).items()
                   if k.startswith(('«reward_', '«value_'))})), flush=True)
    rows = json.loads(Path('data/textprod_db.json').read_text())['questions']
    for kind in ['cloze', 'nl_arithmetic']:
        pool = [q for q in rows if not q.get('retired') and q.get('q_type') == kind
                and not media(q) and len(answer(q).split()) == 1 and q.get('context_tokens')
                and normalize(answer(q)) not in normalize(' '.join(q['context_tokens'])).split()]
        panel = random.Random(42).sample(pool, min(100,len(pool)))
        print(json.dumps(audit(wm, panel, kind)),flush=True)


if __name__ == '__main__':
    main()
