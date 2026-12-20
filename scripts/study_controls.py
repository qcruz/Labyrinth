"""Frozen TextProd ranking experiment. No answer or question type reaches a control."""
import argparse
import json
import random
from collections import ChainMap, Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.sandbox_eval import ProbeEnv
from src.data_generators.replay_labels import answer, media, normalize, prompt_id
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.world_model.token_graph_world_model import TokenGraphWorldModel


def sample(rows, seed, size):
    pool = {}
    for q in rows:
        if (not q.get('retired') and not media(q) and q.get('context_tokens')
                and len(answer(q).split()) == 1):
            pool.setdefault(prompt_id(q), q)
    return random.Random(seed).sample(list(pool.values()), size)


def successors(wm, prompts):
    """Count immediate continuations of observed suffixes, never joining gaps."""
    wanted = set()
    for tokens in prompts:
        ids = tuple(wm.vocab.get(t) for t in tokens[-4:])
        wanted.update(ids[i:] for i in range(len(ids)) if None not in ids[i:])
    sequences = defaultdict(dict)
    for (idx,pos), seqs in wm._token_pos_sequences.items():
        if idx in wm.reverse_vocab:
            for seq in seqs:
                sequences[seq][pos] = idx
    votes = defaultdict(Counter)
    for seq in sequences.values():
        for pos, token in seq.items():
            suffix = ()
            for gap in range(1,5):
                if pos-gap not in seq:
                    break
                suffix = (seq[pos-gap],) + suffix
                if suffix in wanted:
                    votes[suffix][token] += 1
    return votes


class Routes:
    def __init__(self, wm, prompts):
        self.wm = wm
        self.votes = successors(wm, prompts)
        self.env = ProbeEnv(max_rounds=1)
        self.env.set_tools(wm, teach_controls=False)
        self.names = {i:normalize(t) for i,t in wm.reverse_vocab.items()
                      if t and t not in ALL_CONTROL_TOKENS and normalize(t)}
        self.rows = {}
        self.n = wm.next_id
        self.degree = np.ones(self.n)
        for i in wm.reverse_vocab:
            self.degree[i] += len(wm._neighbors.get(i, ()))

    def neighbors(self, i):
        if i not in self.rows:
            wm = self.wm
            js = np.array(sorted(wm._neighbors.get(i, ())),dtype=int)
            weights = np.array([wm._get_raw_edge_weight(i,int(j)) for j in js])
            self.rows[i] = js, np.log1p(np.maximum(weights,0))
        return self.rows[i]

    def routes(self, tokens):
        wm = self.wm
        wm.reset_memory()
        wm.activate_context(tokens)
        initial, counts = wm._ctx_activation.copy(), wm._ctx_activation_count.copy()
        yield 'writeTop', initial
        for name in ('query_forward','spread','query_edge'):
            wm._ctx_activation, wm._ctx_activation_count = initial.copy(), counts.copy()
            self.env.question = dict(context_tokens=tokens, answer='')
            self.env.reset()
            self.env.step(self.env.options.index('«'+name+'»'))
            yield name, wm._ctx_activation

        ids = [wm.vocab.get(t) for t in tokens]
        common = np.zeros(self.n)
        shared = np.zeros(self.n)
        for rank,i in enumerate(dict.fromkeys(reversed(ids))):
            if i is None:
                continue
            js, strength = self.neighbors(i)
            common[js] += 1
            shared[js] += strength / (np.sqrt(rank+1) * np.sqrt(self.degree[i]))
        yield 'overlap', common
        yield 'shared', shared
        yield 'specific', shared / np.sqrt(self.degree)
        suffix = Counter()
        for k in range(1,min(len(ids),4)+1):
            counts = self.votes.get(tuple(ids[-k:]), {})
            if k == 1:
                yield 'successor', counts
            if counts:
                suffix = counts
        yield 'suffix', suffix
        # Combine evidence only when present, with a rank-independent scale.
        ordered = np.zeros(self.n)
        for i,n in suffix.items():
            ordered[i] = np.log1p(n)
        mix = ordered/max(ordered.max(),1e-12) + shared/max(shared.max(),1e-12)
        yield 'mix', mix

    def rank(self, scores, blocked):
        if isinstance(scores,np.ndarray):
            ids = np.flatnonzero(scores>0)
            order = ids[np.argsort(-scores[ids],kind='stable')]
        else:
            order = sorted((i for i,v in scores.items() if v>0),key=scores.get,reverse=True)
        result = []
        for i in order:
            token = self.names.get(i)
            if token and token not in blocked and token not in result:
                result.append(token)
                if len(result)==10:
                    break
        return result


def evaluate(wm, panel):
    routes = Routes(wm,[q['context_tokens'] for q in panel])
    known = set(routes.names.values())
    original = wm._edges
    for q in panel:
        wm._edges = ChainMap({},original)
        tokens = q['context_tokens']
        context = set(normalize(' '.join(tokens)).split())
        outputs = {}
        for name,scores in routes.routes(tokens):
            outputs[name] = routes.rank(scores,set())
            outputs[name+'+mask'] = routes.rank(scores,context)
        # Only the evaluator sees the expected answer.
        target = normalize(answer(q))
        positions = {k:v.index(target)+1 if target in v else 0 for k,v in outputs.items()}
        yield dict(id=q['id'], kind=q.get('q_type') or 'other', present=target in context,
                   known=target in known, ranks=positions)
    wm._edges = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint')
    p.add_argument('db')
    p.add_argument('output')
    p.add_argument('--size',type=int,default=2000)
    p.add_argument('--seed',type=int,default=191226)
    args = p.parse_args()
    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = torch.load(args.checkpoint,weights_only=False,map_location='cpu')
    wm = TokenGraphWorldModel()
    wm.load_state_dict(model.pop('wm_state'))
    panel = sample(json.loads(Path(args.db).read_text())['questions'],args.seed,args.size)
    with open(args.output,'x') as out:
        for i,row in enumerate(evaluate(wm,panel)):
            row.update(epoch=model['epoch'],group='discovery' if i<len(panel)//2 else 'test')
            print(json.dumps(row),file=out)
            if i%100==0:
                out.flush()


if __name__=='__main__':
    main()
