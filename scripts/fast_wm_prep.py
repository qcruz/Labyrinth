"""Offline graph preparation and timing. No trainer imports this module."""
import argparse
from itertools import islice
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from src.environments.control_env import ALL_CONTROL_TOKENS
from src.tools.corpus_sources import sequences
from src.world_model import TokenGraphWorldModel
from src.world_model.capacity import budgets


def sums(graph, passes=0, batch=32768):
    """Accumulate both endpoints in insertion order, including self loops twice."""
    if not graph.next_id:
        return
    x = torch.stack(graph._node_embedding)
    totals = torch.zeros(len(x), dtype=torch.float64)
    for step in range(passes + 1):
        out = torch.zeros_like(x)
        stream = iter(graph._edges.items())
        while rows := list(islice(stream, batch)):
            pairs = torch.tensor([key for key, _ in rows], dtype=torch.long)
            weights = torch.tensor([max(0., e[0]) for _, e in rows], dtype=torch.float64)
            dest = pairs.flatten()
            src = pairs.flip(1).flatten()
            w = weights.repeat_interleave(2)
            out.index_add_(0, dest, x.index_select(0, src) * w.to(x.dtype)[:, None])
            if not step:
                totals.index_add_(0, dest, w)
        if step < passes:
            active = totals > 0
            x[active] += .01 * (out[active] / totals[active,None].to(x.dtype) - x[active])
    graph._nb_total_weight = totals.tolist()
    graph._nb_embedding_sum = list(out.unbind())
    if passes:
        graph._node_embedding = list(x.unbind())


class SeedGraph(TokenGraphWorldModel):
    """Cold-start bulk observation only. No activation, decay or online split decisions."""
    def observe_sequence(self, tokens, *, index_sequence=True):
        self._timestamp += 1
        self._sequence_counter += 1
        seq = self._sequence_counter
        ids = [self._get_or_create(t) for t in tokens]
        for pos, a in enumerate(ids):
            if a is None:
                continue
            self._node_frequency[a] += 1
            self._node_recency[a] = 1.
            self._total_tokens_observed += 1
            if index_sequence:
                self._token_sequences[a].add(seq)
                self._token_pos_sequences[a,pos].add(seq)
                self._max_seq_pos = max(self._max_seq_pos, pos)
            for j in range(max(0,pos-self.context_window), min(len(ids),pos+self.context_window+1)):
                b = ids[j]
                if j == pos or b is None:
                    continue
                distance = abs(j-pos)
                e = self._edges.get((a,b))
                if e is not None:
                    e[1] = (e[1]*e[2]+distance)/(e[2]+1)
                    e[0] += 1./distance
                    e[2] += 1
                    e[4] += 1.
                elif not self.edge_full():
                    self._edges[a,b] = [1./distance, float(distance), 1, 1., 1., 0., 1.]
                    self._neighbors[a].add(b)
                    self._neighbors[b].add(a)


def build(rows, limits, fast=True, seed=42, passes=5):
    torch.manual_seed(seed)
    g = SeedGraph() if fast else TokenGraphWorldModel()
    g.input_mode = 'direct_v1'
    g.node_limit, g.edge_limit = limits
    g.enable_shutter()
    g.register_control_tokens(ALL_CONTROL_TOKENS)
    for row in rows:
        g.observe_sequence(row)
        g.byte_shutter.learn(g, row)
    if fast:
        sums(g, passes)
    return g


def sample(n, seed):
    root = Path(__file__).resolve().parents[1]
    data = root/'data'
    rows = sequences(json.loads((data/'text_corpus/corpus.json').read_text()))
    pilot = data/'coding/pilot.json'
    questions = json.loads(pilot.read_text())['questions'] if pilot.exists() else []
    rng = random.Random(seed)
    coding = [q['context_tokens']+[q['answer']] for q in rng.sample(questions,min(n//20,len(questions)))]
    return coding + rng.sample(rows,min(n-len(coding),len(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--output', type=Path, help='New standalone WM state file only')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = sample(args.count, args.seed)
    root = Path(__file__).resolve().parents[1]
    limits = budgets(json.loads((root/'dashboard/config.json').read_text()))
    print('Sequences',len(rows),'tokens',sum(map(len,rows)),flush=True)
    start = perf_counter()
    graph = build(rows,limits,seed=args.seed)
    seconds = perf_counter()-start
    print('Cold batch',round(seconds,3),'seconds',len(graph.vocab),'nodes',len(graph._edges),'links',flush=True)
    if args.compare:
        start = perf_counter()
        online = build(rows,limits,False,args.seed)
        elapsed = perf_counter()-start
        print('Online',round(elapsed,3),'seconds',round(elapsed/seconds,2),'x',flush=True)
        print('Same vocab',online.vocab==graph.vocab,'same link keys',online._edges.keys()==graph._edges.keys(),
              'same postings',online._token_pos_sequences==graph._token_pos_sequences,flush=True)
        start = perf_counter()
        online._rebuild_incremental_sums()
        original = perf_counter()-start
        ref, weights = torch.stack(online._nb_embedding_sum), online._nb_total_weight
        start = perf_counter()
        sums(online)
        vector = perf_counter()-start
        torch.testing.assert_close(torch.stack(online._nb_embedding_sum),ref)
        assert weights == online._nb_total_weight
        print('Rebuild',round(original,3),'to',round(vector,3),'seconds',round(original/vector,2),'x')
    if args.output:
        with args.output.open('xb') as stream:
            torch.save(graph.state_dict(),stream)


if __name__ == '__main__':
    main()
