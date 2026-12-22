"""Read-only next-byte diagnostic. Run with python3 -m scripts.audit_byte_readout.

Use a trusted local checkpoint and a matching frozen TextProd DB snapshot.
Weight prompts by eligible positions and hold whole prompt strings apart.
The graph may have seen them during the original run.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from src.world_model.shutter import raw_bytes


def panels(rows, seed=114):
    rng = random.Random(seed)
    docs = sorted({b for q in rows if not q.get('retired') and q.get('context_tokens')
                   and len(b := ' '.join(q['context_tokens']).encode()) > 1})
    if len(docs) <= 5000:
        raise ValueError("Need over 5000 distinct active prompts")
    rng.shuffle(docs)

    def sample(pool, size):
        choices = rng.choices(pool, weights=[len(b)-1 for b in pool], k=size)
        return [(b[:i], b[i], b) for b in choices for i in [rng.randrange(1, len(b))]]

    test = sample(docs[:5000], 400)
    train = sample(docs[5000:], 800)
    used = {b for _, _, b in train + test}
    check = sample([b for b in docs if b not in used], 5000)
    return test, train, check


def readout(state, prefixes):
    """Recover within-chunk and cross-boundary transitions from directional counts."""
    keys = {p[-n:] for p in prefixes for n in range(1, min(len(p), 8)+1)}
    counts = defaultdict(Counter)
    names = state['reverse_vocab']
    for key, edge in state['edges'].items():
        if len(edge) < 8 or not edge[7]:
            continue
        left, right = (raw_bytes(names[int(i)]) for i in key.split(','))
        data = left + right
        # Only predict bytes in the destination chunk, once per incoming pair.
        for j in range(len(left), len(data)):
            for n in range(1, min(j, 8)+1):
                suffix = data[j-n:j]
                if suffix in keys:
                    counts[suffix][data[j]] += edge[7]
    return {p: min(c, key=lambda x: (-c[x], x)) for p,c in counts.items()
            if sum(c.values()) >= 3}


def guess(lookup, prefix, width):
    for n in range(min(width, len(prefix)), 0, -1):
        if prefix[-n:] in lookup:
            return lookup[prefix[-n:]]
    return None


def score(panel, lookup):
    hits = Counter()
    for prefix, actual, _ in panel:
        for width in (1, 2, 3, 4, 8):
            hits[str(width)] += guess(lookup, prefix, width) == actual
        predicted = guess(lookup, prefix, 8)
        hits['space'] += actual == 32
        hits['nonspace_hits'] += actual != 32 and predicted == actual
        hits['missing'] += predicted is None
    return dict(positions=len(panel), prompts=len({b for _, _, b in panel}), **hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/incremental_v44_rewhead.pt'))
    parser.add_argument('--db', type=Path, default=Path('data/textprod_db.json'))
    args = parser.parse_args()
    test, _, check = panels(json.loads(args.db.read_text())['questions'])
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    lookup = readout(state['wm_state'], (p for p, _, _ in test + check))
    print(json.dumps(dict(epoch=state['epoch'], test=score(test, lookup),
                          confirmation=score(check, lookup)), indent=2))


if __name__ == '__main__':
    main()
