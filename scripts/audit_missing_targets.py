"""Audit missing single-token answers from a saved control study without training."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from src.data_generators.replay_labels import answer, normalize
from src.world_model.shutter import Shutter, raw_bytes


def shape(s):
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', s):
        return 'negative number' if s.startswith('-') else 'other number'
    if s.isalpha():
        return 'letters'
    if s.strip('.,!?;:"“”‘’()[]{}…').isalpha():
        return 'letters with punctuation'
    return 'mixed or symbolic'


def read(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model')
    p.add_argument('db')
    p.add_argument('ranks')
    p.add_argument('output')
    p.add_argument('--compare',nargs='*',default=[])
    a = p.parse_args()
    db = {q['id']:q for q in json.loads(Path(a.db).read_text())['questions']}
    results = [json.loads(s) for s in Path(a.ranks).read_text().splitlines()]
    model = read(a.model)
    assert all(r['epoch']==model['epoch'] for r in results)
    graph = model['wm_state']
    vocab = set(map(normalize,graph['vocab']))
    gen = model.get('textgen_state',{})
    textgen = set(map(normalize,gen.get('token_to_id',{})))
    print('TextGen trained',gen.get('trained'),'vocab',len(textgen))
    shutter = Shutter(SimpleNamespace(vocab=graph['vocab'],_compound_tokens=set(graph['compound_tokens'])))
    contexts = Counter(t for q in db.values() if not q.get('retired')
                       for t in set(normalize(' '.join(q.get('context_tokens',[]))).split()))
    rows = []
    for r in results:
        q = db[r['id']]
        target = answer(q).strip()
        t = normalize(target)
        if r['present'] or r['known']:
            continue
        assert t not in vocab
        chunks = [chunk for part in shutter.segment([target]) for chunk in part]
        assert b''.join(map(raw_bytes,chunks))==target.encode()
        bare = t.strip('.,!?;:"“”‘’()[]{}…')
        rows.append(dict(id=q['id'],source=q.get('source') or ('wc_ legacy' if q['id'].startswith('wc_') else 'other'),
                         question_type=q.get('q_type') or 'unlabeled',target=target,
                         interior_mask=bool(q.get('masked_tokens') and '?' in q['context_tokens'][:-1]),
                         shape=shape(t),attempts=q.get('attempts',0),correct=q.get('correct_count',q.get('correct',0)),
                         other_active_prompts=contexts[t],punctuation_base_known=bool(bare and bare in vocab),
                         textgen=t in textgen,pieces=len(chunks),segmentation=json.dumps(chunks,ensure_ascii=False),
                         prompt=' '.join(q['context_tokens'])))
    del model, graph
    for path in a.compare:
        other = read(path)
        known = set(map(normalize,other['wm_state']['vocab']))
        key = 'in_E'+str(other['epoch'])
        for x in rows:
            x[key] = normalize(x['target']) in known
        print(key,sum(x[key] for x in rows))
        del other
    with open(a.output,'x',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@'))
                                 and not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',v) else v) for k,v in row.items()})
    print(len(rows),'questions',len(set(normalize(x['target']) for x in rows)),'distinct',sum(x['correct'] for x in rows),'prior hits')
    for k in ('source','shape','pieces'):
        print(k,Counter(x[k] for x in rows))
    for k in ('other_active_prompts','punctuation_base_known','textgen'):
        print(k,sum(bool(x[k]) for x in rows))
    print('median attempts',median(x['attempts'] for x in rows),'attempts',sum(x['attempts'] for x in rows))
    print(Counter(normalize(x['target']) for x in rows).most_common(12))


if __name__=='__main__':
    main()
