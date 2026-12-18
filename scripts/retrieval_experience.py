"""Separate procedural curriculum. Labels come from observed adjacent token counts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import torch
from scripts.experience_library import Replay, SUB, key, load


def targets(wm,seed):
    # Reconstruct only adjacency still evidenced in the compacted positional index.
    positions = {(seq,pos):i for (i,pos),seqs in wm._token_pos_sequences.items() for seq in seqs}
    adjacent=defaultdict(Counter)
    for (seq,pos),a in positions.items():
        b=positions.get((seq,pos+1))
        if b is None or a==b:
            continue
        adjacent[a,1][b]+=1
        adjacent[b,-1][a]+=1
    keys=sorted(adjacent)
    random.Random(seed).shuffle(keys)
    for a,direction in keys:
        counts=adjacent[a,direction]
        best=counts.most_common(2)
        b,n=best[0]
        if n<2 or (len(best)>1 and best[1][1]==n):
            continue
        anchor,answer=wm.reverse_vocab[a],wm.reverse_vocab[b]
        word='next' if direction==1 else 'previous'
        if not (anchor.isalnum() and answer.isalnum() and len(anchor)>1):
            continue
        if answer.casefold() in (anchor.casefold(),word) or b not in wm._neighbors.get(a,()):
            continue
        yield dict(id=f'neighbor-{a}-{direction}',context_tokens=[word,anchor],
                   answer=answer,source='indexed_adjacency',support=n,total=sum(counts.values()),
                   q_type=word,distractors=[wm.reverse_vocab[i] for i,_ in counts.most_common(8)
                                           if i!=b and wm.reverse_vocab[i].isalnum()][:4])


def collect(replay,q,seed):
    # Must require a lookup. Both directions are attempted without injecting the answer.
    write='«writeTop»'
    direct=(write,SUB)
    result=replay.run(q,direct)
    if not result or result['exact']:
        return
    alternatives=[dict(plan=list(direct),output=result['output'],exact=False,hit=result['hit'])]
    hits=[]
    for nav in ('«query_forward»','«query_backward»'):
        plan=('«writeText»',nav,write,SUB)
        r=replay.run(q,plan)
        if not r:
            return
        alternatives.append(dict(plan=list(plan),output=r['output'],exact=r['exact'],hit=r['hit']))
        if r['exact']:
            hits.append(plan)
    expected='«query_forward»' if q['q_type']=='next' else '«query_backward»'
    if len(hits)!=1 or hits[0][1]!=expected:
        return
    # Drop each action before submit. Keep only paths that need all three.
    for i in range(3):
        sub=hits[0][:i]+hits[0][i+1:]
        r=replay.run(q,sub)
        if not r or r['exact']:
            return
        alternatives.append(dict(plan=list(sub),output=r['output'],exact=r['exact'],hit=r['hit']))
    verified=replay.run(q,hits[0],True)
    if not verified or not verified['exact']:
        return
    for i,s in enumerate(verified['steps']):
        s['remaining']=len(hits[0])-i
    anchor=q['context_tokens'][-1].casefold()
    group=hashlib.sha256(anchor.encode()).hexdigest()
    return dict(question=q,group=key(q),anchor_group=group,
                split='validation' if int(group[:8],16)%10==0 else 'train',
                policy=verified,scorer=replay.ranking(q,seed),alternatives=alternatives)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--limit',type=int,default=500)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    frozen=args.out/'source.pt'
    frozen.symlink_to(args.source.resolve(strict=True))
    with frozen.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    wm,policy,scorer,epoch=load(frozen)
    replay=Replay(wm,policy,scorer)
    counts=Counter()
    seen=set()
    chunk=[]
    shards=[]
    def flush():
        name=f'part-{len(shards):04}.pt'
        with (args.out/name).open('xb') as f:
            torch.save(chunk,f)
        shards.append(name)
        chunk.clear()
        print(dict(counts),flush=True)
    for q in targets(wm,args.seed):
        if key(q) in seen:
            continue
        seen.add(key(q))
        counts['attempts']+=1
        row=collect(replay,q,args.seed)
        if row:
            chunk.append(row)
            counts['exact']+=1
            counts[q['q_type']]+=1
            counts['scorer']+=int(bool(row['scorer']))
            if len(chunk)>=50:
                flush()
        if counts['exact']>=args.limit:
            break
    if chunk:
        flush()
    with (args.out/'manifest.json').open('x') as f:
        json.dump(dict(version=1,epoch=epoch,sha256=digest,seed=args.seed,
                       counts=counts,shards=shards),f,indent=2)
    print(dict(counts))


if __name__=='__main__':
    main()
