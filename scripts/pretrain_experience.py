"""Train ANs only from saved observations. Never writes the active checkpoint."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.train_focused import build_an
from src.world_model import TokenGraphWorldModel


def read_records(root, parts=None):
    if parts is None:
        parts=json.loads((root/'manifest.json').read_text())['shards']
    seen=set()
    for part in parts:
        for row in torch.load(root/part, map_location='cpu', weights_only=True):
            if row['group'] in seen:
                raise ValueError('Repeated prompt group')
            seen.add(row['group'])
            yield row


def examples(records,kind,partial=False):
    for row in records:
        data=row[kind]
        if not data:
            continue
        if kind=='policy':
            if not data['exact'] and not partial:
                continue
            for step in data['steps']:
                yield row['split'],step
        else:
            yield row['split'],data


def batches(rows, ids, size, seed):
    groups=defaultdict(list)
    for row in rows:
        groups[len(row['opts'])].append(row)
    rng=random.Random(seed)
    blocks=[]
    for group in groups.values():
        rng.shuffle(group)
        blocks.extend(group[i:i+size] for i in range(0,len(group),size))
    rng.shuffle(blocks)
    for group in blocks:
        ctx=torch.nn.utils.rnn.pad_sequence([r['ctx'] for r in group], batch_first=True).float()
        opts=torch.stack([r['opts'] for r in group]).float()
        target=torch.tensor([r['target'] for r in group])
        aux=None
        if 'controls' in group[0]:
            # Restore exact control IDs for transition_predictions after FP16 storage.
            opts[:,:,-2]=torch.tensor([[ids.get(t,0.) for t in r['controls']] for r in group])
            aux=torch.tensor([[10*(r['familiarity_after']-r['familiarity']),
                               sum(abs(a-b) for a,b in zip(r['fingerprint_after'],r['fingerprint']))-2]
                              for r in group]).sigmoid()
        yield ctx,opts,target,aux


def measure(model,rows,ids):
    model.eval()
    n=hits=0
    loss=chance=0.
    with torch.no_grad():
        for ctx,opts,y,_ in batches(rows,ids,64,0):
            logits,_=model((ctx,opts))
            n+=len(y)
            hits+=int((logits.argmax(1)==y).sum())
            loss+=float(F.cross_entropy(logits,y,reduction='sum'))
            chance+=len(y)/opts.shape[1]
    return dict(n=n,correct=hits,accuracy=hits/n,chance=chance/n,loss=loss/n) if n else dict(n=0)


def fit(model,rows,ids,epochs,seed,lr,retain=()):
    train=[r for split,r in rows if split=='train']
    valid=[r for split,r in rows if split=='validation']
    if not train:
        raise ValueError('No training examples in the selected subset')
    scores=[measure(model,valid,ids)]
    # Preserve the source policy distribution on unrelated packed states.
    # No prior action labels or historical correctness are assumed here.
    memory=[]
    if retain:
        with torch.no_grad():
            for ctx,opts,_,_ in batches(retain,ids,16,seed):
                logits,_=model((ctx,opts))
                memory.append((ctx,opts,logits.softmax(-1)))
    tick=0
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    start=perf_counter()
    for epoch in range(epochs):
        model.train()
        for ctx,opts,y,aux in batches(train,ids,32,seed+epoch):
            opt.zero_grad(set_to_none=True)
            logits,_=model((ctx,opts))
            loss=F.cross_entropy(logits,y)
            if aux is not None:
                _,prediction=model.transition_predictions(ctx,opts[torch.arange(len(y)),y])
                loss=loss+.2*F.mse_loss(prediction,aux)
            if memory:
                other_ctx,other_opts,prob=memory[tick%len(memory)]
                tick+=1
                old_logits,_=model((other_ctx,other_opts))
                loss=loss+F.kl_div(old_logits.log_softmax(-1),prob,reduction='batchmean')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            opt.step()
        scores.append(measure(model,valid,ids))
    return dict(training_rows=len(train),retention_rows=len(retain),validation=scores,seconds=round(perf_counter()-start,3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--kind',choices=['policy','scorer','both'],default='both')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lr',type=float,default=0.0003)
    parser.add_argument('--include-partial',action='store_true')
    parser.add_argument('--parts',type=int,help='Pilot on the first N completed shards')
    parser.add_argument('--resume-source',action='store_true',help='Initialize from the collector checkpoint instead of fresh ANs')
    parser.add_argument('--retain-text',type=Path,help='Distill source behavior on an unrelated text library')
    parser.add_argument('--retain-parts',type=int)
    parser.add_argument('--exclude-panel',type=Path)
    args=parser.parse_args()
    if args.retain_text and (not args.resume_source or args.kind=='scorer'):
        parser.error('Retention requires a source policy')
    if args.epochs<1 or args.lr<=0:
        parser.error('epochs and learning rate must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    root=args.library
    parts=[f'part-{i:04}.pt' for i in range(args.parts)] if args.parts else None
    records=list(read_records(root,parts))
    graph=TokenGraphWorldModel()
    graph.input_mode='direct_v1'
    source=torch.load(root/'source.pt',weights_only=False,map_location='cpu') if args.resume_source else {}
    models={k:build_an(graph) for k in ('policy','scorer')}
    if source:
        models['policy'].load_state_dict(source['an_state'])
        models['scorer'].load_state_dict(source['scoring_an_state'])
    report=dict(prompts=len(records),seed=args.seed,lr=args.lr,epochs=args.epochs,
                partial=args.include_partial,from_source=args.resume_source,
                exact=sum(bool(r['policy'] and r['policy']['exact']) for r in records),
                matches=sum(bool(r['policy']) for r in records),
                prompt_splits=dict(Counter(r['split'] for r in records)))
    with (root/'source.pt').open('rb') as f:
        report['source_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    if (root/'manifest.json').is_file():
        if report['source_sha256'] != json.loads((root/'manifest.json').read_text())['sha256']:
            raise ValueError('Source checkpoint differs from collection manifest')
    retain=[]
    if args.retain_text:
        from scripts.experience_library import key
        excluded={key(q) for q in json.loads(args.exclude_panel.read_text())} if args.exclude_panel else set()
        excluded.update(r['group'] for r in records)
        with (args.retain_text/'source.pt').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=report['source_sha256']:
                raise ValueError('Retention requires the same frozen graph')
        old_parts=[f'part-{i:04}.pt' for i in range(args.retain_parts)] if args.retain_parts else None
        old_rows=(row for row in read_records(args.retain_text,old_parts)
                  if row['group'] not in excluded)
        retain=[s for split,s in examples(old_rows,'policy',True) if split=='train']
        if not retain:
            raise ValueError('No retention states')
    args.out.mkdir(parents=True,exist_ok=False)
    for kind,model in models.items():
        if args.kind not in ('both',kind):
            continue
        rows=list(examples(records,kind,args.include_partial))
        report[kind]=fit(model,rows,graph._control_token_ids,args.epochs,args.seed,args.lr,retain if kind=='policy' else ())
        torch.save(model.state_dict(),args.out/(kind+'.pt'))
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':
    main()
