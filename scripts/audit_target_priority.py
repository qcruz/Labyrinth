"""Read-only graph target ablations. No worker, checkpoint writes or answer hints."""
import argparse
from collections import Counter
from math import exp
from random import Random
from unittest.mock import patch

from scripts.graph_run import load, ActivationTail
from scripts.graph_stages import accepts
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import (CONTROLS, CONTROL_ID, APPEND_TEXT, SUBMIT,
                                       INACTIVE_CONTROLS)


class Panel:
    """Every submission advances through the same shuffled visible prompts."""
    def __init__(self, prompts, stage):
        self.prompts = prompts
        self.page = stage
        self.index = 0

    def read(self):
        return self.prompts[self.index % len(self.prompts)]

    def move(self, control, output):
        if control == SUBMIT:
            self.index += 1
            return 'passes' if accepts(self.page,output,b'') else 'miss'


def adjust(scores, variant, reader, blocked):
    g = reader.graph
    if 'age' in variant:
        for i in scores:
            scores[i] *= 1 - .95*exp(-(g.clock-g.last[i])/16)
    peak = max((v for i,v in scores.items() if i not in INACTIVE_CONTROLS and i not in blocked),default=0)
    if 'precision' in variant and not reader.buffer and len(reader.staged)>1:
        for op in ('isolate','firstByte','lastByte'):
            scores[CONTROL_ID[op]] += peak*.8
    elif 'draft' in variant:
        if reader.buffer:
            scores[SUBMIT] += peak*.8
        elif reader.staged:
            scores[APPEND_TEXT] += peak*.8
    if 'span' in variant and not reader.buffer and not reader.staged:
        scores[CONTROL_ID['focusSpan']] += peak*.8


def trial(g, env, variant, seed, budget, trace=False):
    g.random.seed(seed)
    reader=Reader(g,env)
    original=g.select
    potentials=g.potentials
    result=Counter()
    path=[]
    def select(blocked):
        def modified():
            scores=potentials()
            adjust(scores,variant,reader,blocked)
            return scores
        g.potentials=modified
        try:
            return original(blocked)
        finally:
            g.potentials=potentials
    g.select=select
    try:
        for t in range(budget):
            before=bytes(reader.buffer)
            spikes=g.stats['spike_changes']
            reader.step()
            if not reader.last.startswith('<'):
                continue
            result['controls']+=1
            assisted=spikes!=g.stats['spike_changes']
            result['assisted']+=int(assisted)
            submitted=reader.last=='<submit>'
            if trace:
                path.append((t,reader.last,assisted,reader.staged,bytes(reader.buffer)))
            if submitted:
                result['submit']+=1
                result['empty']+=int(not before)
                result['long']+=int(len(before)>8)
                result['contains']+=int(b'N' in before)
                result['exact']+=int(before==b'N')
                passed=accepts(env.page,before,b'')
                result['pass']+=int(passed)
                if trace and passed and result['pass']==1:
                    print(variant,seed,'path',path[-12:])
                path=[]
            elif b'N' in reader.buffer and b'N' not in before:
                result['gained']+=1
            elif b'N' in before and b'N' not in reader.buffer:
                result['lost']+=1
    finally:
        g.select=original
    return result


def walkthrough(g,state):
    """Script a feasible containsN path. No choice here contributes to trial counts."""
    q=Factoids(state)
    if 'retry' in state:
        state['current']=state.pop('retry')
    state['pool_tasks'][state['current']]='containsN'
    reader=Reader(g,q)
    print('Scripted example',reader.raw)
    endpoint=reader.raw.rindex(b'N')+1
    for op in ('focusSpan','lastByte','appendText','submit'):
        target=CONTROL_ID[op]
        scores=g.potentials()
        for i in (*INACTIVE_CONTROLS,*reader.blocked()):
            scores.pop(i,None)
        scores={i:v*(1+g.exploration*(1-exp(-(g.clock-g.last[i])/128))) for i,v in scores.items()}
        order=sorted(scores,key=scores.get,reverse=True)
        rank=order.index(target)+1 if target in order else None
        with patch.object(g,'select',return_value=target), patch.object(g.random,'randrange',return_value=endpoint):
            reader.step()
        print(op, 'rank',rank,'priority',round(scores.get(target,0),4),
              'leader',g.label(order[0]) if order else None, 'staged',reader.staged,
              'draft',bytes(reader.buffer),'submitted',reader.last_submit)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variants',nargs='+',default=['base','age','draft','age+draft','draft+span','draft+span+precision'])
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--start',type=int,default=100)
    p.add_argument('--budget',type=int,default=5000)
    p.add_argument('--walkthrough', action='store_true')
    p.add_argument('--trace',action='store_true')
    p.add_argument('--stage',choices=['containsN','N','NE'],default='containsN')
    args=p.parse_args()
    g,state=load()
    # This audit compares the historical six-lag baseline and its heuristics.
    g.memory=ActivationTail(0)
    print('Saved actions',g.stats['actions'])
    if args.walkthrough:
        return walkthrough(g,state)
    q=Factoids(dict(stage=args.stage))
    clock,last,use=g.clock,g.last.copy(),g.use.copy()
    # Freeze the topology and weights. Activation history, recency, control
    # effects, decompression and byte writes still use the production path.
    g.connect=lambda *a:None
    g.limit=len(g.last)
    for variant in args.variants:
        total=Counter()
        wins=[]
        for seed in range(args.start,args.start+args.seeds):
            ids=Random(seed).sample(q.ids,min(len(q.ids),args.budget))
            prompts=[]
            for k in ids:
                q.state['current']=k
                prompts.append(q.read())
            g.clock,g.last,g.use=clock,last.copy(),use.copy()
            g.stats.clear()
            result=trial(g,Panel(prompts,args.stage),variant,seed,args.budget,args.trace)
            wins.append(result['pass'])
            total.update(result)
        print(variant,wins,dict(total),flush=True)


if __name__=='__main__':
    main()
