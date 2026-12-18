"""Evaluate saved policy weights with autonomous, bounded TextProd replays."""
import argparse
from collections import Counter
import json
import random

import torch

from pathlib import Path
from scripts.experience_library import Replay, load
from scripts.pretrain_experience import read_records
from scripts.train_focused import build_an


def evaluate(replay, panel):
    counts=Counter(questions=len(panel),exact=0,hit=0,incomplete=0)
    choices=Counter()
    for q in panel:
        r=replay.run(q)
        if r is None:
            counts['incomplete']+=1
            continue
        counts['exact']+=int(r['exact'])
        counts['hit']+=int(r['hit'])
        choices[' '.join(step['action'] for step in r['steps'])]+=1
    return dict(counts,common_paths=choices.most_common(5))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    parser.add_argument('models',type=Path)
    parser.add_argument('--fresh-anchors',type=int,default=0,
                        help='Sample indexed prompts before screening for policy success')
    parser.add_argument('--panel',type=Path,help='External JSON question panel for a transfer check')
    args=parser.parse_args()
    if args.panel and args.fresh_anchors:
        parser.error('Choose one panel')
    torch.set_num_threads(1)
    report=json.loads((args.models/'metrics.json').read_text())
    manifest=json.loads((args.library/'manifest.json').read_text())
    if manifest['sha256']!=report['source_sha256']:
        raise ValueError('Mismatched graph')
    panel=[row['question'] for row in read_records(args.library) if row['split']=='validation']
    if not panel:
        raise ValueError('No held-out prompts')
    wm,source,scorer,_=load(args.library/'source.pt')
    torch.manual_seed(report['seed'])
    policy=build_an(wm).eval()
    if args.fresh_anchors:
        from scripts.retrieval_experience import targets
        used={row['question']['context_tokens'][-1].casefold() for row in read_records(args.library)}
        panel=[]
        for row in targets(wm,report['seed']+1):
            anchor=row['context_tokens'][-1].casefold()
            if anchor in used:
                continue
            panel.append(row)
            used.add(anchor)
            if len(panel)>=args.fresh_anchors:
                break
        if len(panel)!=args.fresh_anchors:
            raise ValueError('Insufficient unused anchors')
    if args.panel:
        rows=json.loads(args.panel.read_text())
        panel=[q for q in rows if not any(q.get(k) for k in ('image','audio','media_target','generate'))]
        if not panel:
            raise ValueError('Expected at least one text question')
    trials={}
    for label,model in [('baseline',source if report['from_source'] else policy),('pretrained',policy)]:
        if label=='pretrained':
            model.load_state_dict(torch.load(args.models/'policy.pt',weights_only=True))
        random.seed(report['seed'])
        torch.manual_seed(report['seed'])
        replay=Replay(wm,model,scorer)
        trials[label]=evaluate(replay,panel)
        wm._edges=replay.base
    filename=f"fresh-{args.fresh_anchors}.json" if args.fresh_anchors else 'rollouts.json'
    if args.panel:
        filename='transfer-'+args.panel.stem+'.json'
    with (args.models/filename).open('x') as stream:
        json.dump(trials,stream,indent=2)
    print(json.dumps(trials))


if __name__=='__main__':
    main()
