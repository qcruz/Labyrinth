"""Check a completed experience library and report signal quality before a training run."""
import argparse
from collections import Counter
from pathlib import Path
import json

import torch
from scripts.pretrain_experience import read_records


def audit(root):
    groups={}
    counts=Counter()
    actions=Counter()
    for r in read_records(root):
        split=r['split']
        group=r.get('anchor_group',r['group'])
        if split!=groups.setdefault(group,split):
            raise ValueError('Training and validation group overlap')
        counts[split]+=1
        q=r['question']
        if r['policy']:
            policy=r['policy']
            counts['matches']+=1
            if policy['exact']:
                counts['exact']+=1
                if policy['output'].casefold().split()!=q['answer'].casefold().split():
                    raise ValueError('Incorrect exact output')
                if q['answer'].casefold() in [t.casefold() for t in q['context_tokens']]:
                    counts['exact_answer_in_prompt']+=1
                actions[' '.join(s['action'] for s in policy['steps'])]+=1
            for step in policy['steps']:
                counts['steps']+=1
                if step['controls'][step['target']]!=step['action']:
                    raise ValueError('Action label mismatch')
                if step['opts'].shape!=(len(step['controls']),474) or step['ctx'].shape!=(472,):
                    raise ValueError('Unexpected packed step shape')
                for k in ('ctx','opts','next_ctx'):
                    if not torch.isfinite(step[k]).all():
                        raise ValueError('Nonfinite observation')
        bank=r['scorer']
        if bank:
            counts['ranking']+=1
            if bank['candidates'][bank['target']]!=q['answer'] or bank['target']==bank['hard_negative']:
                raise ValueError('Invalid ranking label')
            if bank['opts'].shape!=(len(bank['candidates']),474) or bank['ctx'].shape!=(472,):
                raise ValueError('Unexpected ranking shape')
            if not torch.isfinite(bank['opts']).all() or not torch.isfinite(bank['ctx']).all():
                raise ValueError('Nonfinite candidates')
            if split=='validation':
                counts['ranking_validation']+=1
                counts['source_correct']+=int(max(range(len(bank['candidates'])),key=bank['original_scores'].__getitem__)==bank['target'])
                counts['activation_correct']+=int(int(bank['opts'][:,1].argmax())==bank['target'])
    return dict(counts=counts,exact_paths=actions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    torch.set_num_threads(1)
    parser.add_argument('--save',action='store_true')
    args=parser.parse_args()
    result=json.dumps(audit(args.library),indent=2)
    if args.save:
        from src.utils.run_io import atomic_output
        with atomic_output(args.library/'audit.json') as stream:
            stream.write(result)
    print(result)
