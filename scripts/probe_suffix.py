"""Offline prototypes. Neither action is registered in training."""
import json
import sys
from pathlib import Path

import torch

from scripts.study_controls import sample, successors
from scripts.sandbox_eval import ProbeEnv
from src.data_generators.replay_labels import answer, normalize
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.control_env import ALL_CONTROL_TOKENS


def recall_suffix(wm, tokens, index):
    """Return successor activations from the longest available ordered suffix."""
    ids = tuple(wm.vocab.get(t) for t in tokens[-4:])
    for n in range(len(ids),0,-1):
        votes = index.get(ids[-n:])
        if votes:
            peak = max(votes.values())
            return n, {i:count/peak for i,count in votes.items()
                       if wm.reverse_vocab.get(i) not in ALL_CONTROL_TOKENS}
    return 0, {}


def suppress_context(wm, tokens, scores):
    """Separate optional control on the candidate activations only."""
    blocked = set(normalize(' '.join(tokens)).split())
    return {i:v for i,v in scores.items() if normalize(wm.reverse_vocab[i]) not in blocked}


def submit(wm, env, q, scores):
    wm.reset_memory()
    env.question = dict(q,answer=answer(q))
    env.reset()
    wm._ctx_activation = scores.copy()
    env.step(env.options.index('«writeTop»'))
    _,_,_,info = env.step(env.options.index('«submit»'))
    return info['exact_match']


def main(model_path, db_path, destination):
    torch.set_num_threads(1)
    model = torch.load(model_path,weights_only=False,map_location='cpu')
    wm = TokenGraphWorldModel()
    wm.load_state_dict(model.pop('wm_state'))
    panel = sample(json.loads(Path(db_path).read_text())['questions'],191226,2000)
    index = successors(wm,[q['context_tokens'] for q in panel])
    env = ProbeEnv(max_rounds=1)
    env.set_tools(wm,teach_controls=False)
    env.exact_only = True
    with open(destination,'x') as out:
        for i,q in enumerate(panel):
            tokens = q['context_tokens']
            n, scores = recall_suffix(wm,tokens,index)
            masked = suppress_context(wm,tokens,scores)
            a = submit(wm,env,q,scores)
            b = submit(wm,env,q,masked)
            print(json.dumps(dict(id=q['id'],epoch=model['epoch'],length=n,
                                  original=a,masked=b,prior_hits=q.get('correct_count',0),
                                  group='discovery' if i<1000 else 'test')),file=out)


if __name__=='__main__':
    main(*sys.argv[1:])
