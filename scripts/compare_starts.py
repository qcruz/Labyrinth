"""Offline epoch-zero comparison. No install, checkpoint writes or training loop."""
import argparse
import copy
import json
import random
from pathlib import Path

import torch

from scripts import start_examples as examples
from scripts.new_checkpoint import new_state
from scripts.train_focused import build_an
from scripts.train_incremental import ENABLED_CONTROLS
from scripts.sandbox_eval import ProbeEnv, evaluation
from src.data_generators.replay_labels import answer, label_key, media, normalize, prompt_id
from src.data_generators.textprod_db import DB_PATH
from src.world_model import TokenGraphWorldModel


def seed_from_checkpoint(path):
    """Old recipes lack their input tensors. Recover them once from a frozen graph."""
    from scripts.experience_library import Replay,load
    from scripts.internal_replay import LOCAL,WRITES,TOOLS
    source=torch.load(path,map_location='cpu',weights_only=False)['continual']
    bank=source.get('experiment',source).get('policy',{})
    wm,an,scorer,epoch=load(path)
    r=Replay(wm,an,scorer)
    r.allowed=LOCAL-WRITES-TOOLS
    r.env.exact_only=True
    retired=set(json.loads(Path(DB_PATH).read_text())['stats'].get('retired_labels',[]))
    recovered=0
    for q in bank.values():
        if label_key(q) in retired or not examples.eligible(q,q['plan'],dict(exact_match=True)):
            continue
        trace=r.run(q,q['plan'],capture=True)
        if not trace or not trace['exact']:
            continue
        steps=[]
        for step in trace['steps']:
            opts=step['opts'].float()
            opts[:,-2]=torch.tensor([wm._control_token_ids.get(t,0.) for t in step['controls']])
            steps.append((step['ctx'].float(),opts,step['target']))
        recovered+=examples.save(wm.input_mode,q,q['plan'],steps,origin=f'E{epoch}')
    return dict(epoch=epoch,candidates=len(bank),saved=recovered)


def panel(seed,n,used):
    rows=json.loads(Path(DB_PATH).read_text())['questions']
    random.Random(seed).shuffle(rows)
    seen=set(used)
    result=[]
    for q in rows:
        if q.get('retired') or media(q) or not q.get('context_tokens') or not answer(q):
            continue
        k=prompt_id(q)
        if k not in seen:
            result.append(dict(context_tokens=q['context_tokens'],answer=answer(q)))
            seen.add(k)
        if len(result)==n:
            break
    return result


def evaluate(state,questions,seed,sample=False):
    random.seed(seed)
    torch.manual_seed(seed)
    wm=TokenGraphWorldModel()
    wm.load_state_dict(copy.deepcopy(state['wm_state']))
    an,scorer=build_an(wm),build_an(wm)
    an.load_state_dict(state['an_state'])
    scorer.load_state_dict(state['scoring_an_state'])
    env=ProbeEnv(max_rounds=1)
    env.set_tools(wm,an=an,teach_controls=True)
    env.exact_only=True
    env._scoring_an=scorer
    env._enabled_controls=set(ENABLED_CONTROLS)-{'«runPython»','«imageGen»','«audioGen»'}
    report=dict(attempts=0,exact=0,absent=0,absent_exact=0,empty=0,forced=0,steps=0)
    with evaluation(an,scorer):
        for j,q in enumerate(questions):
            random.seed(seed+j)
            torch.manual_seed(seed+j)
            wm.reset_memory()
            env.question=q
            env.reset()
            if wm.byte_shutter:
                wm.byte_shutter.learn(wm,env.get_initial_context())
            wm.register_prompt_tokens(env.get_initial_context())
            wm.activate_context(env.get_initial_context())
            for i in range(env.max_steps):
                tokens=env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens,read_only=True)
                if i:
                    wm.step_decay_activation()
                logits,_=an(wm.get_compact_state_activated(env.get_option_tokens()))
                action=int(torch.distributions.Categorical(logits=logits).sample() if sample else logits.argmax())
                an.select_transition(action)
                _,_,done,info=env.step(action)
                report['steps']+=1
                if done:
                    break
            absent=' '+normalize(q['answer'])+' ' not in ' '+normalize(' '.join(q['context_tokens']))+' '
            report['attempts']+=1
            report['exact']+=int(info['exact_match'])
            report['absent']+=int(absent)
            report['absent_exact']+=int(absent and info['exact_match'])
            report['empty']+=int(not info['output_tokens'])
            report['forced']+=int(info.get('forced_submit',False))
    return report


def compare(seed,n):
    random.seed(seed)
    torch.manual_seed(seed)
    blank=new_state(direct_pack=True)
    trained=copy.deepcopy(blank)
    summary=examples.initialize(trained,seed=seed)
    used={k for k,_,_ in examples.compatible_examples(blank['wm_state']['input_mode'])}
    questions=panel(seed,n,used)
    results=dict(seed=seed,pretraining=summary)
    for name,sample in [('greedy',False),('sampled',True)]:
        results[name]=dict(blank=evaluate(blank,questions,seed,sample),
                           pretrained=evaluate(trained,questions,seed,sample))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recover',type=Path,help='Recover examples once before testing')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--questions',type=int,default=200)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.recover:
        print(json.dumps(seed_from_checkpoint(args.recover)),flush=True)
    print(json.dumps(compare(args.seed,args.questions),indent=2))
