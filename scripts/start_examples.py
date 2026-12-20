"""Append successful demonstrations outside the model. Read them only at initialization."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3

import torch
from torch.nn import functional as F

from src.data_generators.replay_labels import answer, label_key, media, normalize, prompt_id

PATH = Path(__file__).resolve().parents[1]/'data'/'start_examples.sqlite3'


def eligible(q, plan, info):
    if not q or media(q) or not q.get('context_tokens') or not info.get('exact_match'):
        return False
    if info.get('forced_submit') or not plan or plan[-1]!='«submit»':
        return False
    target = normalize(answer(q))
    return bool(target) and ' '+target+' ' not in ' '+normalize(' '.join(q['context_tokens']))+' '


def save(mode, q, plan, steps, scorer=None, *, origin='online'):
    """One example per prompt and representation. Replace only with a shorter success."""
    if not steps or len(plan)!=len(steps):
        raise ValueError('Missing demonstration steps')
    stream = BytesIO()
    torch.save((steps,scorer),stream)
    with closing(sqlite3.connect(PATH,timeout=2)) as db, db:
        db.execute('''CREATE TABLE IF NOT EXISTS examples (
        mode TEXT, key TEXT, label TEXT, prompt TEXT, answer TEXT, plan TEXT, length INTEGER,
        ranked INTEGER, origin TEXT, example BLOB, PRIMARY KEY(mode,key))''')
        db.execute('''INSERT INTO examples VALUES (?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(mode,key) DO UPDATE SET plan=excluded.plan, length=excluded.length,
        ranked=excluded.ranked, origin=excluded.origin, example=excluded.example
        WHERE excluded.label=examples.label AND
        (excluded.length<examples.length OR
        (excluded.length=examples.length AND excluded.ranked>examples.ranked))''',
        (mode,prompt_id(q),label_key(q),json.dumps(q['context_tokens']),answer(q),
         json.dumps(plan),len(plan),int(scorer is not None),origin,stream.getvalue()))
        return db.total_changes


def summarize(mode):
    if not PATH.exists():
        return dict(prompts=0,steps=0,ranked=0)
    with closing(sqlite3.connect(PATH)) as db:
        values=db.execute('SELECT count(*),sum(length),sum(ranked) FROM examples WHERE mode=?',
                          (mode,)).fetchone()
        return dict(zip(('prompts','steps','ranked'),[v or 0 for v in values]))


def demonstrations(mode):
    if not PATH.exists():
        return
    path=PATH.parent/'textprod_db.json'
    retired=set(json.loads(path.read_text()).get('stats',{}).get('retired_labels',())) if path.exists() else set()
    with closing(sqlite3.connect(PATH)) as db:
        for key,label,blob in db.execute('SELECT key,label,example FROM examples WHERE mode=? ORDER BY key',(mode,)):
            if label not in retired:
                rows,rank=torch.load(BytesIO(blob),map_location='cpu',weights_only=True)
                yield key,rows,rank


def begin(state,env):
    env.replay_state=None
    env.exact_only=state.get('exact_only',False) or state.get('mode') in ('learned','priority')
    env.precision_alpha=min(2.,.5+state.get('answers',0)/32000)
    env.start_examples=state


def collect(env,mode,q,plan,info,contexts,options,actions):
    state=env.start_examples
    state['answers']=state.get('answers',0)+1
    if not q or media(q) or not q.get('context_tokens') or not answer(q):
        return
    if ' '+normalize(answer(q))+' ' in ' '+normalize(' '.join(q['context_tokens']))+' ':
        return
    if not eligible(q,plan,info):
        return
    steps=[(c.detach().cpu().clone(),o.detach().cpu().clone(),a)
           for c,o,a in zip(contexts[-len(plan):],options[-len(plan):],actions[-len(plan):])]
    rank=None
    if info.get('submit_data') and info.get('selected_slot'):
        d=info['submit_data']
        rank=(d['ctx_t'].cpu().clone(),d['opt_t'].cpu().clone(),info['selected_slot']-1)
    try:
        if save(mode,q,plan,steps,rank):
            state['examples_saved']=state.get('examples_saved',0)+1
    except (sqlite3.Error,OSError) as exc:
        print('Could not save starting example:',exc,flush=True)


def finish(state,env):
    state['epochs']=state.get('epochs',0)+1
    return dict(exact_only=env.exact_only,precision_alpha=env.precision_alpha,
                question_sampling='uniform_active',examples_saved=state.get('examples_saved',0))


def initialize(state, passes=6, seed=42):
    """Fit only epoch-zero networks. Keep the new graph, counters and PPO optimizers fresh."""
    from scripts.train_focused import build_an
    from scripts.pretrain_experience import batches
    from src.world_model import TokenGraphWorldModel
    if state['epoch']!=0 or state.get('pretraining'):
        raise ValueError('Expected a new blank checkpoint')
    wm=TokenGraphWorldModel()
    wm.load_state_dict(state['wm_state'])
    policy,ranking=[],[]
    def row(step):
        ctx,opts,target=step
        return dict(ctx=ctx,opts=opts,target=target)
    n=0
    for _,steps,rank in demonstrations(wm.input_mode):
        n+=1
        policy.extend(map(row,steps))
        if rank is not None:
            ranking.append(row(rank))
    if not policy:
        raise ValueError('No compatible starting examples yet. Blank checkpoints remain available.')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for name,rows in [('an_state',policy),('scoring_an_state',ranking)]:
            if not rows:
                continue
            model=build_an(wm)
            model.load_state_dict(state[name])
            opt=torch.optim.Adam(model.parameters(),lr=.0003)
            for epoch in range(passes):
                for ctx,opts,targets,_ in batches(rows,{},32,seed+epoch):
                    opt.zero_grad(set_to_none=True)
                    logits,_=model((ctx,opts))
                    F.cross_entropy(logits,targets).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
                    opt.step()
            state[name]=model.state_dict()
    state['pretraining']=dict(prompts=n,steps=len(policy),ranked=len(ranking),passes=passes,seed=seed)
    return state['pretraining']
