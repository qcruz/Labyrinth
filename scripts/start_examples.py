"""Append successful demonstrations outside the model. Read them only at initialization."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from scripts import example_retention as retention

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
    """Refresh equal-quality successes and retire the oldest compatible examples."""
    if not steps or len(plan)!=len(steps):
        raise ValueError('Missing demonstration steps')
    stream = BytesIO()
    torch.save((steps,scorer),stream)
    if stream.tell() > retention.MAX_BYTES:
        return 0
    key, label = prompt_id(q), label_key(q)
    quality = (len(plan), -int(scorer is not None))
    with closing(sqlite3.connect(PATH,timeout=2)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("""CREATE TABLE IF NOT EXISTS examples (
        mode TEXT, key TEXT, label TEXT, prompt TEXT, answer TEXT, plan TEXT, length INTEGER,
        ranked INTEGER, origin TEXT, example BLOB, PRIMARY KEY(mode,key))""")
        old = db.execute("SELECT label,length,ranked FROM examples WHERE mode=? AND key=?",
                         (mode,key)).fetchone()
        if old and (old[0] != label or quality > (old[1],-old[2])):
            return 0
        cur = db.execute("INSERT OR REPLACE INTO examples VALUES (?,?,?,?,?,?,?,?,?,?)",
            (mode,key,label,json.dumps(q['context_tokens']),answer(q),json.dumps(plan),
             len(plan),int(scorer is not None),origin,stream.getvalue()))
        if mode in retention.VERSIONS:
            _, discard = retention.select(db)
            # Clean up pre-existing duplicates gradually to bound write latency.
            # Readers always see the capped selection, even during migration.
            if (cur.lastrowid,) in discard:
                db.rollback()
                return 0
            db.executemany("DELETE FROM examples WHERE rowid=?", discard[:32])
        return int(not old or quality < (old[1],-old[2]))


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


def compatible_examples(mode):
    if mode != 'encoded_v1':
        yield from demonstrations(mode)
        return
    if not PATH.exists():
        return
    from src.world_model.graph_records import upgrade
    def convert(step):
        ctx, options, target = step
        return upgrade(ctx), options, target
    with closing(sqlite3.connect(PATH)) as db:
        db.execute('BEGIN')
        selected, _ = retention.select(db, retention.retired_labels(PATH.parent))
        for rid, version, key, _, _ in selected:
            blob, = db.execute("SELECT example FROM examples WHERE rowid=?", (rid,)).fetchone()
            steps, rank = torch.load(BytesIO(blob), map_location='cpu', weights_only=True)
            if version == 'direct_v1':
                steps = list(map(convert, steps))
                rank = convert(rank) if rank else None
            yield key, steps, rank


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
        if mode == 'encoded_v1' and getattr(getattr(env,'_wm',None),'round_tests',False):
            mode = retention.CURRENT if getattr(env._wm, "sparse_reward", False) else retention.PRIOR_ROUND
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
    for _,steps,rank in compatible_examples(wm.input_mode):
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
