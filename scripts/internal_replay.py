"""Optional sleep experiment. Nothing here starts a trainer or writes a database."""
import copy
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch

from src.data_generators.replay_labels import answer, label_key, media, normalize, prompt_id
from src.world_model.internal_observations import record, recall

MODES = ('off', 'observe', 'priority', 'learned')
ACTIVE = MODES[2:]
# In-memory graph writes are isolated on a fresh disposable graph per route.
TOOLS = {'«runPython»','«generate»','«generateConstrained»'}
WRITES = {'«absorb»','«absorbWeak»','«absorbSelective»'}
LOCAL = {'«'+name+'»' for name in """
optionState submit query_forward query_backward decompose rephrase query_direct
query_compare query_sequence suppress dampen gate isolate contrast refine probe
writeText appendText clearText readActivation query_edge converge writeTop
readFiltered query_rank writePivot writeSequence rewind bridge cluster sortByEdge
consensus histogram equilibrate spread
""".split()} | WRITES | TOOLS


def recorded_only(plan, experience):
    tools = experience.get("tools",{})
    return bool(set(plan)-LOCAL) or any(
        action in TOOLS and i not in tools for i,action in enumerate(plan))


def configure(state, wm, config):
    mode = config.get('internal_replay','off')
    if mode not in MODES:
        mode = 'off'
    if state.get('mode','off') != mode:
        # Keep the ordinary curriculum evidence separate from replay trials.
        if (state.get('mode') in ACTIVE) != (mode in ACTIVE):
            keys = ('tier','streak','tested','solved','epochs','last_sleep_replay','reflection')
            outgoing = {k:state.pop(k) for k in keys if k in state}
            state.update(state.pop('other_curriculum',{}))
            state['other_curriculum'] = outgoing
        # A missing interval must never count as an observed future window.
        if wm.internal_observations:
            wm.internal_observations['pending'] = []
        state.pop('corrections',None)
    state['mode'] = mode
    state['library_enabled'] = bool(config.get('replay_library',False))


def increment(state, reason):
    counts = state.setdefault('audit',{})
    counts[reason] = counts.get(reason,0)+1


def capture(wm, env, q, info, action, reward, prediction, value, confidence,
            novelty, activation, ctx, options, index):
    state = env.replay_state
    trace = env.replay_trace
    seq = wm.internal_observations.get('count',0)+len(trace)+1
    if state['mode'] in ACTIVE and seq%8 == 0:
        # Recompute forecasts from the pre-action input, never the answer label.
        bank = state.setdefault('corrections',{})
        bank[seq] = (ctx.detach().cpu().clone(),options.detach().cpu().clone(),index)
        if len(bank)>240:
            bank.pop(next(iter(bank)))
    trace.append(dict(tool=info.get("_tool_trace"),action=action,reward=float(reward),prediction=prediction,
                      value=value,confidence=confidence,novelty=novelty,activation=activation))
    if 'outcome' not in info:
        return
    key = prompt_id(q) if q and q.get('context_tokens') else 'fallback'
    ids = record(wm,key,trace)
    events = wm.internal_observations['events']
    start,end = events[ids[0]],events[ids[-1]]
    info['_episode'] = dict(ids=ids,tools={i:t['tool'] for i,t in enumerate(trace) if t['tool'] is not None},
        activation=start['activation'],
        reward=start['signals']['future_return'], novelty=start['signals']['novelty'],
        error=end['signals']['error'], value_change=end['signals']['value']-start['signals']['value'])
    trace.clear()


def features(q, wm):
    data = q.get('experience',{})
    graph = wm.internal_observations
    events = graph.get('events',{})
    # Persist mature statistics with the recipe before the event ring expires.
    values = [events[i] for i in data.get('ids',[]) if i in events]
    if values and data['ids'][0] in events:
        first = values[0]['signals']
        if 'realized_rate' in first:
            data['rate'] = first['realized_rate']
        data['surprise'] = max(x['edges'].get('«error_very_high»',0.)+
                               x['edges'].get('«error_very_low»',0.) for x in values)
    plan = q.get('plan',[])
    prior = []
    for token in plan:
        links = graph.get('associations',{}).get(token,{})
        n = sum(v for k,v in links.items() if k.startswith('«reward_'))
        prior.append(links.get('«reward_very_high»',0.)/(1+n))
    context_return = recall(graph,data.get('activation',[]),plan[0]) if plan else 0.
    tokens = q.get('context_tokens',[])
    familiarity = sum(t in wm.vocab for t in tokens)/max(1,len(tokens))
    return [math.tanh(data.get('reward',0.)/3), math.tanh(abs(data.get('error',0.))),
            data.get('novelty',0.), 1/max(1,len(plan)), math.tanh(data.get('rate',0.)),
            math.tanh(data.get('value_change',0.)), data.get('surprise',0.),
            sum(prior)/max(1,len(prior)), min(q.get('verified',0)/5,1.),math.tanh(context_return/3),
            familiarity,min(len(tokens)/32,1.),min(len(q.get('distractors',[]))/7,1.)]


def choose(state, wm, kind, bank, limit, epoch):
    """Prompt split is permanent. Reserve exploration slots for rarely used items."""
    x = {k:features(q,wm) for k,q in bank.items()}
    if not x:
        return [],x
    weights = state.setdefault('selector',{}).setdefault(kind,[])
    weights.extend([0.]*(len(next(iter(x.values())))-len(weights)))
    def score(k):
        learned = sum(w*v for w,v in zip(weights,x[k])) if state['mode']=='learned' else 0.
        return sum(x[k][:10])/10 + learned + 1/(1+bank[k].get('visits',0))
    rng = random.Random(epoch)
    # Do not select the guard panel according to the learned weights it supervises.
    held = [k for k in bank if int(k,16)%4==0]
    rng.shuffle(held)
    held = held[:limit//4]
    limit -= len(held)
    ordered = sorted((k for k in bank if int(k,16)%4),key=score,reverse=True)
    keep = ordered[:limit*3//4]
    rest = ordered[len(keep):]
    keep += rng.sample(rest,min(limit-len(keep),len(rest)))
    for k in keep:
        bank[k]['visits'] = bank[k].get('visits',0)+1
    return keep+held,x


def update_selector(state,kind,groups,x,report):
    """Fit a linear utility estimate to the measured improvement on other prompts."""
    if state['mode']!='learned' or 'after' not in report or not math.isfinite(report['after']):
        return
    train = [x[k] for k in groups if int(k,16)%4]
    means = [sum(col)/len(train) for col in zip(*train)]
    gain = math.tanh(100*(report['before']-report['after']))
    if not report['accepted']:
        gain = min(gain,0.)
    weights = state['selector'][kind]
    error = gain-sum(a*b for a,b in zip(weights,means))
    for i,v in enumerate(means):
        weights[i] = max(-1.,min(1.,weights[i]+.03*error*v))
    report['utility'] = gain
    report['selector_weights'] = list(weights)


def correction(state,wm,policy):
    """Guarded head-only correction with chronological validation and mature targets."""
    events = wm.internal_observations.get('events',{})
    rows = []
    for idx,inputs in state.get('corrections',{}).items():
        signals = events.get(idx,{}).get('signals',{})
        if 'realized_rate' in signals:
            rows.append((inputs,signals))
    report = dict(samples=len(rows),accepted=False)
    if len(rows)<64:
        return report
    # Keep a full 256-action gap so train labels cannot cross into validation.
    valid = rows[-16:]
    train = sorted(rows[:-48],key=lambda r:abs(r[1]['error'])+abs(r[1]['value_error']),reverse=True)[:48]
    def loss(batch):
        terms = []
        for (ctx,opts,idx),s in batch:
            _,value = policy((ctx,opts))
            terms.append(torch.stack(((policy.last_reward_pred[idx]-s['reward']).square(),
                                      (value.reshape(())-s['realized_rate']).square())))
        return torch.stack(terms).mean(0)
    params = list(policy.reward_head.parameters())+list(policy.value_head.parameters())
    saved = [p.detach().clone() for p in params]
    before = loss(valid).detach()
    try:
        with torch.enable_grad():
            grads = torch.autograd.grad(loss(train).sum(),params)
        scale = .001/max(1.,sum(float(g.square().sum()) for g in grads)**.5)
        with torch.no_grad():
            for p,g in zip(params,grads):
                p.add_(g,alpha=-scale)
        after = loss(valid).detach()
        if torch.isfinite(after).all():
            report.update(before=before.tolist(),after=after.tolist(),
                          accepted=bool((after<=before).all() and after.sum()<before.sum()))
    finally:
        if not report['accepted']:
            with torch.no_grad():
                for p,old in zip(params,saved):
                    p.copy_(old)
    return report


def library_questions(folder):
    """Read questions only. Rebuild candidates with this checkpoint's vocabulary."""
    from scripts.pretrain_experience import read_records
    manifest = json.loads((folder/'manifest.json').read_text())
    shards = manifest['shards']
    if any(name!=f'part-{i:04}.pt' or (folder/name).is_symlink()
           for i,name in enumerate(shards)):
        raise ValueError('Invalid experience shard')
    for row in read_records(folder,shards):
        if row['split']=='train' and row['scorer']:
            yield row['question']


def reflect(state,wm,policy,scorer,epoch,guarded_step):
    from scripts.experience_library import Replay
    from scripts.sandbox_eval import evaluation
    from src.data_generators.textprod_db import DB_PATH
    report = dict(epoch=epoch,mode=state['mode'])
    with evaluation(policy,scorer):
        graph = copy.deepcopy(wm)
        replay = Replay(graph,policy,scorer)
        replay.allowed = LOCAL-WRITES
        replay.env.exact_only = True
        bank_state = state.get('experiment',{})
        ranking = dict(bank_state.get('ranking',{}))
        policy_bank = bank_state.get('policy',{})
        external = {}
        if state.get('library_enabled'):
            try:
                folder = Path.home()/'SummertalkTrials'/'experience01'
                external = {prompt_id(q):q for q in library_questions(folder)
                            if q.get('context_tokens') and answer(q) and not media(q)}
            except (OSError,KeyError,ValueError,RuntimeError,EOFError) as exc:
                report['library_error'] = str(exc)[:160]
        report['library_loaded'] = len(external)
        # Honor database retirements for historical copies, including library rows.
        retired = set()
        if Path(DB_PATH).exists():
            retired.update(json.loads(Path(DB_PATH).read_text()).get("stats",{}).get("retired_labels",()))
        def valid(k,q):
            return (k==prompt_id(q) and label_key(q) not in retired and
                    ' '+normalize(answer(q))+' ' not in ' '+normalize(' '.join(q['context_tokens']))+' ')
        keys = list(external)
        random.Random(epoch).shuffle(keys)
        for k in keys:
            q = external[k]
            if k not in ranking and valid(k,q):
                ranking[k] = dict(q,answer=answer(q),external=True)
        for kind,model,bank,limit in [('policy',policy,policy_bank,64),('ranking',scorer,ranking,256)]:
            eligible = {k:q for k,q in bank.items() if valid(k,q)}
            selected,x = choose(state,wm,kind,eligible,limit,epoch)
            groups = {}
            reasons = Counter()
            writes = 0
            for k in selected:
                q = bank[k]
                if kind=='ranking':
                    row = replay.ranking(q,epoch)
                    if row:
                        groups[k] = [row]
                        reasons['library_used' if q.get('external') else 'local_used'] += 1
                    continue
                plan = q['plan']
                if recorded_only(plan,q.get('experience',{})):
                    reasons['recorded_only'] += 1
                    continue
                if set(plan)&WRITES:
                    if writes>=2:
                        reasons['deferred'] += 1
                        continue
                    writes += 1
                    isolated = Replay(copy.deepcopy(wm),policy,scorer)
                    isolated.allowed = LOCAL
                    isolated.env.exact_only = True
                    trace = isolated.run(q,plan,capture=True)
                    del isolated
                else:
                    trace = replay.run(q,plan,capture=True)
                if trace and trace['exact']:
                    groups[k] = trace['steps']
                    q['verified'] = q.get('verified',0)+1
                else:
                    reasons['failed_recheck'] += 1
            outcome = guarded_step(model,groups,graph._control_token_ids)
            outcome.update(reasons,selected=len(selected),excluded=len(bank)-len(eligible))
            update_selector(state,kind,groups,x,outcome)
            report[kind] = outcome
        report['correction'] = correction(state,wm,policy)
    state['reflection'] = report
    return report
