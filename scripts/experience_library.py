"""Collect TextProd demonstrations on a disposable direct-pack checkpoint."""
import argparse
from collections import ChainMap, Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import shutil

import torch

from scripts.sandbox_eval import ProbeEnv
from scripts.train_focused import build_an
from scripts.train_incremental import ENABLED_CONTROLS
from src.world_model import TokenGraphWorldModel

ROOT = Path(__file__).resolve().parents[1]
SUB = '«submit»'
# Only run controls with no persistent writes, external calls or generated code.
PLANS = [
    ('«writeText»','«appendText»',SUB),
    ('«writeTop»',SUB),
    ('«readActivation»',SUB),
    ('«readFiltered»',SUB),
    ('«writeTop»','«writeSequence»',SUB),
    ('«writeTop»','«readFiltered»',SUB),
]
SAFE = {a for plan in PLANS for a in plan} | {'«query_forward»','«query_backward»','«dampen»','«refine»','«isolate»','«gate»','«optionState»','«clearText»'}


class Overlay(ChainMap):
    # Activation replaces existing edge records. Never mutate the source graph.
    def __len__(self):
        return len(self.maps[-1])


def key(q):
    return sha256(' '.join(' '.join(q['context_tokens']).casefold().split()).encode()).hexdigest()


def eligible(rows, seed):
    items = list(rows)
    random.Random(seed).shuffle(items)
    seen = set()
    for q in items:
        if not (q.get('id') and q.get('context_tokens') and q.get('correct_count')
                and isinstance(q.get('answer'), str) and q['answer'].strip()):
            continue
        if any(q.get(k) for k in ('image','audio','generate','media_target')):
            continue
        k = key(q)
        if k in seen:
            continue
        seen.add(k)
        yield {f:q[f] for f in ('id','context_tokens','answer','distractors','q_type','source') if f in q}


def load(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(state.pop('wm_state'))
    if wm.input_mode != 'direct_v1':
        raise ValueError('Expected a direct_v1 checkpoint')
    an, scorer = build_an(wm), build_an(wm)
    an.load_state_dict(state['an_state'])
    scorer.load_state_dict(state['scoring_an_state'])
    return wm, an.eval(), scorer.eval(), state['epoch']


class RecordedProbe(ProbeEnv):
    """Only a matching recorded request may supply a tool result during replay."""
    def _dispatch_control(self, chosen, info):
        if chosen in {"«runPython»","«generate»","«generateConstrained»"}:
            trace = self.recorded.get(self.step_count-1)
            if trace is None or self._tool_input() != trace[0]:
                self.invalid_trace = True
                return 0.
            return self._activate_tool_output(trace[1])
        return super()._dispatch_control(chosen,info)


class Replay:
    def __init__(self, wm, policy, scorer):
        self.wm, self.policy, self.scorer = wm, policy, scorer
        self.env = RecordedProbe(max_rounds=1)
        self.env.set_tools(wm, an=policy, teach_controls=False)
        self.env._enabled_controls = set(ENABLED_CONTROLS)
        self.env._scoring_an = scorer
        self.base = wm._edges
        self.prompt = None

    def reset(self, q):
        g, env = self.wm, self.env
        g._edges = Overlay({}, self.base)
        g.pack_nodes, g.pack_links = {}, {}
        g.reset_memory()
        env.question = q
        env.invalid_trace = False
        env.recorded = q.get('experience',{}).get('tools',{})
        env.reset()
        prompt = tuple(env.get_initial_context())
        if self.prompt != prompt:
            g.activate_context(prompt)
            self.prompt = prompt
            self.snapshot = (dict(g._ctx_activation),dict(g._ctx_activation_count),dict(g._edges.maps[0]))
        else:
            active,counts,overlay = self.snapshot
            g._ctx_activation.update(active)
            g._ctx_activation_count.update(counts)
            g._edges.maps[0].update(overlay)

    @torch.no_grad()
    def run(self, q, plan=None, capture=False):
        self.reset(q)
        g, env = self.wm, self.env
        steps = []
        for i in range(len(plan) if plan else 6):
            tokens = env.get_problem_tokens()
            if tokens and (capture or not plan):
                g.observe_tokens(tokens, read_only=True)
            if i:
                g.step_decay_activation()
            controls = list(env.options)
            if plan and plan[i] not in controls:
                return None
            if capture or not plan:
                ctx, opts = g.get_compact_state_activated(env.get_option_tokens())
                logits, _ = self.policy((ctx,opts))
            action = controls.index(plan[i]) if plan else int(logits.argmax())
            name = controls[action]
            if name not in getattr(self, 'allowed', SAFE):
                return None
            if capture or not plan:
                self.policy.select_transition(action)
            if capture:
                act = dict(g._ctx_activation)
                fam = g.compute_familiarity()
                fp = g.compute_activation_fingerprint()
            _, reward, done, info = env.step(action)
            if env.invalid_trace:
                return None
            step = dict(action=name, target=action, reward=float(reward))
            if capture:
                delta = {j:g._ctx_activation.get(j,0.)-act.get(j,0.)
                         for j in act.keys() | g._ctx_activation.keys()
                         if g._ctx_activation.get(j,0.) != act.get(j,0.)}
                step.update(ctx=ctx.half(), opts=opts.half(), controls=controls,
                            next_ctx=g.get_compact_state_activated([])[0].half(),
                            activation_delta=delta, buffer=list(env.string_buffer),
                            token_buffer=env.token_buffer, familiarity=fam,
                            familiarity_after=g.compute_familiarity(), fingerprint=fp,
                            fingerprint_after=g.compute_activation_fingerprint())
            steps.append(step)
            if done:
                if name != SUB or (plan and i+1 != len(plan)):
                    return None
                return dict(steps=steps, output=info['selected'], exact=bool(info['exact_match']),
                            hit=bool(info['correct']), extra=info['extra_chars'])
        return None

    @torch.no_grad()
    def ranking(self,q,seed):
        # Labelled multiple choice from the source DB, independent of open production.
        self.reset(q)
        names = {}
        for name in [q['answer'], *(q.get('distractors') or [])]:
            if isinstance(name,str) and name.strip() and all(t in self.wm.vocab for t in name.split()):
                names.setdefault(' '.join(name.casefold().split()),name)
        if q['answer'] not in names.values() or len(names)<2:
            return None
        pool = list(names.values())[:8]
        random.Random(str(seed)+key(q)).shuffle(pool)
        ctx, opts = self.env._get_scoring_state([n.split() for n in pool])
        if len(torch.unique(opts.half(),dim=0)) != len(pool):
            return None
        logits,_ = self.scorer((ctx,opts))
        target = pool.index(q['answer'])
        hard = max((i for i in range(len(pool)) if i!=target), key=lambda i:float(logits[i]))
        return dict(ctx=ctx.half(), opts=opts.half(), target=target, candidates=pool,
                    hard_negative=hard, original_scores=logits.tolist(), source='database')

    def collect(self,q,seed):
        ranking = self.ranking(q,seed)
        tested = {}
        def attempt(plan):
            if plan not in tested:
                tested[plan] = self.run(q,plan)
            return tested[plan]
        greedy = self.run(q)
        if greedy:
            tested[tuple(s['action'] for s in greedy['steps'])] = greedy
        for plan in PLANS:
            outcome = attempt(plan)
            if outcome and outcome['exact'] and len(plan)==2:
                break
        successes = [p for p,r in tested.items() if r and r['hit']]
        for p in successes:
            for n in range(1,len(p)-1):
                for sub in combinations(p[:-1],n):
                    attempt(sub+(SUB,))
        def cost(p):
            r = tested[p]
            return (not r['exact'], r['extra'], len(p))
        good = [p for p,r in tested.items() if r and r['hit']]
        verified = None
        for p in sorted(good,key=cost):
            r = self.run(q,p,True)
            if r and r['hit'] and r['output']==tested[p]['output']:
                verified = r
                for i,s in enumerate(r['steps']):
                    s['remaining'] = len(p)-i
                break
        if not (verified or ranking):
            return None
        return dict(question=q, group=key(q), split='validation' if int(key(q)[:8],16)%10==0 else 'train',
                    policy=verified, scorer=ranking,
                    alternatives=[dict(plan=list(p),output=r['output'],hit=r['hit'],exact=r['exact'])
                                  for p,r in tested.items() if r])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/incremental_v44_rewhead.pt')
    parser.add_argument('--limit',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if not 1<=args.limit<=5000:
        parser.error('limit must be between 1 and 5000')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    frozen=args.out/'source.pt'
    with args.checkpoint.open('rb') as src, frozen.open('xb') as dst:
        shutil.copyfileobj(src,dst)
    with frozen.open('rb') as f:
        import hashlib
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    wm,an,scorer,epoch=load(frozen)
    replay=Replay(wm,an,scorer)
    rows=json.loads((ROOT/'data/textprod_db.json').read_text())['questions']
    counts=Counter()
    chunk=[]
    shards=[]
    def flush():
        name=f'part-{len(shards):04}.pt'
        with (args.out/name).open('xb') as f:
            torch.save(chunk,f)
        shards.append(name)
        chunk.clear()
        print(dict(counts),flush=True)
    print('Source epoch',epoch,flush=True)
    for q in eligible(rows,args.seed):
        counts['attempted']+=1
        record=replay.collect(q,args.seed)
        if record:
            chunk.append(record)
            counts['scorer']+=int(bool(record['scorer']))
            if record['policy']:
                counts['policy']+=1
                counts['exact']+=int(record['policy']['exact'])
                counts['steps']+=len(record['policy']['steps'])
            if len(chunk)==100:
                flush()
        if counts['policy']>=args.limit:
            break
    if chunk:
        flush()
    with (args.out/'manifest.json').open('x') as f:
        json.dump(dict(version=1,epoch=epoch,sha256=digest,seed=args.seed,
                       counts=counts,shards=shards),f,indent=2)


if __name__=='__main__':
    main()
