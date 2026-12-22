"""Run python3 -m scripts.audit_sparse_reward in a disposable project copy.

Required inputs are the incremental checkpoint and data/textprod_db.json.
Collect a single fixed-policy trace with graph sequence learning disabled.
Compare feedback signs and an experimental value readout on identical actions.
The experiment does not train the policy or estimate post-update accuracy.
"""
from collections import Counter
import json
import random
from pathlib import Path
import torch
from scripts.audit_byte_readout import panels
from scripts.run_sandbox_snapshot import load_checkpoint
from scripts.self_test_round import ObservationRound
from scripts.train_incremental import ENABLED_CONTROLS
from scripts.train_focused import collect_episodes
from src.world_model.byte_test import pearson


@torch.no_grad()
def collect():
    random.seed(421)
    torch.manual_seed(421)
    torch.set_num_threads(1)
    graph, policy, scorer, textgen, epoch = load_checkpoint()
    questions = json.loads(Path('data/textprod_db.json').read_text())['questions']
    test, train, _ = panels(questions, seed=421)
    print('Checkpoint',epoch,flush=True)
    # One disposable graph. Disable long-term sequence writes across prompts.
    graph.observe_sequence = lambda *args, **kwargs: None
    rows = []
    for prefix, actual, _ in train + test:
        env = ObservationRound(prefix,lambda: actual,True)
        env.set_tools(graph,an=policy,textgen=textgen,teach_controls=False)
        env._enabled_controls = set(ENABLED_CONTROLS)
        env._scoring_an = scorer
        steps, hit, *_ = collect_episodes(graph,policy,env,batch_size=1)
        _, value = policy(steps[0][:2])
        rows.append(dict(hit=int(hit),actual=actual,conf=float(policy.last_confidence),
                         nov=float(policy.last_novelty),state=policy.last_value_input.clone(),
                         reward=steps[0][8],value=float(value),
                         old=[s[8]-s[7][1] for s in steps],
                         states=torch.stack([s[7][0] for s in steps])))
        if len(rows)%100==0:
            print(len(rows),sum(r['hit'] for r in rows),flush=True)
    return rows,len(train)


def payout(hit, confidence, novelty, bonus=.5):
    """Confirmed exact matches earn 3.5 plus at most half the base rate."""
    if not hit:
        return 0.
    return 3.5 * (1. + bonus * max(0., min(1., novelty-confidence)))


def compare(rows, split, bonus=.5, relative=False):
    """Model average-reward TD on fixed trajectories. No steps cross the split."""
    from torch import nn
    torch.manual_seed(421)
    states = [r['states'] for r in rows]
    width = states[0].shape[1]
    critic = nn.Sequential(nn.Linear(width, width-6), nn.ReLU(), nn.Linear(width-6,1))
    # Initialize relative values at zero. Baseline is the historical mean
    # per completed round. Only the terminal action realizes a reward.
    nn.init.zeros_(critic[-1].weight)
    nn.init.zeros_(critic[-1].bias)
    optimizer = torch.optim.Adam(critic.parameters(), lr=.0001)
    values = [payout(r['hit'],r['conf'],r['nov'],bonus) for r in rows]
    if relative:
        # Typical exposure earns the baseline. Use only prior observations.
        mean = .5
        for i,r in enumerate(rows):
            excess = max(0.,r['nov']-mean)/max(1e-8,1.-mean)
            values[i] = 3.5*r['hit']*(1+bonus*excess*(1-r['conf']))
            mean += (r['nov']-mean)/(i+1)
    avg = 0.
    for i in range(split-1):
        with torch.no_grad():
            following = critic(states[i+1][0]).item()
        target = values[i] - avg + following
        # Full return through the current prediction, then bootstrap once.
        loss = (critic(states[i])-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(),.5)
        optimizer.step()
        avg += (values[i]-avg)/(i+1)
    with torch.no_grad():
        # Relative values have an arbitrary additive offset. Center on train only.
        center = critic(torch.stack([s[0] for s in states[:split]])).mean().item()
        estimates = [critic(s).flatten()-center for s in states[split:]]
    credit = [(r-avg+following[0]-now).mean().item()
              for r,now,following in zip(values[split:],estimates,estimates[1:])]
    observed = values[split:]
    def mse(pred):
        return sum((a-b)**2 for a,b in zip(pred,observed))/len(observed)
    pred = [avg+v[0].item() for v in estimates]
    wins = [v for v in values if v]
    bounded = [r-avg+max(-.25*avg,min(.25*avg,(v[0]-u).mean().item()))
               for r,u,v in zip(observed,estimates,estimates[1:])]
    return dict(relative=relative,boosted=sum(v>3.5 for v in wins),
                bounded_positive_hits=sum(a>0 and y>0 for a,y in zip(bounded,observed)),
                bounded_positive_misses=sum(a>0 and y==0 for a,y in zip(bounded,observed)),
                bonus=bonus, mean_hit=sum(wins)/max(1,len(wins)),
                min_hit=min(wins,default=None),max_hit=max(wins,default=None),
                train_average=avg, test_average=sum(observed)/len(observed),
                constant_mse=mse([avg]*len(pred)),state_mse=mse(pred),
                state_correlation=pearson(pred,observed),
                zero_relative_value_positive_hits=sum(y>avg and y>0 for y in observed[:-1]),
                zero_relative_value_positive_misses=sum(y>avg and y==0 for y in observed[:-1]),
                test_positive_hits=sum(c>0 and y>0 for c,y in zip(credit,observed)),
                test_positive_misses=sum(c>0 and y==0 for c,y in zip(credit,observed)),
                test_credited_hits=sum(y>0 for y in observed[:-1]),test_credited=len(credit))


def report(rows, split):
    torch.set_num_threads(1)
    for group in (rows,rows[split:]):
        hits = [r for r in group if r['hit']]
        misses = [r for r in group if not r['hit']]
        def positive(part):
            return sum(sum(r['old'])>0 for r in part)
        print(json.dumps(dict(terminal_positive_hits=sum(r['old'][-1]>0 for r in hits),
            terminal_positive_misses=sum(r['old'][-1]>0 for r in misses),
            rounds=len(group),hits=len(hits),correct_bytes=Counter(r['actual'] for r in hits),
            spaces=sum(r['actual']==32 for r in group),
            positive_hits=positive(hits),positive_misses=positive(misses),
            zero_credit=sum(sum(r['old'])==0 for r in group),
            conf_reward=pearson([r['conf'] for r in group],[r['reward'] for r in group]),
            reward_hit=pearson([r['reward'] for r in group],[r['hit'] for r in group]))))
    for bonus in [0.,.5]:
        print(json.dumps(compare(rows,split,bonus)))


    print(json.dumps(compare(rows,split,.5,True)))


if __name__=='__main__':
    report(*collect())
