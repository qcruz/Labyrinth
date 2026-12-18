"""Small isolated TextProd trials using fixed prompts and the normal PPO update."""
import argparse
import json
import random
import time

import torch

from scripts.capacity_trial import maintain, sizes
from scripts.sandbox_eval import ProbeEnv, probe, compare, evaluation
from scripts.train_focused import build_an, collect_episodes, ppo_update
from scripts.train_incremental import ENABLED_CONTROLS, build_optimizers
from src.world_model import TokenGraphWorldModel
from src.world_model.capacity import budgets


PROFILES = {'dual96': (96, 2), 'shared96': (96, 2),
            'shared64': (64, 2), 'shared64x1': (64, 1)}


def networks(wm, profile):
    width, layers = PROFILES[profile]
    policy = build_an(wm, width=width, layers=layers)
    scorer = build_an(wm, width=width, layers=layers)
    if profile.startswith('shared'):
        # Keep the two option readouts separate. The scorer calls forward on
        # its own module, so it cannot overwrite the actor's cached forecasts.
        for name, module in policy.named_children():
            if name != 'policy_head':
                setattr(scorer, name, module)
        scorer.transition_offset = policy.transition_offset
    return policy, scorer


def examples():
    train, test, interference = [], [], []
    for i, color in enumerate('red blue green gold pink gray black white'.split()):
        name = f'box{i}'
        train.append(dict(id=f'fact{i}', context_tokens=[name, 'holds'], answer=color))
        test.append(dict(id=f'combine{i}', context_tokens=['report', name, 'holds'], answer=color))
        test.append(dict(id=f'code{i}', context_tokens=['return', name, '+'], answer=name))
        interference.append(dict(id=f'other{i}', context_tokens=[f'jar{i}', 'holds'],
                                 answer=f'item{i}'))
    return train, test, interference


def retrieval(wm, rows):
    """Direct strongest outgoing association excluding words in the prompt."""
    correct = 0
    for q in rows:
        scores = {}
        for t in q['context_tokens']:
            i = wm.vocab.get(t)
            for j in wm._neighbors.get(i, ()):
                word = wm.reverse_vocab[j]
                if word not in q['context_tokens']:
                    scores[word] = scores.get(word, 0) + wm._edges.get((i,j), [0])[0]
        correct += bool(scores) and max(scores, key=lambda w:(scores[w],w)) == q['answer']
    return correct / len(rows)


def choice_accuracy(wm, scorer, rows, seed):
    """Can the scorer recognize a stored answer among eight fixed options?"""
    import copy
    graph = copy.deepcopy(wm)
    correct = 0
    rng = random.Random(seed)
    with evaluation(scorer):
        for row in rows:
            graph.reset_memory()
            graph.activate_context(row['context_tokens'])
            options = [[q['answer']] for q in rows]
            rng.shuffle(options)
            logits, _ = scorer(graph.get_compact_state_activated(options))
            correct += options[int(logits.argmax())][0] == row['answer']
    return correct / len(rows)


def run(profile, seed, passes, nodes, links, mode):
    random.seed(seed)
    torch.manual_seed(seed)
    wm = TokenGraphWorldModel()
    wm.input_mode = 'direct_v1'
    wm.enable_shutter()
    wm.node_limit, wm.edge_limit = nodes, links
    env = ProbeEnv(max_rounds=1)
    env.set_tools(wm)
    policy, scorer = networks(wm, profile)
    opt, score_opt, heads = build_optimizers(policy, scorer)
    if profile.startswith('shared'):
        # One Adam state per encoder parameter for both PPO and scoring.
        opt.add_param_group(dict(params=list(scorer.policy_head.parameters()), lr=3e-4))
        score_opt = opt
    env._an = policy
    env._scoring_an = scorer
    env._enabled_controls = set(ENABLED_CONTROLS)
    train, test, interference = examples()

    def evaluate(rows):
        outcome = probe(wm, policy, None, ENABLED_CONTROLS, rows, scorer)
        if len(outcome) != len(rows):
            raise RuntimeError('Incomplete panel')
        return outcome

    def teach(rows):
        for repeat in range(passes):
            for index, row in enumerate(rows):
                episode_seed = seed + 1000 * repeat + index
                random.seed(episode_seed)
                torch.manual_seed(episode_seed)
                env.question = row
                wm.observe_sequence(row['context_tokens'] + [row['answer']])
                batch = collect_episodes(wm, policy, env, batch_size=1)
                ppo_update(policy, batch[0], opt, submit_samples=batch[4],
                           scoring_an=scorer, scoring_optimizer=score_opt,
                           head_optimizer=heads, head_train_samples=batch[10])

    def score(results):
        return dict(hit=sum(r[0] for r in results.values())/len(results),
                    exact=sum(r[3] for r in results.values())/len(results))

    start = time.monotonic()
    initial = evaluate(train)
    teach(train)
    before = evaluate(train)
    maintain(wm, mode, nodes, links)
    after = evaluate(train)
    transfer = evaluate(test)
    retrieval_score = retrieval(wm, train)
    choice = choice_accuracy(wm, scorer, train, seed)
    empty = TokenGraphWorldModel()
    empty.input_mode = wm.input_mode
    empty.enable_shutter()
    no_memory = probe(empty, policy, None, ENABLED_CONTROLS, train, scorer)
    teach(interference)
    delayed = evaluate(train)
    return dict(profile=profile, seed=seed, passes=passes, mode=mode,
                parameters=sum(p.numel() for p in set(policy.parameters()) | set(scorer.parameters())),
                initial=score(initial), learned=score(before), slept=score(after),
                delayed=score(delayed), retained=compare(after, delayed)['retention'],
                recombination=score({k:v for k,v in transfer.items() if k.startswith('combine')}),
                code=score({k:v for k,v in transfer.items() if k.startswith('code')}),
                retrieval_recall=retrieval_score, choice_recall=choice, empty_graph=score(no_memory),
                seconds=round(time.monotonic()-start,3),
                **sizes(wm))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[11,22,33])
    parser.add_argument('--passes', type=int, default=1)
    parser.add_argument('--nodes', type=int, default=15000)
    parser.add_argument('--links', type=int, default=1200000)
    parser.add_argument('--mode', choices=['full','no-transitive','no-promotion','rank-only'], default='full')
    args = parser.parse_args()
    budgets(dict(wm_node_limit=args.nodes, wm_edge_limit=args.links))
    torch.set_num_threads(1)
    for seed in args.seeds:
        for profile in args.profiles:
            print(json.dumps(run(profile, seed, args.passes, args.nodes, args.links, args.mode)), flush=True)
