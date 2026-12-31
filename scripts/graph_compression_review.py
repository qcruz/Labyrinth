"""Seeded read-only next-byte replay on seen and unseen TextProd indices."""
from argparse import ArgumentParser
from random import Random
from time import monotonic

from scripts.graph_run import Factoids, check_capacity, load


def sample(env, indices, rng, count):
    indices = list(indices)
    rng.shuffle(indices)
    result = []
    for index in indices:
        env.state['current'] = ['byte', index]
        prompt = env.read()
        if 45 <= len(prompt) <= 85:
            result.append((index, prompt))
            if len(result) == count:
                return result
    raise ValueError('Insufficient eligible examples. Reduce --count.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1019)
    parser.add_argument('--count', type=int, default=3, help='Prompts per group')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('Use a positive count')
    graph, state = load()
    env = Factoids(state)
    graph.random.seed(args.seed)
    rng = Random(args.seed)
    seen = {index for _, index in state['seen']}
    prior = sample(env, sorted(seen), rng, args.count)
    new = sample(env, (i for i in range(len(env.text_pool)) if i not in seen),
                 rng, args.count)
    graph.sleep()
    print('After sleep', len(graph.last), 'nodes', graph.links, 'edges')
    # Keep learning within the replay but never write the checkpoint or the DB.
    for pair in zip(prior, new):
        for index, prompt in pair:
            graph.boundary()
            start = monotonic()
            before = graph.stats.copy()
            for j, byte in enumerate(prompt):
                check_capacity(graph, j+1)
                graph.activate(byte, external=True, prefix=prompt[:j+1])
            delta = graph.stats-before
            group = 'seen' if index in seen else 'unseen'
            print(group, index, delta['byte_hits'], '/', delta['byte_trials'],
                  len(graph.last), 'nodes', graph.links, 'edges',
                  round(monotonic()-start, 2), 'seconds')


if __name__ == '__main__':
    main()
