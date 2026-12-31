"""Read-only forced trajectory probe. Run with python3 -m scripts.graph_output_probe."""
import argparse
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

from scripts import graph_run
from src.environments.graph_reading import Factoids
from src.world_model.activation_tail import CREDIT_WINDOW
from src.world_model.potential import CONTROL_ID, edge_weight, prediction_precision


def probe(path, count=40):
    with patch.object(graph_run, 'SAVE', path):
        g, state = graph_run.load()
    g.random.seed(119)
    env = Factoids(state)
    controls = ['suppressActive', 'appendRandom', 'appendConnected', 'submit']
    seq = [CONTROL_ID[name] for name in controls]
    seen = {idx for _, idx in state['seen']}
    reviews = Random(119).sample(state['seen'], count)
    fresh = [(state['stage'], i) for i in range(state['cursor'], len(env.text_pool))
             if i not in seen][:count]
    if len(fresh) != count:
        raise ValueError('Too few unused prompts after current cursor')
    print('Checkpoint', g.stats['actions'], state['stage'], state['wins'], flush=True)

    def trajectory():
        # Force the same unsuccessful output in each condition. Only the
        # succeeding text changes. This does not estimate policy success.
        for action, value in zip(seq, (b'', b'x', b' ', b'')):
            g.fire(action, recall=dict.fromkeys(value, 1.), emitted=value,
                   capacity_check=graph_run.check_capacity)

    def read(entry):
        state['current'] = entry
        data = env.read()[:CREDIT_WINDOW]
        if len(data) < CREDIT_WINDOW:
            raise ValueError('Prompt shorter than credit window')
        g.boundary()
        trajectory()
        before = g.activation_use[seq[-1]]
        mass = g.stats['reverse_mass']
        observations = []
        discover = g.memory.discovery

        def record(*args):
            observations.append(discover(*args))
            return observations[-1]

        with patch.object(g.memory, 'discovery', record):
            for n, byte in enumerate(data, 1):
                graph_run.check_capacity(g, n)
                g.activate(byte, external=True, prefix=data[:n])
        return (np.mean(observations[:4]), np.mean(observations[4:]),
                g.activation_use[seq[-1]]-before, g.stats['reverse_mass']-mass)

    groups = [[], []]
    for i, pair in enumerate(zip(reviews, fresh)):
        for j in (i%2, 1-i%2):
            groups[j].append(read(pair[j]))
    print('First four, remaining discovery, Submit use, total reverse mass')
    for label, rows in zip(('review', 'fresh'), groups):
        print(label, np.mean(rows, axis=0).round(5))
    diff = np.subtract(groups[1], groups[0])
    print('Difference', diff.mean(axis=0).round(5))
    print('Repeated review', read(reviews[0]))
    for _ in range(15):
        last = read(reviews[0])
    print('Repeat 16', last)

    def measure():
        for a,b in ((seq[0],seq[1]), (seq[1],120), (120,seq[2]), (seq[2],32), (32,seq[3])):
            e = g.rows[a,1][b]
            print(a, b, 'strength, precision, realized novelty, use',
                  round(edge_weight(e),4), round(prediction_precision(e,g.chance_rate(b)),4),
                  round(e[7],4), round(e[8] if len(e)>8 else 0.,4))

    g.boundary()
    measure()
    initial = g.stats.copy()
    for _ in range(20):
        trajectory()
    measure()
    print('Internal only', {k:g.stats[k]-initial[k] for k in
          ('actions','output_ticks','external_bytes','reverse_mass','edges_fired')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=graph_run.SAVE)
    probe(parser.parse_args().path)
