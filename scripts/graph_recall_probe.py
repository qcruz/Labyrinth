"""Compare scripted two-byte recall. Run with python3 -m scripts.graph_recall_probe.
Only the TextProd question list is read. No dashboard worker or checkpoint I/O.
"""
from random import Random
from src.environments.graph_reading import Factoids, Reader
from src.world_model.potential import PotentialGraph, CONTROL_ID


def demonstrate(g, env, keys, sleep):
    for _ in range(6):
        for key in keys:
            env.state.update(current=key,stage='copyAnswer')
            Reader(g,env)
        if sleep:
            g.sleep()


def probe(keys, shared, sleep, legacy):
    env = Factoids(dict(stage='answer'))
    g = PotentialGraph(seed=10)
    if shared:
        demonstrate(g,env,keys,sleep)
    env.rng.seed(10)
    correct = 0
    for key in keys:
        if not shared:
            g = PotentialGraph(seed=10)
            demonstrate(g,env,[key],sleep)
        env.state.update(current=key,stage='answer',passed=[],history=[],wins=0)
        reader = Reader(g,env)
        original = g.write_candidate
        if legacy:
            g.write_candidate = lambda action,context: original(action, reader.buffer)
        before = g.stats['passes']
        for control in ('writeTop','writeSequence','submit'):
            g.select = lambda blocked: CONTROL_ID[control]
            reader.step()
        g.write_candidate = original
        correct += g.stats['passes'] - before
    return correct


if __name__ == '__main__':
    questions = Factoids(dict(stage='answer')).questions
    ids = Random(8).sample([k for k,(prompt,target) in questions.items()
                            if len(target.encode())==2 and target not in prompt],200)
    print('Condition | Draft only | Visible context + draft')
    for shared,sleep,title in [(False,False,'Separate'),(True,False,'Shared'),
                               (True,True,'Shared with sleep after each pass')]:
        print(title,*(probe(ids,shared,sleep,legacy) for legacy in (True,False)),sep=' | ')
