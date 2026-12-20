"""Test formatting with oracle-supplied pieces. This does not evaluate retrieval."""
import csv
import json
import sys
from pathlib import Path

from scripts.sandbox_eval import ProbeEnv
from scripts.train_incremental import ENABLED_CONTROLS
from src.data_generators.replay_labels import answer
from src.world_model import TokenGraphWorldModel


def check(csv_path, db_path):
    questions = {q['id']:q for q in json.loads(Path(db_path).read_text())['questions']}
    wm = TokenGraphWorldModel()
    counts = {}
    with open(csv_path) as rows:
        panel = list(csv.DictReader(rows))
    for budget in (12, max(12,max(int(r['pieces']) for r in panel)+1)):
        env = ProbeEnv(max_rounds=1,max_steps_per_round=budget)
        env._enabled_controls = ENABLED_CONTROLS
        env.set_tools(wm, teach_controls=False)
        env.exact_only = True
        hits = forced = 0
        for row in panel:
            q = questions[row['id']]
            env.question = dict(q,answer=answer(q))
            env.reset()
            for j,piece in enumerate(json.loads(row['segmentation'])):
                wm.register_prompt_tokens([piece])
                wm.clear_context_activation()
                wm._ctx_activation[wm.vocab[piece]] = 1.
                action = '«joinTop»' if j else '«writeTop»'
                _,_,done,info = env.step(env.options.index(action))
                if done:
                    break
            if not done:
                _,_,done,info = env.step(env.options.index('«submit»'))
            hits += int(info['exact_match'])
            forced += int(info.get('forced_submit',False))
        counts[budget] = dict(total=len(panel),exact=hits,forced=forced)
    return counts


if __name__ == '__main__':
    print(check(*sys.argv[1:]))
