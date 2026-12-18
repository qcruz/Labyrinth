"""Replay both graph readers on identical decisions. Only the checkpoint's native policy acts."""
import argparse
from collections import Counter
import json
import random
import statistics
import time

import torch
from scripts.sandbox_eval import ProbeEnv, probe_questions
from scripts.train_incremental import build_an, CKPT_PATH, ENABLED_CONTROLS
from src.world_model import TokenGraphWorldModel
from src.world_model.direct_pack import pack


@torch.no_grad()
def benchmark(path, questions=32, seed=123):
    if not 1 <= questions <= 100:
        raise ValueError("Choose 1–100 questions")
    random.seed(seed)
    torch.manual_seed(seed)
    ck = torch.load(path, weights_only=False, map_location="cpu")
    wm = TokenGraphWorldModel()
    wm.load_state_dict(ck['wm_state'])
    if wm.input_mode != 'bands':
        raise ValueError("Use a band checkpoint to generate the reference trace")
    an = build_an(wm)
    an.load_state_dict(ck['an_state'])
    an.eval()
    env = ProbeEnv(max_rounds=1)
    env.set_tools(wm, teach_controls=False)
    env._enabled_controls = ENABLED_CONTROLS
    totals, timings = Counter(), {'bands':[], 'direct':[]}
    for q in probe_questions(rng=random.Random(seed))[:questions]:
        env.question = q
        wm.reset_memory()
        env.reset()
        wm.register_prompt_tokens(env.get_initial_context())
        wm.activate_context(env.get_initial_context())
        for step in range(env.max_steps):
            if step:
                wm.step_decay_activation()
            opts = env.get_option_tokens()
            for mode in (('bands','direct') if totals['steps'] % 2 else ('direct','bands')):
                t = time.perf_counter()
                if mode == 'direct':
                    ctx, choices, stats = pack(wm, opts)
                else:
                    baseline = wm.get_compact_state_activated(opts)
                timings[mode].append((time.perf_counter()-t)*1000)
            assert ctx.shape == baseline[0].shape and choices.shape == baseline[1].shape
            assert torch.equal(choices[:,-2:], baseline[1][:,-2:])
            assert torch.isfinite(ctx).all() and torch.isfinite(choices).all()
            totals.update(stats)
            totals.update(steps=1, node_overflow=int(stats['nodes']>stats['kept_nodes']),
                          link_overflow=int(stats['links']>stats['kept_links']))
            logits, _ = an(baseline)
            idx = torch.distributions.Categorical(logits=logits).sample().item()
            an.select_transition(idx)
            if env.step(idx)[2]:
                break
    result = dict(epoch=ck['epoch'], seed=seed, questions=questions, **totals)
    for mode, times in timings.items():
        result[mode+'_ms'] = dict(median=statistics.median(times), p95=sorted(times)[int(.95*len(times))])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=CKPT_PATH)
    parser.add_argument('--questions', type=int, default=32)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.checkpoint, args.questions, args.seed), indent=2))
