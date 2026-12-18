"""Read-only TextProd experiment. No DB writes, checkpoint saves, or live sandbox."""
import argparse
from collections import Counter, defaultdict
import json
import random
import time

import torch

from scripts.run_sandbox_snapshot import load_checkpoint
from scripts.sandbox_eval import ProbeEnv, probe_questions, panel_id
from scripts.train_incremental import ENABLED_CONTROLS, build_optimizers
from scripts.train_focused import collect_episodes, ppo_update
from scripts.value_rate import rate_batch, summarize
from src.world_model import direct_pack
from src.world_model.direct_pack import context
from unittest.mock import patch


def coverage_reader():
    """Offline experiment. Keep the strongest links and spend six slots on other nodes."""
    native = direct_pack.select_links
    totals = Counter()

    def choose(candidates):
        ranked = native(candidates)
        if len(candidates) <= direct_pack.LINKS:
            return ranked
        reserved = set(c[1:4] for c in [c for c in ranked if c[3]][:8])
        kept = [c for c in ranked if c[1:4] in reserved]
        kept.extend([c for c in ranked if c[1:4] not in reserved][:len(ranked)-len(kept)-6])
        def endpoints(rows):
            return {v for c in rows for v in c[1:3]}
        seen = endpoints(kept)
        for c in sorted(candidates, reverse=True):
            if c[1] not in seen or c[2] not in seen:
                kept.append(c)
                seen.update(c[1:3])
                if len(kept) == len(ranked):
                    break
        keys = {c[1:4] for c in kept}
        kept.extend([c for c in ranked if c[1:4] not in keys][:len(ranked)-len(kept)])
        totals.update(calls=1, original_nodes=len(endpoints(ranked)), trial_nodes=len(endpoints(kept)),
                      original_score=sum(c[0] for c in ranked), trial_score=sum(c[0] for c in kept))
        return sorted(kept, reverse=True)
    return choose, totals


@torch.no_grad()
def controlled_actions(wm, panel):
    """Test activation transforms on identical inputs without tracing the action ID.

    Use only handlers with no persistent graph writes. Give suppress/sweep the
    same two-word slot on every trial. Compare packed context, not policy logits.
    """
    names = ("retrieve query_direct query_compare query_sequence query_forward query_backward "
             "decompose rephrase focus suppress boost dampen scatter sharpen normalize "
             "gate isolate query_edge amplify contrast sweep probe converge equilibrate "
             "spread bridge cluster sortByEdge consensus histogram").split()
    env = ProbeEnv(max_rounds=1)
    env.set_tools(wm, teach_controls=False)
    stats = defaultdict(Counter)
    duplicates = Counter()
    for question in panel:
        tokens = [t for t in question["context_tokens"] if t.strip()]
        if len(tokens) < 2:
            continue
        wm.register_prompt_tokens(tokens)
        env.question = question
        signatures = defaultdict(list)
        for name in names:
            wm.reset_memory()
            env.reset()
            wm.activate_context(tokens)
            env.string_buffer = tokens[-2:]
            env._do_option_state({})
            before = dict(wm._ctx_activation)
            pre = context(wm)[0]
            token = "«"+name+"»"
            assert token in env.options, token
            env._dispatch_control(token, {})
            post = context(wm)[0]
            after = wm._ctx_activation
            changed = before != after
            visible = pre != post
            if visible:
                signatures[tuple(post)].append(name)
            stats[name].update(n=1,changed=int(changed),visible=int(visible),
                shift=sum(abs(before.get(i,0)-after.get(i,0)) for i in before.keys() | after.keys()))
        for group in signatures.values():
            if len(group)>1:
                duplicates[" / ".join(group)] += 1
    return dict(controls=stats, collisions=duplicates)


class Replay(ProbeEnv):
    def reset(self):
        self.question = next(self.questions)
        self._wm.register_prompt_tokens(self.question["context_tokens"])
        return super().reset()

    def _dispatch_control(self, chosen, info):
        if not self.auditing:
            return super()._dispatch_control(chosen, info)
        # Exclude the pre-dispatch trace of the action and the draft.
        wm = self._wm
        before = dict(wm._ctx_activation)
        packed = context(wm)[0]
        draft = (self._tool_input(), self.token_buffer, self.option_slots)
        out = super()._dispatch_control(chosen, info)
        after = wm._ctx_activation
        self.trace.append(dict(
            name=chosen.strip("«»"), changed=int(before != after),
            shift=sum(abs(before.get(i,0)-after.get(i,0)) for i in before.keys() | after.keys()),
            visible=int(packed != context(wm)[0]),
            buffer=int(draft != (self._tool_input(), self.token_buffer, self.option_slots))))
        return out


def run(seed=98, updates=0):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    wm, an, scorer, textgen, epoch = load_checkpoint()
    if wm.input_mode != "direct_v1":
        raise ValueError("Requires direct packing")
    env = Replay(max_rounds=1)
    env.set_tools(wm, textgen=textgen, an=an, teach_controls=False)
    env._scoring_an = scorer
    env._enabled_controls = ENABLED_CONTROLS
    rng = random.Random(seed)
    panel = probe_questions(rng=rng)
    excluded = {q["id"] for q in panel}
    env.trace = []
    env.auditing = False
    state = {}
    if updates:
        opt, score_opt, heads = build_optimizers(an, scorer)
        for _ in range(updates):
            batch = [q for q in probe_questions(rng=rng) if q["id"] not in excluded][:64]
            env.questions = iter(batch)
            data = collect_episodes(wm, an, env, batch_size=len(batch))
            ppo_update(an, data[0], opt, entropy_coeff=.02,
                       submit_samples=data[4], scoring_an=scorer, scoring_optimizer=score_opt,
                       head_optimizer=heads, head_train_samples=data[10],
                       value_batch=rate_batch(data[0], state, {}))
    # Same sampled action stream seed for each arm; no parameter updates on this panel.
    torch.manual_seed(seed+1)
    random.seed(seed+1)
    env.questions = iter(panel)
    env.auditing = True
    wm.pack_counts = Counter()
    t = time.perf_counter()
    data = collect_episodes(wm, an, env, batch_size=len(panel))
    elapsed = time.perf_counter()-t
    rows = defaultdict(Counter)
    metrics = {}
    rate_batch(data[0], {}, metrics)
    targets = data[10]
    with torch.no_grad():
        ctx = torch.stack([s[0] for s in targets])
        opts = torch.stack([s[1] for s in targets])
        _, preds = an.transition_predictions(ctx, opts)
    future = 0
    assert len(env.trace)==len(targets)==len(data[0])
    for rec, step, target, pred in reversed(list(zip(env.trace, data[0], targets, preds.tolist()))):
        row = rows[rec.pop("name")]
        row.update(rec)
        future = step[9] if step[6] >= 0 else step[9] + future
        row.update(n=1, conf=abs(pred[0]-target[3]), nov=abs(pred[1]-target[2]),
                   reward=abs(step[8]-step[9]), remaining=future)
    return dict(epoch=epoch, seed=seed, updates=updates, panel=panel_id(panel),
                price=env.EXTRA_CHAR_COST, elapsed=elapsed, pack=dict(wm.pack_counts),
                acc=data[1], reward_corr=data[7], alignment=data[8], behavior=data[11],
                rates=summarize({},metrics), actions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=98)
    parser.add_argument('--updates', type=int, default=0)
    parser.add_argument("--coverage",action="store_true")
    parser.add_argument("--controls", action="store_true",
                        help="Compare 30 activation controls on matched prompt states")
    args = parser.parse_args()
    if args.controls:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        wm, _, _, _, epoch = load_checkpoint()
        panel = probe_questions(rng=random.Random(args.seed))[:20]
        print(json.dumps(dict(epoch=epoch, **controlled_actions(wm,panel))))
        raise SystemExit
    if args.coverage:
        choose, totals = coverage_reader()
        with patch.object(direct_pack, "select_links", choose):
            result = run(args.seed, args.updates)
        result["coverage"] = totals
    else:
        result = run(args.seed, args.updates)
    print(json.dumps(result))
