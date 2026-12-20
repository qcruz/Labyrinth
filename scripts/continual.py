"""Checkpointed TextProd curriculum and bounded sleep replay."""
import copy
import hashlib

from scripts import internal_replay as internal
from src.data_generators.replay_labels import answer as target_of

import torch
from torch.nn import functional as F


def begin(state, env):
    mode = state.get('mode','off')
    env.replay_state = state if mode!='off' else None
    env.exact_only = mode in internal.ACTIVE or state.get("exact_only", False)
    env.precision_alpha = min(2., .5 + state.get("answers", 0) / 32000)
    env.curriculum_tier = state.setdefault("tier", 1)
    env.on_answer = lambda q, plan, info: observe(state, q, plan, info)


def observe(state, q, plan, info):
    state["answers"] = state.get("answers", 0) + 1
    expanded = state.get('mode') in internal.ACTIVE
    def reason(name):
        if info["exact_match"] and state.get('mode','off')!='off':
            internal.increment(state,name)
    if not q or any(q.get(k) for k in ("image", "audio", "generate", "media_target")):
        return reason("media_or_missing")
    answer, tokens = (target_of(q) if expanded else q.get("answer")), q.get("context_tokens")
    if not isinstance(answer, str) or not answer.strip() or not tokens:
        return reason("missing_label")
    prompt = " ".join(" ".join(tokens).casefold().split())
    target = " ".join(answer.casefold().split())
    if f" {target} " in f" {prompt} ":
        return reason("prompt_copy")
    exact = info["exact_match"] and not info.get("forced_submit")
    if q.get("difficulty_tier") == state["tier"]:
        state["tested"] = state.get("tested", 0) + 1
        state["solved"] = state.get("solved", 0) + int(exact)
    if len(tokens) > 128 or len(prompt) > 1024 or len(answer) > 128:
        return reason("oversize")
    key = hashlib.sha256(prompt.encode()).hexdigest()
    item = dict(context_tokens=list(tokens), answer=answer)
    bank_state = state.setdefault("experiment",{}) if expanded else state
    if expanded and "_episode" in info:
        item["experience"] = info["_episode"]
    choices = [x for x in (q.get("distractors") or []) if isinstance(x, str) and len(x)<=128][:7]
    if choices:
        remember(bank_state.setdefault("ranking", {}), key, dict(item, distractors=choices), 1024 if expanded else 64)
    if info.get("forced_submit"):
        return reason("forced")
    if exact and plan and plan[-1] == "«submit»":
        from scripts.experience_library import SAFE
        if expanded or set(plan) <= SAFE:
            bank = bank_state.setdefault("policy", {})
            if key not in bank or len(plan) < len(bank[key]["plan"]):
                remember(bank, key, dict(item, plan=list(plan)), 256 if expanded else 32)
                return reason("recorded_only" if internal.recorded_only(plan,item.get("experience",{})) else "saved")
            return reason("duplicate")
        return reason("restricted")
    reason("missing_submit")


def remember(bank, key, item, limit):
    bank[key] = item
    if len(bank) > limit:
        del bank[next(iter(bank))]


def finish(state, env):
    state["epochs"] = state.get("epochs", 0) + 1
    if state["epochs"] % 10 == 0:
        n = state.pop("tested", 0)
        solved = state.pop("solved", 0)
        ok = n >= 100 and solved >= .2 * n
        state["streak"] = state.get("streak", 0) + 1 if ok else 0
        if state["streak"] >= 2:
            state.update(tier=min(10, state["tier"] + 1), streak=0)
    expanded = state.get("mode") in internal.ACTIVE
    bank = state.get("experiment",{}) if expanded else state
    graph = getattr(getattr(env,"_wm",None),"internal_observations",{})
    if expanded and graph:
        # Cache matured future returns before their action nodes roll out.
        for kind in ('ranking','policy'):
            for q in bank.get(kind,{}).values():
                exp = q.get('experience',{})
                ids = exp.get('ids',[])
                if ids and 'rate' not in exp and ids[0] in graph['events']:
                    signals = graph['events'][ids[0]]['signals']
                    if 'realized_rate' in signals:
                        exp['rate'] = signals['realized_rate']
                        internal.features(q,env._wm)
    summary = dict(mode=state.get("mode","off"),events=graph.get("count",0),
                   nodes=len(graph.get("nodes",{})),audit=dict(state.get("audit",{})))
    if summary['mode'] != 'off':
        summary['activation'] = {k:round(v,3) for k,v in graph.get('nodes',{}).items()}
    return dict(internal=summary,exact_only=env.exact_only, precision_alpha=env.precision_alpha, curriculum_tier=env.curriculum_tier,
                policy_recipes=len(bank.get("policy", {})), ranking_recipes=len(bank.get("ranking", {})),
                reflection=state.get("reflection"))


def guarded_step(model, groups, ids):
    """A single clipped candidate step. Split by prompt, never by action."""
    from scripts.pretrain_experience import batches, measure
    train, valid = [], []
    for key, rows in groups.items():
        (valid if int(key, 16) % 4 == 0 else train).extend(rows)
    report = dict(prompts=len(groups), accepted=False)
    held = sum(int(k, 16) % 4 == 0 for k in groups)
    if held < 2 or len(groups) - held < 6:
        return report
    before = measure(model, valid, ids)
    params = [p for p in model.parameters() if p.requires_grad]
    saved = [p.detach().clone() for p in params]
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            for ctx, opts, y, _ in batches(train, ids, 16, 0):
                logits, _ = model((ctx, opts))
                (F.cross_entropy(logits, y, reduction="sum") / len(train)).backward()
            torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-.001)
        after = measure(model, valid, ids)
        report.update(before=before["loss"], after=after["loss"],
                      accepted=after["loss"] < before["loss"] and after["correct"] >= before["correct"])
        return report
    finally:
        model.zero_grad(set_to_none=True)
        if not report["accepted"]:
            with torch.no_grad():
                for p, old in zip(params, saved):
                    p.copy_(old)


def reflect(state, wm, policy, scorer, epoch):
    if state.get("mode") in internal.ACTIVE:
        return internal.reflect(state,wm,policy,scorer,epoch,guarded_step)
    from scripts.experience_library import Replay
    from scripts.sandbox_eval import evaluation
    report = dict(epoch=epoch)
    with evaluation(policy, scorer):
        graph = copy.deepcopy(wm)
        replay = Replay(graph, policy, scorer)
        for kind, model in (("policy", policy), ("ranking", scorer)):
            groups = {}
            for key, q in state.get(kind, {}).items():
                if kind == "policy":
                    trace = replay.run(q, q["plan"], capture=True)
                    if trace and trace["exact"]:
                        groups[key] = trace["steps"]
                else:
                    row = replay.ranking(q, epoch)
                    if row:
                        groups[key] = [row]
            report[kind] = guarded_step(model, groups, graph._control_token_ids)
    state["reflection"] = report
    return report


def prepare_sleepstate(state, wm):
    """Keep prior successes and the current tier when upgrading a live run."""
    if state.get("mode") not in internal.ACTIVE:
        if wm.internal_observations:
            wm.internal_observations["pending"] = []
        state.pop("corrections", None)
    state.update(mode="learned", library_enabled=True)
    banks = state.setdefault("experiment", {})
    for kind in ("policy", "ranking"):
        bank = banks.setdefault(kind, {})
        for key, item in state.pop(kind, {}).items():
            bank.setdefault(key, item)


def reflection_due(state, manual=False):
    elapsed = state.get("epochs", 0) - state.get("last_sleep_replay", 0)
    return elapsed >= (1 if manual else 50)


def sleep_reflection(state, wm, policy, scorer, epoch, *, manual=False):
    prepare_sleepstate(state, wm)
    if not reflection_due(state, manual):
        return None
    report = reflect(state, wm, policy, scorer, epoch)
    state["last_sleep_replay"] = state["epochs"]
    return report
