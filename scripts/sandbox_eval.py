"""Paired TextProd evaluation on disposable World Models. Never write the question DB."""
import copy
import hashlib
import math
from pathlib import Path
import json
import random
from contextlib import contextmanager

import torch

from src.environments.control_env import compute_intrinsic_reward, novelty_skill
from src.environments.text_production import TextProductionEnv


def probe_questions(path=None, *, rng=None):
    """Sample once per session and retain only the prompt, ID and scoring key."""
    from src.data_generators.textprod_db import DB_PATH
    with open(path or DB_PATH) as stream:
        rows = json.load(stream)["questions"]
        from src.data_generators.replay_labels import answer
        rows = [dict(q,answer=answer(q)) for q in rows]
        pool = {q["id"]: q for q in rows
                if q.get("id") and q.get("context_tokens") and q.get("answer")
                and not q.get("retired")}
    if len(pool) < 100:
        raise ValueError("Need 100 distinct active TextProd questions")
    ids = (rng or random.SystemRandom()).sample(sorted(pool), 100)
    return [{key: pool[i][key] for key in ("id", "context_tokens", "answer", "image", "audio", "q_type", "generate", "media_target") if key in pool[i]} for i in ids]


def panel_id(questions):
    return hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()


def start_growth_window(wm):
    """On the disposable graph, exclude growth inherited from training."""
    wm._growth_snapshots = []
    wm.record_growth_snapshot()


def feedback(wm, familiarity, fingerprint, conf, nov, prediction, reward, context_nov=None):
    """Score the forecasts made before dispatch, before loading the next page."""
    after = wm.compute_familiarity()
    magnitude = sum(abs(a-b) for a,b in zip(fingerprint, wm.compute_activation_fingerprint()))
    conf_target = 1/(1+math.exp(-10*(after-familiarity)))
    nov_target = 1/(1+math.exp(2-magnitude))
    wm.record_growth_snapshot()
    growth = wm.compute_growth_rate()
    skill = novelty_skill(nov, context_nov, nov_target) if context_nov is not None else 0.
    intrinsic = compute_intrinsic_reward(conf, familiarity, after, growth)
    return dict(conf_target=conf_target, nov_target=nov_target,
                conf_error=abs(conf-conf_target), nov_error=abs(nov-nov_target),
                intrinsic_reward=intrinsic, novelty_skill_shadow=skill, growth_bonus=.1 * max(0., growth-.5),
                reward_error=abs(prediction-reward), net_reward=reward+intrinsic,
                net_reward_error=abs(prediction-reward-intrinsic))


class SandboxLearner:
    """Use predicted reward and the next change in value for sandbox policy credit."""
    def __init__(self, model):
        from src.world_model.byte_test import current_tests
        self.stream = current_tests()
        self.snapshots = []
        self.start_count = self.stream.totals["tests"] if self.stream else 0
        self.model = model
        transitions = list(model.confidence_head.parameters()) + list(model.novelty_head.parameters())
        if model.transition_offset is not None:
            transitions.append(model.transition_offset)
        ids = {id(p) for p in transitions}
        self.optimizer = torch.optim.Adam([p for p in model.parameters() if id(p) not in ids], lr=5e-4)
        self.heads = torch.optim.Adam(transitions, lr=1e-3)
        self.steps, self.targets = [], []
        self.state, self.metrics = {}, {}
        self.updates = 0
        self.batches = 0

    def record(self, ctx, opts, action, logp, value_input, value, pred, measured, *, defer_update=False):
        # PPO receives the learned reward relative to the pre-action rate.
        # The reward predictor itself only learns from independent observations.
        self.steps.append((ctx, opts, action, logp, pred-value, pred, -1,
                           (value_input, value), pred, measured["net_reward"], pred,
                           not measured.get("substituted", False)))
        if self.stream:
            if self.stream.sparse:
                self.snapshots.append(measured["credit_before"])
            else:
                self.snapshots.append(measured["accuracy_before"])
        self.targets.append((ctx, opts[action], measured["nov_target"], measured["conf_target"]))
        if len(self.steps) >= 64 and not defer_update:
            self.flush()

    def _predictive_flush(self, next_value):
        """Credit observed lifetime gains and changes in expected accuracy."""
        from scripts.train_focused import ppo_update
        credited = []
        for i, step in enumerate(self.steps):
            following = i + 1 < len(self.steps)
            if self.stream.sparse:
                after = self.snapshots[i+1] if following else (
                    self.stream.metrics["credit_total"], self.stream.metrics["credit_bound"])
                margin, bound = (end-start for start,end in zip(self.snapshots[i],after))
                successor = self.steps[i+1][7][1] if following else next_value
                change = 0. if successor is None else successor-step[7][1]
                limit = min(bound, .25*abs(margin))
                credit = margin + max(-limit, min(limit, change))
                credited.append(step[:4] + (credit,) + step[5:])
                continue
            old = self.snapshots[i]
            new = self.snapshots[i+1] if following else self.stream.accuracy
            gain = new-old if old is not None and new is not None else 0.
            successor = self.steps[i+1][7][1] if following else next_value
            forecast_gain = 0. if successor is None else successor-step[7][1]
            # Reward discovering a less familiar state, not staying in one.
            discovery = max(0., self.targets[i+1][2]-self.targets[i][2]) if following else 0.
            advantage = gain + forecast_gain + .01 * discovery
            credited.append(step[:4] + (advantage,) + step[5:])
        with torch.enable_grad():
            if self.stream.sparse:
                # No synthetic reward on unobserved steps or policy momentum
                # on batches without feedback. Keep novelty calibration separate.
                from scripts.self_test_round import MICRO_LR
                observed = [s for s in credited if s[4] and s[11]]
                if observed:
                    opt = torch.optim.SGD(self.model.parameters(), lr=MICRO_LR)
                    ppo_update(self.model, observed, opt, entropy_coeff=0., normalize_advantages=False)
                    opt.zero_grad(set_to_none=True)
            else:
                ppo_update(self.model, credited, self.optimizer, entropy_coeff=.02,
                           head_optimizer=self.heads, head_train_samples=self.targets)
        self.batches += 1
        if not self.stream.sparse or observed:
            self.updates += 1
        self.steps.clear()
        self.targets.clear()
        self.snapshots.clear()

    def flush(self, next_value=None):
        if not self.steps:
            return
        if self.stream:
            return self._predictive_flush(next_value)
        from scripts.train_focused import ppo_update
        from scripts.value_rate import rate_batch
        # Credit the preceding action for the change in forecast reward rate.
        # At session end there is no successor. Keep the immediate advantage.
        policy_steps = []
        for i, step in enumerate(self.steps):
            successor = self.steps[i+1][7][1] if i+1 < len(self.steps) else next_value
            change = 0.0 if successor is None else successor - step[7][1]
            policy_steps.append(step[:4] + (step[4] + change,) + step[5:])
        # rate_batch reads field 9. Supply generated rewards rather than the
        # separate calibration targets stored at that index for ppo_update.
        rates = [s[:9] + (s[8],) + s[10:] for s in self.steps]
        batch = rate_batch(rates, self.state, self.metrics)
        with torch.enable_grad():
            ppo_update(self.model, policy_steps, self.optimizer, entropy_coeff=.02,
                       head_optimizer=self.heads, head_train_samples=self.targets,
                       value_batch=batch)
        self.updates += 1
        self.steps.clear()
        self.targets.clear()

    def summary(self):
        from scripts.value_rate import summarize
        self.flush()
        if self.stream:
            sample = self.stream.summary()
            return dict(policy_credit=sample["target"], updates=self.updates, batches=self.batches,
                        generated_per_action=None, value_mae=sample["value_mae"],
                        value_rate_samples=sample["tests"]-self.start_count)
        result = summarize(self.state, self.metrics)
        return dict(policy_credit="reward_rate_delta_v1", updates=self.updates, generated_per_action=result.get("net_per_action"),
                    value_mae=result.get("value_mae"), value_rate_samples=result["value_rate_samples"])


class ProbeEnv(TextProductionEnv):
    activates_prompt = False

    def _scoring_question(self):
        return self.question

    def _environment_audio(self):
        return self.question.get("audio")

    def _environment_image(self):
        return self.question.get("image")

    def _new_question(self):
        self._current_question = None  # no DB writes, including on forced submit
        self._prompt = self._question_prompt(self.question)
        self._expected_answer = self.question["answer"]


@contextmanager
def evaluation(*models):
    modules = [getattr(m, "model", m) for m in models]
    modes = [(m, m.training) for m in modules if isinstance(m, torch.nn.Module)]
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for m, _ in modes:
                m.eval()
            yield
    finally:
        random.setstate(state)
        for m, training in modes:
            m.train(training)


def probe(wm, an, textgen, controls, questions, scoring_an=None, *, outputs=None):
    """Greedy replay with frozen weights. Graph changes stay inside this panel."""
    if not questions:
        return {}
    with evaluation(an, scoring_an, textgen):
        graph = copy.deepcopy(wm)
        # Freeze long-term writes on the disposable evaluation graph too.
        graph.observe_sequence = lambda *args, **kwargs: None
        env = ProbeEnv(max_rounds=1)
        env.set_tools(graph, textgen=textgen, an=an, teach_controls=False)
        env._scoring_an = scoring_an
        env._enabled_controls = set(controls)
        results = {}
        for question in questions:
            graph.reset_memory()
            env.question = question
            env.reset()
            known = all(word in wm.vocab for word in question["answer"].split())
            if getattr(graph, "stream_rounds", False):
                from src.world_model.observation_stream import activate_text, encode
                activate_text(graph, encode(env.get_initial_context()))
            else:
                graph.register_prompt_tokens(env.get_initial_context())
                graph.activate_context(env.get_initial_context())
            for step in range(env.max_steps):
                tokens = env.get_problem_tokens()
                if tokens:
                    graph.observe_tokens(tokens, read_only=True)
                if step:
                    graph.step_decay_activation()
                logits, _ = an(graph.get_compact_state_activated(env.get_option_tokens()))
                action = int(logits.argmax())
                an.select_transition(action)
                _, _, done, info = env.step(action)
                if done:
                    if outputs is not None:
                        outputs[question["id"]] = info["selected"].casefold().split()
                    results[question["id"]] = (info["correct"], bool(info["output_tokens"]), known, info["exact_match"])
                    break
        return results


def compare(before, after):
    if not before or before.keys() != after.keys():
        return {"n": 0}
    n = len(before)
    gained = [k for k in before if after[k][0] and not before[k][0]]
    lost = [k for k in before if before[k][0] and not after[k][0]]
    correct = sum(v[0] for v in before.values())
    new = [k for k in before if after[k][2] and not before[k][2]]
    return dict(n=n, ids=list(before), pre=correct/n,
                pre_exact=sum(v[3] for v in before.values())/n,
                post_exact=sum(v[3] for v in after.values())/n,
                gained_ids=gained, lost_ids=lost,
                post=(correct+len(gained)-len(lost))/n,
                delta_pp=100*(len(gained)-len(lost))/n,
                gained=len(gained), lost=len(lost),
                retention=(correct-len(lost))/correct if correct else None,
                newly_available=len(new), newly_used=sum(after[k][0] for k in new),
                buffer_before=sum(v[1] for v in before.values())/n,
                buffer_after=sum(v[1] for v in after.values())/n)

def precision_check(questions, before, after):
    """Paired containment versus other answers of the same type and character length.

    Average every eligible swap rather than drawing one random permutation.
    No benchmark answers or generated strings leave this function.
    """
    if not questions or not before or before.keys() != after.keys():
        return {}
    questions = [q for q in questions if not q.get("generate")]
    if not questions:
        return {}
    groups = {}
    for q in questions:
        target = q["answer"].casefold().split()
        exact = q.get("audio") is not None or q.get("image") is not None
        key = (q.get("q_type"), sum(map(len, target)), exact)
        groups.setdefault(key, []).append((q["id"], target))

    def hit(words, answer, exact):
        if exact:
            return words == answer
        return any(words[i:i+len(answer)] == answer for i in range(len(words)-len(answer)+1))

    def stats(outputs):
        matched = shuffled = prefix = chars = digits = eligible = 0
        for (_, _, exact), rows in groups.items():
            for uid, target in rows:
                words = outputs[uid]
                chars += sum(map(len, words))
                digits += len({c for word in words for c in word if c.isdecimal()})
                prefix += words == target if exact else words[:len(target)] == target
                alternatives = [a for _,a in rows if a != target]
                if alternatives:
                    eligible += 1
                    matched += hit(words, target, exact)
                    shuffled += sum(hit(words, a, exact) for a in alternatives)/len(alternatives)
        n = len(questions)
        return dict(eligible=eligible, matched=matched/eligible if eligible else None,
                    swapped=shuffled/eligible if eligible else None,
                    prefix=prefix/n, mean_chars=chars/n, distinct_digits=digits/n)
    a, b = stats(before), stats(after)
    delta = None
    if a["eligible"]:
        delta = 100*((b["matched"]-a["matched"])-(b["swapped"]-a["swapped"]))
    return dict(before=a, after=b, adjusted_delta_pp=delta)
