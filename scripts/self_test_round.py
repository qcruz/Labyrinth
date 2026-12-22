"""A single private TextProd training round at a sampled observation boundary."""
from copy import copy
import pickle
import torch
from torch.nn import functional as F

from scripts.train_focused import collect_episodes, ppo_update
from src.environments.text_production import TextProductionEnv
from src.world_model.shutter import label
from src.world_model.sparse_reward import payout, advantage, MAX_REWARD


class ObservationRound(TextProductionEnv):
    literal_target = True
    exact_only = True

    def __init__(self, prefix, reveal, text):
        super().__init__(max_rounds=1)
        self.raw_prefix = prefix
        self.reveal = reveal
        self._prompt = prefix.decode('utf8', 'ignore').split() if text else []

    def _new_question(self):
        self._activate_prompt(self.raw_prefix)

    def _score_text(self, info):
        # No target in the question, options or graph before submission.
        self._expected_answer = label(bytes([self.reveal()]))
        return super()._score_text(info)


@torch.enable_grad()
def run_round(tests, network, wm, prefix, actual, source, text, training):
    from scripts.train_incremental import ENABLED_CONTROLS
    # Controls may mutate even inactive edges. Keep those edits, activations,
    # and the speculative prefix feed out of the real input stream.
    graph = pickle.loads(pickle.dumps(wm, protocol=5))
    policy = copy(network)
    tests.bind(policy)
    scorer, textgen = training or (None, None)
    env = ObservationRound(prefix, lambda: actual, text)
    env.set_tools(graph, an=policy, textgen=textgen, teach_controls=False)
    env._enabled_controls = set(ENABLED_CONTROLS)
    env._scoring_an = scorer
    batch = collect_episodes(graph, policy, env, batch_size=1)
    steps, accuracy = batch[:2]
    if env.total_count != 1:
        raise RuntimeError("Expected one TextProd submission")
    # Replay the pre-reveal first decision for gradients. Use the actual
    # submitted result for all predictive labels, never a byte-class logit.
    ctx, opts, action = steps[0][:3]
    _, value = policy((ctx, opts))
    conf, nov = policy.last_confidence, policy.last_novelty
    reward = policy.last_reward_pred[action]
    hit = int(accuracy)
    t = tests.totals
    rate = (t['correct'] + hit) / (t['tests'] + 1)
    novelty = batch[10][0][2]
    loss = (nov - novelty).square()
    earned = None
    if tests.sparse:
        if not policy.sparse_reward:
            raise ValueError("Incompatible self-test and network reward versions")
        mean_nov = tests.metrics["novelty"] / tests.metrics["n"] if tests.metrics["n"] else .5
        earned = payout(hit, conf.item(), nov.item(), mean_nov)
        loss = loss + F.binary_cross_entropy(conf, conf.new_tensor(hit))
        loss = loss + F.binary_cross_entropy(reward / MAX_REWARD, reward.new_tensor(earned / MAX_REWARD))
        # Differential TD. The next sampled state completes the prior round's
        # label. The small detached value inputs also survive block boundaries.
        if tests.pending is not None:
            features, excess = tests.pending
            forecasts = policy.value_head(features).flatten()
            target = excess + value.detach()
            error = forecasts - target
            loss = loss + error.square().mean()
            tests.metrics["td_count"] += 1
            tests.metrics["td_error"] += error.detach().abs().mean().item()
        tests.pending = (torch.stack([s[7][0] for s in steps]).detach(),
                         earned - tests.average_reward)
    else:
        for forecast, target in ((conf, hit), (reward, hit), (value, rate)):
            loss = loss + F.binary_cross_entropy(forecast, forecast.new_tensor(target))
    # The observed outcome calibrates the heads only. Exclude shared
    # representations, policy weights and the separate answer scorer.
    modules = (policy.confidence_head, policy.novelty_head, policy.reward_head,
               policy.reward_evidence, policy.value_head)
    params = [p for module in modules for p in module.parameters()]
    # The first round has no prior value target.
    grads = torch.autograd.grad(loss, params, allow_unused=tests.sparse)
    pairs = [(p,g) for p,g in zip(params,grads) if g is not None]
    if tests.sparse:
        mean = tests.average_reward
        reinforce(policy, steps, earned=earned, average=mean)
        # Attribute only confirmed feedback to an enclosing sandbox action.
        tests.metrics["credit_total"] += advantage(earned, mean, 0.)
        tests.metrics["credit_bound"] += .25 * min(mean, abs(advantage(earned, mean, 0.)))
    else:
        reinforce(policy, steps)
    with torch.no_grad():
        norm = torch.stack([g.norm() for _,g in pairs]).norm()
        if not torch.isfinite(norm):
            raise ValueError("Nonfinite self-test head gradient")
        scale = -MICRO_LR * min(1., .5 / max(float(norm), 1e-12))
        for param, grad in pairs:
            param.add_(grad, alpha=scale)
    tests.record(network, source, hit, *[x.detach().item() for x in (conf,reward,value,nov)], novelty, earned=earned)


# Separate SGD keeps the regular optimizers' moments and step counts untouched.
# Four clipped PPO passes together move at most 2 * MICRO_LR in L2 norm.
MICRO_LR = 0.000025


def reinforce(policy, steps, *, earned=None, average=0.):
    """Credit the complete prediction once, averaged across its control sequence."""
    if not policy.predictive:
        raise ValueError("Self-tests require predictive heads")
    credited = []
    for step in steps:
        reward, value = step[8], step[7][1]
        # Discard every field derived from the submitted answer and environment.
        # Immediate policy credit uses only states observed within the round.
        # The longer-horizon bootstrap is reserved for the critic.
        credit = (reward - value if earned is None else
                  advantage(earned, average, steps[-1][7][1] - value))
        credited.append((*step[:4], credit, 0.))
    if any(row[4] for row in credited):
        optimizer = torch.optim.SGD(policy.parameters(), lr=MICRO_LR)
        ppo_update(policy, credited, optimizer, entropy_coeff=0., normalize_advantages=False)
        optimizer.zero_grad(set_to_none=True)
