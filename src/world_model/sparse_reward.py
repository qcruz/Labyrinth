"""Reward units per sampled prediction, without mixing in task scores."""
TARGET = 'average_earned_reward_v1'
READER = 'textprod_sparse_v1'
BASE = 3.5
MAX_REWARD = BASE * 1.5


def payout(hit, confidence, novelty, historical_novelty):
    if not hit:
        return 0.
    excess = max(0., novelty - historical_novelty) / max(1e-8, 1. - historical_novelty)
    return BASE * (1. + .5 * excess * (1. - confidence))


def advantage(earned, average, change):
    # A rare early run of perfect hits can raise the baseline above a
    # standard win. Preserve positive credit even in that case.
    margin = earned - min(average, .99 * earned) if earned else -average
    limit = .25 * min(average, abs(margin))
    return margin + max(-limit, min(limit, change))
