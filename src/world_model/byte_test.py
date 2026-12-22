"""Sparse prediction with checkpoint-specific observation and training paths."""
from collections import ChainMap
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
import math
import random
from statistics import correlation, StatisticsError

import torch

from .shutter import label
from . import sparse_reward

VALUE_TARGET = "lifetime_self_test_accuracy_v1"
READER = "persistent_prefix_v1"
ROUND_READER = "textprod_round_v1"
INTERVAL = 8192
ALPHABET = tuple((label(bytes([b])),) for b in range(256))
_live = ContextVar('byte_test', default=None)


def pearson(a, b):
    """Constant float series can have tiny centering residuals."""
    if len(a) < 2 or len(a) != len(b) or min(a) == max(a) or min(b) == max(b):
        return None
    try:
        r = correlation(a, b)
        return round(r, 6) if math.isfinite(r) else None
    except StatisticsError:
        return None


def correlations(conf, novelty, value, predicted, actual):
    """Pearson r over aligned decisions, excluding undefined correlations."""
    return dict(samples=len(conf), novelty_value=pearson(novelty, value),
                confidence_value=pearson(conf, value),
                confidence_reward=pearson(conf, predicted),
                confidence_observed_reward=pearson(conf, actual))


@contextmanager
def watching(tests, network, source, *, training=None):
    if tests is not None:
        tests.bind(network)
    token = _live.set((tests, network, source, training) if tests is not None else None)
    try:
        yield
    finally:
        _live.reset(token)


def current_tests():
    live = _live.get()
    return live[0] if live else None


def sample_input(wm, tokens):
    """Forecast before registering, learning or activating this exposure."""
    live = _live.get()
    if live and live[1] is not None:
        tests, network, source, training = live
        raw = tokens if isinstance(tokens, bytes) else ' '.join(tokens).encode('utf8')
        tests.consume(raw, network, wm, source, text=not isinstance(tokens, bytes), training=training)


def learn_input(wm, tokens, *, observe_sequence=False, sampled=False):
    """Only the normal learning path commits graph changes."""
    if not sampled:
        sample_input(wm, tokens)
    if observe_sequence:
        wm.observe_sequence(tokens)
    if getattr(wm, 'byte_shutter', None):
        wm.byte_shutter.learn(wm, tokens)


class ByteTests:
    def __init__(self, state=None, *, interval=INTERVAL, seed=80317, rounds=False, sparse=False):
        self.reader = (ROUND_READER if rounds else READER)
        if state and state.get("reader") == ROUND_READER:
            self.reader = ROUND_READER
        self.sparse = state.get("reader") == sparse_reward.READER if state else sparse
        if self.sparse:
            self.reader = sparse_reward.READER
        self.target = sparse_reward.TARGET if self.sparse else VALUE_TARGET
        self.pending = state.get("pending_value") if state and self.sparse else None
        self.rng = random.Random(seed)
        self.interval = interval
        self.remaining = self._gap()
        self.totals = dict(tests=0, correct=0, eligible_bytes=0, by_source={})
        self.metrics = dict(n=0, hits=0, confidence=0., reward=0., novelty=0.,
                            confidence_sq=0., reward_sq=0., confidence_hits=0.,
                            novelty_sq=0., value_sum=0., value_sum_sq=0.,
                            confidence_novelty=0., novelty_value=0., confidence_value=0.,
                            reward_hits=0., confidence_reward=0., confidence_brier=0.,
                            reward_brier=0., value_error=0., value=0., delta=0.,
                            novelty_error=0., confidence_error=0., reward_error=0.)
        if self.sparse:
            self.metrics.update(earned=0., boosted=0, td_count=0, td_error=0.,
                                credit_total=0., credit_bound=0.)
        self.familiarity = {}
        if state is not None:
            self.rng.setstate(state['rng'])
            self.interval = state['interval']
            self.remaining = state['remaining']
            self.totals = {k: state["totals"][k] for k in self.totals}
            self.familiarity = dict(state.get("familiarity", {}))
            if state.get("reader") == self.reader:
                self.metrics.update(state.get("predictive_metrics", {}))
            else:
                # The old prefix-only graph had a different activation scale.
                self.familiarity.pop("prefix", None)

    @property
    def accuracy(self):
        t = self.totals
        return t["correct"] / t["tests"] if t["tests"] else None

    @property
    def prior(self):
        # Keep probabilities trainable before the first success or failure.
        n = self.totals["tests"]
        if self.accuracy == 1.:
            return (n + 1.) / (n + 2.)
        return self.accuracy or 1. / (n + 256.)

    def bind(self, network):
        network.accuracy_prior.fill_(self.prior)

    def novelty(self, familiarity, stream, *, commit=True):
        # Prefix graphs and live graphs have different activation scales.
        n, total = self.familiarity.get(stream, (0, 0.))
        mean = total/n if n else familiarity
        if commit:
            self.familiarity[stream] = (n + 1, total + familiarity)
        return .5 + .5 * (mean - familiarity) / max(mean + familiarity, 1e-8)

    def _gap(self):
        if self.interval == 1:
            return 1
        return 1 + int(math.log1p(-self.rng.random()) / math.log1p(-1 / self.interval))

    def accept(self, staged):
        """Only commit sandbox self-tests when the session itself is applied."""
        self.__init__(staged.state_dict())

    @property
    def average_reward(self):
        return self.metrics.get("earned", 0.) / max(1, self.totals["tests"])

    def state_dict(self):
        return dict(reader=self.reader, pending_value=self.pending, rng=self.rng.getstate(), interval=self.interval, remaining=self.remaining,
                    predictive_metrics=self.metrics, familiarity=self.familiarity, totals=self.totals)

    def summary(self):
        t = self.totals
        m = self.metrics
        n = m["n"]
        def avg(key):
            return m[key] / n if n else None
        def corr(x, y, xy):
            vx = n*m[x+"_sq"] - m[x]**2
            vy = n*(m[y] if y == "hits" else m[y+"_sq"]) - m[y]**2
            if min(vx, vy) <= 1e-12:
                return None
            return max(-1., min(1., (n*m[xy]-m[x]*m[y])/math.sqrt(vx*vy)))
        result = dict(reader=self.reader, tests=t["tests"], correct=t["correct"], interval=self.interval,
                    eligible_bytes=t["eligible_bytes"], by_source=dict(t["by_source"]),
                    accuracy=self.accuracy, target=self.target, forecasts=n,
                    forecast_accuracy=avg("hits"), confidence=avg("confidence"),
                    expected=avg("reward"), novelty=avg("novelty"),
                    brier=avg("reward_brier"), raw_brier=avg("confidence_brier"),
                    confidence_mae=avg("confidence_error"), reward_mae=avg("reward_error"),
                    novelty_mae=avg("novelty_error"), value_mae=avg("value_error"),
                    value=m["value"] if n else None, delta=m["delta"] if n else None,
                    confidence_novelty=corr("confidence","novelty","confidence_novelty"),
                    novelty_value=corr("novelty","value_sum","novelty_value"),
                    confidence_value=corr("confidence","value_sum","confidence_value"),
                    confidence_reward=corr("confidence","reward","confidence_reward"),
                    confidence_hit=corr("confidence","hits","confidence_hits"),
                    reward_hit=corr("reward","hits","reward_hits"))

        if self.sparse:
            result.update(average_reward=self.average_reward, boosted=m["boosted"],
                          earned=m["earned"], brier=None, payout_mse=avg("reward_brier"),
                          value_mae=m["td_error"]/m["td_count"] if m["td_count"] else None,
                          value_samples=m["td_count"])
        return result

    def consume(self, raw, network, wm, source, *, text=False, training=None):
        # Never join unrelated documents. Each eligible byte has probability 1/interval.
        left = max(0, len(raw)-1)
        self.totals['eligible_bytes'] += left
        pos = 0
        while left >= self.remaining:
            pos += self.remaining
            left -= self.remaining
            if self.reader in (ROUND_READER, sparse_reward.READER):
                from scripts.self_test_round import run_round
                # Keep the live novelty target but suppress nested sampling.
                token = _live.set((self, None, source, None))
                try:
                    run_round(self, network, wm, raw[:pos], raw[pos], source, text, training)
                finally:
                    _live.reset(token)
            else:
                inputs = byte_options(raw[:pos], wm, text=text)
                prediction = self.predict(network, inputs)
                self.confirm(prediction, raw[pos], source)
            self.remaining = self._gap()
        self.remaining -= left

    @torch.enable_grad()
    def predict(self, network, inputs):
        """One normal option decision. No answer is available at this point."""
        # Share parameters, not the transient last_* fields of the real action.
        view = copy(network)
        view.predicting_byte = True
        view._buffers = network._buffers.copy()
        view.accuracy_prior = network.accuracy_prior.new_tensor(self.prior)
        ctx, options, familiarity = inputs
        logits, value = view((ctx.detach(), options.detach()))
        logits = logits[:len(options)]
        guess = int(logits.detach().argmax())
        return (network, logits, view.last_reward_pred[guess], guess, view.last_confidence,
                view.last_novelty, value, familiarity)

    @torch.enable_grad()
    def confirm(self, prediction, actual, source):
        """All four labels come from this exposure, after the forecast."""
        network, logits, reward, guess, confidence, novelty, value, fam = prediction
        hit = int(guess == actual)
        t = self.totals
        target = (t["correct"] + hit) / (t["tests"] + 1)
        previous = self.accuracy
        nov_target = self.novelty(fam, "prefix", commit=False)
        c, r, v, nov = (float(x.detach()) for x in (confidence, reward, value, novelty))
        # Supervise the actual byte. Surprise sets the strength, not the label.
        loss = -(1 + abs(hit-c)) * logits.log_softmax(0)[actual]
        for forecast, label_ in ((confidence, hit), (reward, hit), (value, target)):
            loss = loss + torch.nn.functional.binary_cross_entropy(
                forecast, forecast.new_tensor(label_))
        loss = loss + (novelty-nov_target).square()
        params = [p for p in network.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        updates = [(p, g) for p, g in zip(params, grads) if g is not None]
        norm = torch.stack([g.norm() for _, g in updates]).norm()
        if not torch.isfinite(norm):
            return
        # A separate small SGD step avoids touching PPO's momentum or gradients.
        with torch.no_grad():
            scale = -1e-4 * min(1., .5 / max(float(norm), 1e-12))
            for param, grad in updates:
                param.add_(grad, alpha=scale)
        self.novelty(fam, "prefix")
        self.record(network, source, hit, c, r, v, nov, nov_target)

    def record(self, network, source, hit, c, r, v, nov, nov_target, *, earned=None):
        t = self.totals
        previous = self.accuracy
        target = (t["correct"] + hit) / (t["tests"] + 1)
        t["tests"] += 1
        t["correct"] += hit
        t["by_source"][source] = t["by_source"].get(source, 0)+1
        m = self.metrics
        observed = hit if earned is None else earned
        if self.sparse:
            m["earned"] += earned
            m["boosted"] += int(earned > sparse_reward.BASE)
        for key, amount in dict(n=1, hits=hit, confidence=c, reward=r, novelty=nov,
                confidence_sq=c*c, reward_sq=r*r, confidence_hits=c*hit,
                novelty_sq=nov*nov, value_sum=v, value_sum_sq=v*v,
                confidence_novelty=c*nov, novelty_value=nov*v, confidence_value=c*v,
                reward_hits=r*hit, confidence_reward=c*r, confidence_brier=(hit-c)**2,
                reward_brier=(observed-r)**2, value_error=0. if self.sparse else abs(target-v),
                novelty_error=abs(nov_target-nov), confidence_error=abs(c-hit),
                reward_error=abs(r-observed)).items():
            m[key] += amount
        m["value"] = v
        m["delta"] = target-previous if previous is not None else None
        self.bind(network)


def byte_options(prefix, wm, *, text=False):
    """Read persistent graph records with private activation and diagnostics.

    Only revealed bytes enter this view. The normal one-hop text spread can
    refresh edge records by assignment, so redirect those writes locally.
    """
    view = copy(wm)
    view._ctx_activation = wm._ctx_activation.copy()
    view._ctx_activation_count = wm._ctx_activation_count.copy()
    view._edges = ChainMap({}, wm._edges)
    view.pack_nodes, view.pack_links = {}, {}
    if text:
        # Preserve incomplete UTF-8 only in the raw byte path. Use known
        # lexical nodes without registering guesses or speculative words.
        words = prefix.decode("utf8", errors="ignore").split()
        view.activate_context([word for word in words if word in wm.vocab])
    view.activate_bytes(prefix, register=False)
    return (*view.get_compact_state_activated(ALPHABET), view.compute_familiarity())
