"""Forward net reward per executed action, continuous across tasks and episodes."""
import torch

SHORT, LONG = 64, 256
TARGET = "forward_net_per_action_64_256_v1"


def _mean(xs):
    return sum(xs) / len(xs)


def _trend(values):
    return _mean(values[-SHORT:]) - _mean(values)


def rate_batch(steps, state, measurements):
    """Label earlier predictions only after both future windows are complete.

    Keep at most LONG-1 detached value inputs between calls. No action identity,
    task boundaries, ground truth or timing metadata enter the prediction.
    """
    pending = state.setdefault("pending", [])
    history = state.setdefault("history", [])
    # Rebuild rolling sums at the batch boundary. The serialized queues and
    # the 64/256-action labels stay compatible with existing checkpoints.
    past_sum = sum(row[0] for row in history)
    short_sum = sum(row[0] for row in pending[:SHORT])
    long_sum = sum(row[0] for row in pending)
    inputs, targets = [], []
    for step in steps:
        features, forecast = step[7]
        reward = step[9]
        measurements.setdefault("rewards", []).append(reward)
        prior = past_sum / LONG if len(history) == LONG else None
        if len(history) == LONG:
            past_sum -= history[0][0]
        past_sum += reward
        long_sum += reward
        if len(pending) < SHORT:
            short_sum += reward
        pending.append((reward, features.detach().cpu(), forecast, prior))
        history.append((reward, forecast))
        del history[:-LONG]
        if len(pending) < LONG:
            continue
        target = (short_sum / SHORT + long_sum / LONG) / 2
        short_sum += pending[SHORT][0] - pending[0][0]
        long_sum -= pending[0][0]
        _, x, pred, base = pending.pop(0)
        inputs.append(x)
        targets.append(target)
        measurements.setdefault("results", []).append((target, pred, base))
    if not inputs:
        return ()
    return torch.stack(inputs), torch.tensor(targets)


def summarize(state, measurements):
    """Use the original pre-action forecasts, never estimates after an update."""
    results = measurements.get("results", [])
    history = state.get("history", [])
    pairs = [(t,p,b) for t,p,b in results if b is not None]
    metrics = {"value_target": TARGET, "value_rate_samples": len(results),
               "value_baseline_samples": len(pairs)}
    if measurements.get("rewards"):
        metrics["net_per_action"] = _mean(measurements["rewards"])
    if len(history) == LONG:
        observed, forecasts = zip(*history)
        metrics.update(rate_64=_mean(observed[-SHORT:]), rate_256=_mean(observed),
                       rate_trend=_trend(observed), predicted_rate=_mean(forecasts),
                       predicted_trend=_trend(forecasts))
    if pairs:
        metrics["rate_model_mae"] = _mean([abs(p-t) for t,p,b in pairs])
        metrics["rate_baseline_mae"] = _mean([abs(b-t) for t,p,b in pairs])
    if results:
        errors = [p-t for t,p,_ in results]
        metrics["value_mae"] = _mean([abs(e) for e in errors])
        def variance(x):
            mean = _mean(x)
            return _mean([(v-mean)**2 for v in x])
        var = variance([t for t,_,_ in results])
        if var > 1e-8:
            metrics["value_explained_var"] = 1 - variance(errors) / var
    return metrics
