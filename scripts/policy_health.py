"""TextProd policy diagnostics and recovery. No changes to graph or predictive heads."""
import torch


def entropy_coefficient(entropy_fraction, base):
    # Below half the maximum entropy, gradually increase exploration pressure.
    return max(base, 0.02 + 0.26 * max(0., 0.5 - entropy_fraction))


def policy_metrics(entropy, peak, outputs, attempts):
    return dict(policy_entropy=sum(entropy) / max(len(entropy), 1),
                top_action_probability=sum(peak) / max(len(peak), 1),
                unique_outputs=len(outputs), empty_rate=1 - sum(outputs.values()) / max(attempts, 1))


def collapsed(metrics):
    return (metrics["empty_rate"] >= .95 or
            (metrics["top_action_probability"] >= .98 and metrics["unique_outputs"] <= 1))


def soften(an, optimizer, factor=0.1):
    """Scale only the final policy scores and clear their stale Adam moments."""
    if not 0 < factor < 1:
        raise ValueError("Expected a scale between zero and one")
    with torch.no_grad():
        for param in an.policy_head.parameters():
            param.mul_(factor)
            optimizer.state.pop(param, None)


def observe(health, epoch, metrics, correct, exact, attempts):
    """Track five-epoch rates across restarts. Archive gains of a full point
    for retrieval or one tenth of a point for exact answers.
    """
    warning = collapsed(metrics)
    health["streak"] = health.get("streak", 0) + 1 if warning else 0
    window = health.setdefault("window", [])
    window.append((correct, exact, attempts))
    del window[:-5]
    reasons = []
    if len(window) == 5 and not warning:
        total = sum(row[2] for row in window)
        if total:
            for idx, key, threshold in [(0, "retrieval", .01), (1, "exact", .001)]:
                rate = sum(row[idx] for row in window) / total
                if rate >= health.get(key, 0.) + threshold:
                    health[key] = rate
                    reasons.append(key)
    if reasons:
        health["last_milestone"] = epoch
    return reasons
