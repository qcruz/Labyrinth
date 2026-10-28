#!/usr/bin/env python3
"""Observe trained model's novelty head + per-domain accuracy.

Loads the leading checkpoint and runs a few episodes per domain,
reporting accuracy, control usage, and novelty head quality.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from collections import Counter, defaultdict

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.training.checkpoint import load_checkpoint

# Import domains matching train_leading_model
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.token_math import TokenMathEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.exploration import ExplorationEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.topic_continuation import TopicContinuationEnv

# Novelty channels
NOVELTY_CHANNELS = [5, 6, 7, 11, 12]


def get_novelty_target(wm):
    """Get cached novelty targets from WM (computed before control token zeroing)."""
    return getattr(wm, '_last_novelty_targets', None)


def run_domain(wm, an, env, num_eps=3):
    """Run episodes, return accuracy, control counts, novelty stats."""
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    nov_mse_sum = 0.0
    nov_count = 0
    nov_spread_sum = 0.0

    for _ in range(num_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())

            # Novelty evaluation
            target = get_novelty_target(wm)
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                pred = an.last_novelty

            if target is not None and pred is not None and target.shape == pred.shape:
                mse = F.mse_loss(pred, target).item()
                nov_mse_sum += mse
                nov_spread_sum += pred.std().item()
                nov_count += 1

            action = logits.argmax().item()
            obs, reward, done, info = env.step(action)

            if "control" in info:
                control_counts[info["control"]] += 1
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

    acc = total_correct / max(total_attempts, 1)
    avg_mse = nov_mse_sum / max(nov_count, 1)
    avg_spread = nov_spread_sum / max(nov_count, 1)
    return acc, control_counts, avg_mse, avg_spread


def main():
    random.seed(42); torch.manual_seed(42)

    print("Loading checkpoint...")
    ckpt_path = "checkpoints/leading_model.pt"
    ckpt = load_checkpoint(ckpt_path)
    wm, an = ckpt["wm"], ckpt["an"]
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Build domain list
    domains = []
    for name, cls, kwargs in [
        ("EquivD1", EquivalenceProofEnv, {"difficulty": 1}),
        ("EquivD2", EquivalenceProofEnv, {"difficulty": 2}),
        ("FactsQA", FactsQAEnv, {"difficulty": 1}),
        ("Category", CategoryMembershipEnv, {"difficulty": 1}),
        ("Sequence", SequenceCompletionEnv, {"difficulty": 1}),
        ("TokenMath", TokenMathEnv, {"difficulty": 1}),
        ("TextPred", TextPredictionEnv, {"difficulty": 1}),
        ("Calibration", ConfidenceCalibrationEnv, {"difficulty": 1}),
        ("Signal", SignalRecognitionEnv, {"difficulty": 1}),
        ("GapDetect", GapDetectionEnv, {"difficulty": 1}),
        ("Kinship", KinshipReasoningEnv, {"difficulty": 1}),
        ("TopicCont", TopicContinuationEnv, {"difficulty": 1}),
        ("Exploration", ExplorationEnv, {}),
    ]:
        # Note: envs use their default control sets (from ControlEnv).
        # The AN trained with progressive scaffold — early rounds only had
        # optionState+submit. With all controls available, it may prefer
        # retrieve (highest logit) and never reach submit.
        env = cls(**kwargs)
        env.set_tools(wm, an=an)
        domains.append((name, env))

    print(f"\n{'Domain':<14} {'Acc':>6} {'Nov MSE':>8} {'Spread':>8}  Controls")
    print("-" * 75)

    for name, env in domains:
        acc, counts, mse, spread = run_domain(wm, an, env, num_eps=3)
        total = sum(counts.values())
        ctrl_str = "  ".join(f"{c}={counts[c]/total*100:.0f}%"
                             for c in sorted(counts.keys())) if total > 0 else "(none)"
        print(f"{name:<14} {acc:>5.1%} {mse:>8.4f} {spread:>8.4f}  {ctrl_str}")

    # Detailed novelty head sample
    print(f"\n{'='*60}")
    print("Sample novelty predictions (FactsQA, 1 step)")
    print(f"{'='*60}")
    env = FactsQAEnv(difficulty=1)
    env.set_tools(wm, an=an)
    env.reset(); wm.reset_memory()
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)
    ctx_t, opt_t = wm.get_compact_state_structured(
        env.get_option_tokens(), context_tokens=env.get_context_tokens())
    target = get_novelty_target(wm)
    with torch.no_grad():
        logits, _ = an((ctx_t, opt_t))
        pred = an.last_novelty
        conf = an.last_confidence

    opts = env.options if hasattr(env, 'options') else []
    print(f"  Context: {env.get_context_tokens()}")
    print(f"  {'Option':<20} {'Pred':>8} {'Target':>8} {'Conf':>8} {'Logit':>8}")
    for i, o in enumerate(opts):
        p = pred[i].item() if i < len(pred) else 0
        t = target[i].item() if target is not None and i < len(target) else 0
        c = conf[i].item() if i < len(conf) else 0
        l = logits[i].item() if i < len(logits) else 0
        print(f"  {o:<20} {p:>8.3f} {t:>8.3f} {c:>8.3f} {l:>8.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
