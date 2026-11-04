#!/usr/bin/env python3
"""Test three independent fixes for the Equiv control-looping trap.

A: Increase no-submit timeout penalty from -1.0 to -2.0
B: Consecutive control cooldown (max 2 of same non-workflow control)
C: More training epochs (50 instead of 15)

Each test: Phase 1 (10 eps, os+sub, D1) → Phase 3 (N eps, +ret+dec+rev, D1+D2)
Uses 10 domains (core 5 + Calibration, GapDetect, Kinship, TopicCont, TextPred).

Usage: python3 -u scripts/test_equiv_fixes.py [A|B|C]
"""

import sys, os, random, time, copy
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update, evaluate, print_eval,
)
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.token_math import TokenMathEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.topic_continuation import TopicContinuationEnv
from src.environments.text_prediction import TextPredictionEnv


ENV_SPECS = [
    ("FactsQA", FactsQAEnv),
    ("Category", CategoryMembershipEnv),
    ("Sequence", SequenceCompletionEnv),
    ("Equiv", EquivalenceProofEnv),
    ("TokenMath", TokenMathEnv),
    ("Calibration", ConfidenceCalibrationEnv),
    ("GapDetect", GapDetectionEnv),
    ("Kinship", KinshipReasoningEnv),
    ("TopicCont", TopicContinuationEnv),
    ("TextPred", TextPredictionEnv),
]


def make_domains_expanded(wm, an, enabled_controls, difficulties=(1,)):
    domains = []
    for diff in difficulties:
        suffix = f"D{diff}"
        for name, cls in ENV_SPECS:
            try:
                env = cls(difficulty=diff)
            except TypeError:
                env = cls()
            env.set_tools(wm, an=an)
            env._enabled_controls = set(enabled_controls)
            domains.append((f"{name}{suffix}", env))
    return domains


def run_test(variant, wm, an):
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    # Phase 1: workflow discovery (10 eps, D1)
    print(f"\n{'='*60}")
    print(f"[{variant}] Phase 1: optionState + submit (10 eps, D1)")
    print(f"{'='*60}")
    controls_p1 = ["optionState", "submit"]
    domains = make_domains_expanded(wm, an, controls_p1, difficulties=(1,))
    t0 = time.time()

    for ep in range(10):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, f"[{variant}] Phase 1 eval")

    # Apply variant-specific fix
    if variant == "A":
        # Monkey-patch: increase timeout penalty
        from src.environments import control_env as ce
        ce._ORIG_TIMEOUT = -1.0
        # We'll patch at the env level
        for _, env in domains:
            env._timeout_penalty = -2.0

    # Phase 3: the trap scenario
    num_eps = 50 if variant == "C" else 15
    print(f"\n{'='*60}")
    print(f"[{variant}] Phase 3: +ret+dec+rev ({num_eps} eps, D1+D2)")
    print(f"{'='*60}")
    controls_p3 = ["optionState", "submit", "retrieve", "decompose", "review"]
    domains = make_domains_expanded(wm, an, controls_p3, difficulties=(1, 2))

    if variant == "A":
        for _, env in domains:
            env._timeout_penalty = -2.0
    elif variant == "B":
        for _, env in domains:
            env._max_consecutive_same = 2

    t0 = time.time()
    for ep in range(num_eps):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.08)
            ep_accs.append(f"{name}={acc:.0%}")
        if ep % 5 == 0 or ep == num_eps - 1:
            print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, f"[{variant}] Phase 3 eval")
    return results


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("A", "B", "C"):
        print("Usage: python3 -u scripts/test_equiv_fixes.py [A|B|C]")
        print("  A: Increase timeout penalty to -2.0")
        print("  B: Consecutive control cooldown (max 2)")
        print("  C: More training epochs (50 instead of 15)")
        sys.exit(1)

    variant = sys.argv[1]
    random.seed(42); torch.manual_seed(42)
    print(f"Building WM for variant {variant}...")
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    results = run_test(variant, wm, an)
    print(f"\nVariant {variant} complete.")


if __name__ == "__main__":
    main()
