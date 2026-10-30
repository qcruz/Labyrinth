#!/usr/bin/env python3
"""Test escalating enrichment cost fix for the Equiv control-looping trap.

Same structure as test_equiv_fixes.py for direct comparison:
Phase 1 (10 eps, os+sub, D1) → Phase 3 (15 eps, +ret+dec+rev, D1+D2)
Uses 10 domains.

Usage: python3 -u scripts/test_escalating_cost.py
"""

import sys, os, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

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
]


def make_domains(wm, an, enabled_controls, difficulties=(1,)):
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


def main():
    random.seed(42); torch.manual_seed(42)
    print("Building WM for escalating cost test...")
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    # Phase 1: workflow discovery (10 eps, D1)
    print(f"\n{'='*60}")
    print("Phase 1: optionState + submit (10 eps, D1)")
    print(f"{'='*60}")
    controls_p1 = ["optionState", "submit"]
    domains = make_domains(wm, an, controls_p1, difficulties=(1,))
    t0 = time.time()

    for ep in range(20):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 1 eval (20 eps)")

    # Phase 3: +ret+dec+rev
    print(f"\n{'='*60}")
    print("Phase 3: +ret+dec+rev (10 eps, D1+D2) — escalating enrichment cost")
    print(f"{'='*60}")
    controls_p3 = ["optionState", "submit", "retrieve", "decompose", "review"]
    domains = make_domains(wm, an, controls_p3, difficulties=(1, 2))
    t0 = time.time()

    for ep in range(10):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.08)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 3 eval (escalating cost)")
    print("\nEscalating cost test complete.")


if __name__ == "__main__":
    main()
