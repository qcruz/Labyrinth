#!/usr/bin/env python3
"""Quick test: does the review cost (-0.05) fix the review trap?

Trains Phase 1 (optionState+submit, 10 eps) to establish workflow,
then Phase 3 (optionState+submit+retrieve+decompose+review, 15 eps)
to see if review still dominates. Equiv is the canary domain.
"""

import sys, os, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from scripts.train_focused import (
    build_wm, build_an, make_domains, collect_episodes,
    ppo_update, evaluate, print_eval,
)

random.seed(42); torch.manual_seed(42)
print("Building WM...")
wm = build_wm()
an = build_an(wm)
diag = wm.get_diagnostics()
print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")
optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

# Phase 1: workflow discovery (10 eps, D1 only)
print(f"\n{'='*60}")
print("Phase 1: optionState + submit (10 eps, D1)")
print(f"{'='*60}")
controls_p1 = ["optionState", "submit"]
domains = make_domains(wm, an, controls_p1, difficulties=(1,))
t0 = time.time()

for ep in range(10):
    ep_accs = []
    for name, env in domains:
        steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
        ppo_update(an, steps, optimizer, entropy_coeff=0.15)
        ep_accs.append(f"{name}={acc:.0%}")
    print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

results = evaluate(wm, an, domains, num_eps=3)
print_eval(results, "Phase 1 eval")

# Phase 3 directly: the trap scenario (15 eps, D1+D2)
print(f"\n{'='*60}")
print("Phase 3: +retrieve+decompose+review (15 eps, D1+D2)")
print(f"{'='*60}")
controls_p3 = ["optionState", "submit", "retrieve", "decompose", "review"]
domains = make_domains(wm, an, controls_p3, difficulties=(1, 2))
t0 = time.time()

for ep in range(15):
    ep_accs = []
    for name, env in domains:
        steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
        ppo_update(an, steps, optimizer, entropy_coeff=0.08)
        ep_accs.append(f"{name}={acc:.0%}")
    print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

results = evaluate(wm, an, domains, num_eps=3)
print_eval(results, "Phase 3 eval (review trap test)")

print("\nDone.")
