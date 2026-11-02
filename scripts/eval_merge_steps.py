#!/usr/bin/env python3
"""MLP merge test — does merged model train better than fresh?

Loads pre-trained A (math) and B (language) checkpoints.
Merges scoring MLPs, then trains on all 6 domains.
Compares against a fresh model trained the same way.
"""

import sys, os, time, random, copy, torch
from collections import Counter, OrderedDict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_an, collect_episodes, ppo_update
from scripts.train_incremental import build_wm_enriched, ENABLED_CONTROLS
from src.environments.token_math import TokenMathEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv

CKPT_A = "checkpoints/absorb_test_A.pt"
CKPT_B = "checkpoints/absorb_test_B.pt"
TRAIN_EPOCHS = 5
BATCH_SIZE = 5

ALL_DOMAINS = [
    ("TokenMath", TokenMathEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("FactsQA", FactsQAEnv, 1),
    ("Category", CategoryMembershipEnv, 1),
    ("Kinship", KinshipReasoningEnv, 1),
]


def make_envs(domain_list, wm, an):
    envs = []
    for name, cls, diff in domain_list:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an)
        env._enabled_controls = set(ENABLED_CONTROLS)
        envs.append((name, env))
    return envs


def train_epochs(an, wm, envs, n_epochs, label):
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)

    print(f"\n  Training {label} — {n_epochs} epochs on {[n for n,_ in envs]}")
    t0 = time.time()
    epoch_results = []
    for ep in range(n_epochs):
        random.shuffle(envs)
        ep_accs = {}
        for name, env in envs:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=BATCH_SIZE)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_accs[name] = acc
        epoch_results.append(ep_accs)
        acc_str = " ".join(f"{n}={v:.0%}" for n, v in sorted(ep_accs.items()))
        print(f"    ep {ep+1}: {acc_str} [{time.time()-t0:.0f}s]", flush=True)
    return epoch_results


def main():
    random.seed(42); torch.manual_seed(42)
    wm = build_wm_enriched()

    # Load pre-trained checkpoints
    an_a = build_an(wm)
    ckpt_a = torch.load(CKPT_A, weights_only=False)
    an_a.load_state_dict(ckpt_a["an_state"])
    sd_a = an_a.state_dict()

    an_b = build_an(wm)
    ckpt_b = torch.load(CKPT_B, weights_only=False)
    an_b.load_state_dict(ckpt_b["an_state"])
    sd_b = an_b.state_dict()

    print(f"Loaded Model A (epoch {ckpt_a['epoch']}) and Model B (epoch {ckpt_b['epoch']})")

    # ── Merged model: average scoring_head, average transformer ──
    print(f"\n{'='*60}")
    print(f"MLP MERGE: full weight average of A + B")
    print(f"{'='*60}")

    merged_sd = OrderedDict()
    for key in sd_a:
        if key in sd_b:
            merged_sd[key] = 0.5 * sd_a[key] + 0.5 * sd_b[key]
        else:
            merged_sd[key] = sd_a[key]

    an_merged = build_an(wm)
    an_merged.load_state_dict(merged_sd)
    envs_merged = make_envs(ALL_DOMAINS, wm, an_merged)

    random.seed(99); torch.manual_seed(99)
    merged_results = train_epochs(an_merged, wm, envs_merged, TRAIN_EPOCHS, "MERGED")

    # ── Control: fresh model ──
    print(f"\n{'='*60}")
    print(f"CONTROL: fresh model, same training")
    print(f"{'='*60}")

    an_fresh = build_an(wm)
    envs_fresh = make_envs(ALL_DOMAINS, wm, an_fresh)

    random.seed(99); torch.manual_seed(99)
    fresh_results = train_epochs(an_fresh, wm, envs_fresh, TRAIN_EPOCHS, "FRESH")

    # ── Comparison ──
    print(f"\n{'='*60}")
    print(f"COMPARISON: Merged vs Fresh (avg across {TRAIN_EPOCHS} epochs)")
    print(f"{'='*60}\n")

    domain_names = [n for n, _, _ in ALL_DOMAINS]
    print(f"  {'Domain':>12s}  {'Merged':>8s}  {'Fresh':>8s}  {'Delta':>8s}  {'pp>rand':>8s}")
    print(f"  {'-'*52}")

    for name in domain_names:
        m_vals = [ep.get(name, 0) for ep in merged_results if name in ep]
        f_vals = [ep.get(name, 0) for ep in fresh_results if name in ep]
        m_avg = sum(m_vals) / len(m_vals) if m_vals else 0
        f_avg = sum(f_vals) / len(f_vals) if f_vals else 0
        delta = (m_avg - f_avg) * 100
        pp = (m_avg - 0.20) * 100
        print(f"  {name:>12s}  {m_avg:>7.1%}  {f_avg:>7.1%}  {delta:>+7.1f}pp  {pp:>+7.0f}pp")

    # Overall
    all_m = [v for ep in merged_results for v in ep.values()]
    all_f = [v for ep in fresh_results for v in ep.values()]
    m_total = sum(all_m) / len(all_m)
    f_total = sum(all_f) / len(all_f)
    print(f"  {'OVERALL':>12s}  {m_total:>7.1%}  {f_total:>7.1%}  {(m_total-f_total)*100:>+7.1f}pp")


if __name__ == "__main__":
    main()
