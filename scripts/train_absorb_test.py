#!/usr/bin/env python3
"""AN/MLP Merge Test — Can two separately-trained ANs be merged?

Trains Model A on math domains, Model B on language domains (same WM).
Then tests various merge strategies on all 6 domains.
"""

import sys, os, time, random, copy, torch
import torch.nn.functional as F
from collections import Counter, OrderedDict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_an, collect_episodes, ppo_update,
)
from scripts.train_incremental import build_wm_enriched, ENABLED_CONTROLS

from src.environments.token_math import TokenMathEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv

CKPT_A = "checkpoints/absorb_test_A.pt"
CKPT_B = "checkpoints/absorb_test_B.pt"
EPOCHS = 20
BATCH_SIZE = 5

DOMAINS_A = [
    ("TokenMath_lv1", TokenMathEnv, 1),
    ("Equiv_lv1", EquivalenceProofEnv, 1),
    ("Sequence_lv1", SequenceCompletionEnv, 1),
]

DOMAINS_B = [
    ("FactsQA_lv1", FactsQAEnv, 1),
    ("Category_lv1", CategoryMembershipEnv, 1),
    ("Kinship_lv1", KinshipReasoningEnv, 1),
]


def make_envs(domain_list, wm, an):
    """Build environment instances."""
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


def train_model(wm, domains, ckpt_path, label):
    """Train a fresh AN on given domains for EPOCHS epochs."""
    an = build_an(wm)
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)

    envs = make_envs(domains, wm, an)
    print(f"\n{'='*60}")
    print(f"Training {label}: {[n for n,_ in envs]}")
    print(f"{'='*60}")

    t0 = time.time()
    for ep in range(EPOCHS):
        random.shuffle(envs)
        ep_accs = {}
        for name, env in envs:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=BATCH_SIZE)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_accs[name] = acc

        acc_str = " ".join(f"{n}={v:.0%}" for n, v in ep_accs.items())
        print(f"  ep {ep+1:3d}: {acc_str} [{time.time()-t0:.0f}s]", flush=True)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "cw_opt_state": cw_optimizer.state_dict(),
        "epoch": EPOCHS,
    }, ckpt_path)
    print(f"Saved {label} to {ckpt_path}")
    return an


def evaluate_an(an, wm, domain_list, label, n_episodes=10):
    """Evaluate an AN on a set of domains (greedy via collect_episodes)."""
    envs = make_envs(domain_list, wm, an)
    results = {}
    for name, env in envs:
        correct = 0
        total = 0
        for _ in range(n_episodes):
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=1)
            correct += acc * 1  # acc is fraction for batch=1
            total += 1
        results[name] = correct / total if total > 0 else 0.0
    return results


def avg_state_dicts(sd_a, sd_b, alpha=0.5):
    """Average two state dicts. alpha=0.5 is equal weighting."""
    merged = OrderedDict()
    for key in sd_a:
        if key in sd_b:
            merged[key] = alpha * sd_a[key] + (1 - alpha) * sd_b[key]
        else:
            merged[key] = sd_a[key]
    # Include any keys only in B
    for key in sd_b:
        if key not in sd_a:
            merged[key] = sd_b[key]
    return merged


def selective_merge(sd_base, sd_other, merge_prefixes, alpha=0.5):
    """Merge only layers matching prefixes, keep base for everything else."""
    merged = OrderedDict()
    for key in sd_base:
        if any(key.startswith(p) for p in merge_prefixes):
            if key in sd_other:
                merged[key] = alpha * sd_base[key] + (1 - alpha) * sd_other[key]
            else:
                merged[key] = sd_base[key]
        else:
            merged[key] = sd_base[key]
    return merged


def print_results(all_results, all_domains):
    """Print comparison table."""
    domain_names = [n for n, _, _ in all_domains]
    header = f"{'Strategy':>25s}"
    for d in domain_names:
        header += f"  {d:>12s}"
    header += f"  {'AVG':>6s}"
    print(header)
    print("-" * len(header))

    for strategy, results in all_results.items():
        row = f"{strategy:>25s}"
        vals = []
        for d in domain_names:
            v = results.get(d, 0.0)
            vals.append(v)
            row += f"  {v:>11.1%}"
        avg = sum(vals) / len(vals) if vals else 0.0
        row += f"  {avg:>5.1%}"
        print(row)


def main():
    random.seed(42)
    torch.manual_seed(42)

    # Build shared WM
    wm = build_wm_enriched()

    # Train both models
    an_a = train_model(wm, DOMAINS_A, CKPT_A, "Model A (Math)")

    random.seed(42)
    torch.manual_seed(42)
    an_b = train_model(wm, DOMAINS_B, CKPT_B, "Model B (Language)")

    sd_a = copy.deepcopy(an_a.state_dict())
    sd_b = copy.deepcopy(an_b.state_dict())

    all_domains = DOMAINS_A + DOMAINS_B
    all_results = {}

    print(f"\n{'='*60}")
    print(f"EVALUATION — 10 episodes per domain")
    print(f"{'='*60}")

    # 1. Baseline A on all domains
    print("\nEvaluating: Model A (as trained)...")
    all_results["Model A (native)"] = evaluate_an(an_a, wm, all_domains, "A-native")

    # 2. Baseline B on all domains
    print("Evaluating: Model B (as trained)...")
    all_results["Model B (native)"] = evaluate_an(an_b, wm, all_domains, "B-native")

    # 3. Full AN weight average
    print("Evaluating: Full AN average...")
    an_full_avg = build_an(wm)
    an_full_avg.load_state_dict(avg_state_dicts(sd_a, sd_b, alpha=0.5))
    all_results["Full AN avg (50/50)"] = evaluate_an(an_full_avg, wm, all_domains, "full-avg")

    # 4. Scoring head only merge (A's transformer + averaged scoring head)
    print("Evaluating: A transformer + avg scoring head...")
    an_a_merged_sh = build_an(wm)
    an_a_merged_sh.load_state_dict(
        selective_merge(sd_a, sd_b, ["scoring_head"], alpha=0.5))
    all_results["A policy + avg MLP"] = evaluate_an(an_a_merged_sh, wm, all_domains, "A+avgMLP")

    # 5. B's transformer + averaged scoring head
    print("Evaluating: B transformer + avg scoring head...")
    an_b_merged_sh = build_an(wm)
    an_b_merged_sh.load_state_dict(
        selective_merge(sd_b, sd_a, ["scoring_head"], alpha=0.5))
    all_results["B policy + avg MLP"] = evaluate_an(an_b_merged_sh, wm, all_domains, "B+avgMLP")

    # 6. Full avg with different alpha values
    for alpha in [0.3, 0.7]:
        print(f"Evaluating: Full AN average (alpha={alpha})...")
        an_alpha = build_an(wm)
        an_alpha.load_state_dict(avg_state_dicts(sd_a, sd_b, alpha=alpha))
        all_results[f"Full AN avg ({int(alpha*100)}A/{int((1-alpha)*100)}B)"] = \
            evaluate_an(an_alpha, wm, all_domains, f"avg-{alpha}")

    # 7. Layer-by-layer: merge only transformer layers, keep scoring heads separate
    print("Evaluating: Avg transformer + A's scoring head...")
    an_tf_avg_a = build_an(wm)
    # Merge everything except scoring_head
    tf_merged = OrderedDict()
    for key in sd_a:
        if key.startswith("scoring_head"):
            tf_merged[key] = sd_a[key]  # keep A's scoring head
        elif key in sd_b:
            tf_merged[key] = 0.5 * sd_a[key] + 0.5 * sd_b[key]
        else:
            tf_merged[key] = sd_a[key]
    an_tf_avg_a.load_state_dict(tf_merged)
    all_results["Avg transformer + A MLP"] = evaluate_an(an_tf_avg_a, wm, all_domains, "avgTF+A")

    print("Evaluating: Avg transformer + B's scoring head...")
    an_tf_avg_b = build_an(wm)
    tf_merged_b = OrderedDict()
    for key in sd_b:
        if key.startswith("scoring_head"):
            tf_merged_b[key] = sd_b[key]  # keep B's scoring head
        elif key in sd_a:
            tf_merged_b[key] = 0.5 * sd_a[key] + 0.5 * sd_b[key]
        else:
            tf_merged_b[key] = sd_b[key]
    an_tf_avg_b.load_state_dict(tf_merged_b)
    all_results["Avg transformer + B MLP"] = evaluate_an(an_tf_avg_b, wm, all_domains, "avgTF+B")

    # Print final comparison
    print(f"\n{'='*60}")
    print(f"RESULTS — AN/MLP Merge Test")
    print(f"{'='*60}\n")

    print("Model A domains: TokenMath, Equiv, Sequence (Math)")
    print("Model B domains: FactsQA, Category, Kinship (Language)\n")

    print_results(all_results, all_domains)

    # Summary analysis
    print(f"\n{'='*60}")
    print(f"ANALYSIS")
    print(f"{'='*60}")

    a_native = all_results["Model A (native)"]
    b_native = all_results["Model B (native)"]
    full_avg = all_results["Full AN avg (50/50)"]

    # A's domains: did merging help or hurt?
    a_own = sum(a_native.get(n, 0) for n, _, _ in DOMAINS_A) / len(DOMAINS_A)
    a_cross = sum(a_native.get(n, 0) for n, _, _ in DOMAINS_B) / len(DOMAINS_B)
    b_own = sum(b_native.get(n, 0) for n, _, _ in DOMAINS_B) / len(DOMAINS_B)
    b_cross = sum(b_native.get(n, 0) for n, _, _ in DOMAINS_A) / len(DOMAINS_A)
    avg_a_dom = sum(full_avg.get(n, 0) for n, _, _ in DOMAINS_A) / len(DOMAINS_A)
    avg_b_dom = sum(full_avg.get(n, 0) for n, _, _ in DOMAINS_B) / len(DOMAINS_B)

    print(f"\n  Model A: own domains {a_own:.1%}, cross domains {a_cross:.1%}")
    print(f"  Model B: own domains {b_own:.1%}, cross domains {b_cross:.1%}")
    print(f"  Full avg: A domains {avg_a_dom:.1%} (vs A native {a_own:.1%}, delta {(avg_a_dom-a_own)*100:+.1f}pp)")
    print(f"  Full avg: B domains {avg_b_dom:.1%} (vs B native {b_own:.1%}, delta {(avg_b_dom-b_own)*100:+.1f}pp)")

    best_strategy = max(all_results.items(), key=lambda x: sum(x[1].values()) / len(x[1]))
    print(f"\n  Best overall strategy: {best_strategy[0]} "
          f"(avg {sum(best_strategy[1].values())/len(best_strategy[1].values()):.1%})")


if __name__ == "__main__":
    main()
