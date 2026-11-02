#!/usr/bin/env python3
"""Test 4 merge levels: control, MLP-only, MLP+transformer, full merge.

Creates 4 checkpoints from pre-trained A+B, then trains each 10 epochs
on standard incremental setup (3 shuffled domains per epoch).
"""

import sys, os, time, random, copy, torch
from collections import Counter, OrderedDict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_an, collect_episodes, ppo_update
from scripts.train_incremental import (
    build_wm_enriched, ALL_DOMAINS, ENABLED_CONTROLS,
    DOMAINS_PER_EPOCH, ALWAYS_INCLUDE, DOMAIN_GROUPS,
)

CKPT_A = "checkpoints/absorb_test_A.pt"
CKPT_B = "checkpoints/absorb_test_B.pt"
EPOCHS = 10


def make_merged_state(sd_a, sd_b, merge_prefixes):
    """Average only keys matching prefixes, rest stays as fresh init."""
    fresh_an = build_an.__wrapped__ if hasattr(build_an, '__wrapped__') else None
    merged = OrderedDict()
    for key in sd_a:
        if any(key.startswith(p) for p in merge_prefixes):
            merged[key] = 0.5 * sd_a[key] + 0.5 * sd_b[key]
        # else: not included — will use fresh init
    return merged


def run_training(wm, an, label, all_domains):
    """Standard incremental training loop for EPOCHS epochs."""
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)

    print(f"\n  Training {label} — {EPOCHS} epochs, {DOMAINS_PER_EPOCH} domains/epoch")
    t0 = time.time()
    session_accs = {g: [] for g in DOMAIN_GROUPS}

    for ep in range(EPOCHS):
        always = [(n, e) for n, e in all_domains if n in ALWAYS_INCLUDE]
        rest = [(n, e) for n, e in all_domains if n not in ALWAYS_INCLUDE]
        random.shuffle(rest)
        n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
        domains = always + rest[:n_pick]
        random.shuffle(domains)

        ep_raw = {}
        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_raw[name] = acc

        ep_combined = []
        for group, members in DOMAIN_GROUPS.items():
            vals = [ep_raw[m] for m in members if m in ep_raw]
            if vals:
                avg = sum(vals) / len(vals)
                session_accs[group].append(avg)
                ep_combined.append(f"{group}={avg:.0%}")

        print(f"    ep {ep+1:3d}: {' '.join(ep_combined)} [{time.time()-t0:.0f}s]", flush=True)

    # Session averages
    avgs = {}
    for group, vals in session_accs.items():
        if vals:
            avgs[group] = sum(vals) / len(vals)
    return avgs


def main():
    # Load A and B state dicts
    ckpt_a = torch.load(CKPT_A, weights_only=False)
    ckpt_b = torch.load(CKPT_B, weights_only=False)
    sd_a = ckpt_a["an_state"]
    sd_b = ckpt_b["an_state"]
    print(f"Loaded A (epoch {ckpt_a['epoch']}) and B (epoch {ckpt_b['epoch']})")

    # Identify layer prefixes
    # scoring_head.* — the MLP
    # transformer.* / policy_head.* / value_head.* / confidence_head.* — transformer+heads
    # option_proj.* / context_proj.* — embeddings/projections
    mlp_prefixes = ["scoring_head"]
    transformer_prefixes = ["transformer", "policy_head", "value_head", "confidence_head"]
    embedding_prefixes = ["option_proj", "context_proj"]

    conditions = [
        ("1_control", []),  # nothing merged, fresh
        ("2_mlp_only", mlp_prefixes),
        ("3_mlp_transformer", mlp_prefixes + transformer_prefixes),
        ("4_full_merge", mlp_prefixes + transformer_prefixes + embedding_prefixes),
    ]

    all_results = {}

    for cond_name, prefixes in conditions:
        print(f"\n{'='*60}")
        print(f"CONDITION: {cond_name}")
        if prefixes:
            print(f"  Merged layers: {prefixes}")
        else:
            print(f"  Fresh model (control)")
        print(f"{'='*60}")

        # Reset seeds for fair comparison
        random.seed(42)
        torch.manual_seed(42)

        wm = build_wm_enriched()
        an = build_an(wm)

        if prefixes:
            # Load merged weights for matching prefixes
            merged_partial = OrderedDict()
            for key in sd_a:
                if any(key.startswith(p) for p in prefixes) and key in sd_b:
                    merged_partial[key] = 0.5 * sd_a[key] + 0.5 * sd_b[key]
            an.load_state_dict(merged_partial, strict=False)
            print(f"  Merged {len(merged_partial)} parameter tensors")

        # Build domains
        all_domains = []
        for name, cls, diff in ALL_DOMAINS:
            try:
                env = cls(difficulty=diff)
            except TypeError:
                env = cls()
            env.set_tools(wm, an=an)
            env._enabled_controls = set(ENABLED_CONTROLS)
            all_domains.append((name, env))

        avgs = run_training(wm, an, cond_name, all_domains)
        all_results[cond_name] = avgs

    # Final comparison
    print(f"\n{'='*60}")
    print(f"FINAL COMPARISON — session averages over {EPOCHS} epochs")
    print(f"{'='*60}\n")

    groups = list(DOMAIN_GROUPS.keys())
    header = f"  {'Condition':>20s}  " + "  ".join(f"{g:>10s}" for g in groups) + "   OVERALL"
    print(header)
    print(f"  {'-'*(len(header)-2)}")

    for cond_name, avgs in all_results.items():
        vals = [avgs.get(g, 0) for g in groups]
        overall = sum(v for v in vals if v > 0) / max(len([v for v in vals if v > 0]), 1)
        row = f"  {cond_name:>20s}  "
        row += "  ".join(f"{v:>9.1%}" if v > 0 else f"{'—':>10s}" for v in vals)
        row += f"   {overall:.1%}"
        print(row)

    # Delta vs control
    ctrl = all_results.get("1_control", {})
    if ctrl:
        print(f"\n  Delta vs control:")
        for cond_name, avgs in all_results.items():
            if cond_name == "1_control":
                continue
            deltas = []
            for g in groups:
                if g in avgs and g in ctrl:
                    deltas.append((g, (avgs[g] - ctrl[g]) * 100))
            overall_d = sum(d for _, d in deltas) / len(deltas) if deltas else 0
            delta_str = "  ".join(f"{g}={d:+.1f}pp" for g, d in deltas)
            print(f"    {cond_name:>20s}: {delta_str}  overall={overall_d:+.1f}pp")


if __name__ == "__main__":
    main()
