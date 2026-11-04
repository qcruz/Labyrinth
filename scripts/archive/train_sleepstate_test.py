#!/usr/bin/env python3
"""Test: 10 epochs of training on sleepstate-consolidated WM.

Same as train_incremental but applies sleepstate to the enriched WM
before training. Saves to separate checkpoint (v16s).
Loads AN policy from v16 to start from same point.
"""

import sys, os, time, random, torch
import torch.nn.functional as F
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_an, collect_episodes, ppo_update,
)
from scripts.train_incremental import (
    build_wm_enriched, ALL_DOMAINS, ENABLED_CONTROLS,
    DOMAINS_PER_EPOCH, ALWAYS_INCLUDE, DOMAIN_GROUPS,
)

CKPT_PATH = "checkpoints/incremental_v16s.pt"
SOURCE_CKPT = "checkpoints/incremental_v16.pt"
EPOCHS_PER_RUN = 10


def main():
    random.seed(42); torch.manual_seed(42)

    wm = build_wm_enriched()

    # Apply sleepstate consolidation
    stats = wm.sleepstate_consolidate(max_new_edges=5000, discount=0.3,
                                       min_edge_weight=0.5, max_neighbors_sample=50)
    diag = wm.get_diagnostics()
    print(f"  Sleepstate: +{stats['new_edges_created']} edges, "
          f"{stats['edges_strengthened']} strengthened, "
          f"now {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)
    start_epoch = 0

    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        if "cw_opt_state" in ckpt:
            cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed v16s from epoch {start_epoch}")
    elif os.path.exists(SOURCE_CKPT):
        ckpt = torch.load(SOURCE_CKPT, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        if "cw_opt_state" in ckpt:
            cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
        start_epoch = ckpt["epoch"]
        print(f"Loaded v16 epoch {start_epoch} as starting point for sleepstate test")
    else:
        print("Starting fresh")

    # Build all domains
    all_domains = []
    for name, cls, diff in ALL_DOMAINS:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an)
        env._enabled_controls = set(ENABLED_CONTROLS)
        all_domains.append((name, env))

    print(f"Domains: {[n for n,_ in all_domains]}")
    print(f"Domains per epoch: {DOMAINS_PER_EPOCH}")

    end_epoch = start_epoch + EPOCHS_PER_RUN
    t0 = time.time()
    session_accs = {g: [] for g in DOMAIN_GROUPS}
    session_controls = Counter()
    session_combos = Counter()

    for ep in range(start_epoch, end_epoch):
        always = [(n, e) for n, e in all_domains if n in ALWAYS_INCLUDE]
        rest = [(n, e) for n, e in all_domains if n not in ALWAYS_INCLUDE]
        random.shuffle(rest)
        n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
        domains = always + rest[:n_pick]
        random.shuffle(domains)

        ep_raw = {}
        ep_controls = Counter()
        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_raw[name] = acc
            ep_controls.update(counts)
            session_combos.update(combos)

        ep_combined = []
        for group, members in DOMAIN_GROUPS.items():
            vals = [ep_raw[m] for m in members if m in ep_raw]
            if vals:
                avg = sum(vals) / len(vals)
                session_accs[group].append(avg)
                ep_combined.append(f"{group}={avg:.0%}")

        session_controls.update(ep_controls)
        ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ep_controls.items()))
        print(f"  ep {ep+1:3d}: {' '.join(ep_combined)}  | {ctrl_str} [{time.time()-t0:.0f}s]", flush=True)

    print(f"\n  Session avg (ep {start_epoch+1}-{end_epoch}):")
    for group, vals in session_accs.items():
        if vals:
            print(f"    {group}: {sum(vals)/len(vals):.1%}")
    ctrl_avg = " ".join(f"{k}={v//EPOCHS_PER_RUN}" for k, v in sorted(session_controls.items()))
    print(f"    controls/ep: {ctrl_avg}")

    print(f"\n  Control combos (top 15):")
    for combo, count in session_combos.most_common(15):
        print(f"    {count:5d}  {combo}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "cw_opt_state": cw_optimizer.state_dict(),
        "epoch": end_epoch,
    }, CKPT_PATH)
    print(f"\nSaved sleepstate checkpoint at epoch {end_epoch}")


if __name__ == "__main__":
    main()
