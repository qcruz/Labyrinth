#!/usr/bin/env python3
"""Focused 5-epoch training on WordRelations D1 + Logic D1.

Loads from incremental_v17 checkpoint, trains both domains every epoch,
saves to separate checkpoint. Detailed per-epoch breakdown.
"""

import sys, os, time, random, torch
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update, evaluate, print_eval,
)
from scripts.train_incremental import build_wm_enriched
from src.environments.word_relations import WordRelationsEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.tools.text_gen import TextGenTool

CKPT_OUT = "checkpoints/focused_wordrel_logic.pt"
# Resume from own checkpoint if it exists, otherwise from incremental v17
CKPT_IN = CKPT_OUT if os.path.exists(CKPT_OUT) else "checkpoints/incremental_v17.pt"
EPOCHS = 5
ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review", "evaluate", "absorb", "retrieve", "generate"}


def main():
    random.seed(42); torch.manual_seed(42)
    wm = build_wm_enriched()
    an = build_an(wm)

    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)
    start_epoch = 0

    if os.path.exists(CKPT_IN):
        ckpt = torch.load(CKPT_IN, weights_only=False)
        state = ckpt["an_state"]
        # Migrate layers if input size changed
        sh_key = "scoring_head.0.weight"
        op_key = "option_proj.weight"
        needs_migrate = False
        if sh_key in state and state[sh_key].shape[1] != an.num_wm_channels:
            print(f"  Migrating scoring head: {state[sh_key].shape[1]}→{an.num_wm_channels} ch")
            for k in list(state):
                if k.startswith("scoring_head"):
                    del state[k]
            needs_migrate = True
        if op_key in state and state[op_key].shape[1] != 27:
            print(f"  Migrating option_proj: {state[op_key].shape[1]}→27 ch")
            for k in list(state):
                if k.startswith("option_proj"):
                    del state[k]
            needs_migrate = True
        if needs_migrate:
            an.load_state_dict(state, strict=False)
        else:
            an.load_state_dict(state)
        try:
            optimizer.load_state_dict(ckpt["opt_state"])
        except (ValueError, KeyError):
            print("  Optimizer state mismatch — reinitializing")
        if "cw_opt_state" in ckpt:
            try:
                cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
            except (ValueError, KeyError):
                print("  CW optimizer state mismatch — reinitializing")
        start_epoch = ckpt["epoch"]
        print(f"Loaded from {CKPT_IN} (epoch {start_epoch})")
    else:
        print("No checkpoint found — starting fresh")

    # Load TextGen
    textgen = None
    leading_ckpt = "checkpoints/leading_model.pt"
    if os.path.exists(leading_ckpt):
        lm = torch.load(leading_ckpt, weights_only=False)
        if "textgen" in lm and lm["textgen"].get("trained"):
            textgen = TextGenTool()
            textgen.load_state_dict(lm["textgen"])
            print(f"TextGen loaded: vocab={len(textgen.token_to_id)}")
        del lm

    # Build domains — both run every epoch
    domains = []
    for name, cls, diff in [("WordRel_D7", WordRelationsEnv, 7),
                             ("Logic_D1", LogicPuzzleEnv, 1),
                             ("Logic_D2", LogicPuzzleEnv, 2)]:
        env = cls(difficulty=diff)
        env.set_tools(wm, an=an, textgen=textgen)
        env._enabled_controls = set(ENABLED_CONTROLS)
        domains.append((name, env))

    print(f"Domains: {[n for n,_ in domains]}")
    print(f"Controls: {ENABLED_CONTROLS}")
    print(f"Training {EPOCHS} epochs\n")

    t0 = time.time()
    all_accs = {n: [] for n, _ in domains}

    for ep in range(EPOCHS):
        ep_controls = Counter()
        ep_combos = Counter()
        ep_line = []

        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            all_accs[name].append(acc)
            ep_controls.update(counts)
            ep_combos.update(combos)
            ep_line.append(f"{name}={acc:.0%}")

        ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ep_controls.items()))
        print(f"  ep {ep+1}: {' '.join(ep_line)}  | {ctrl_str} [{time.time()-t0:.0f}s]",
              flush=True)

    # Summary
    print(f"\n  Summary ({EPOCHS} epochs):")
    for name in all_accs:
        vals = all_accs[name]
        print(f"    {name}: {' → '.join(f'{v:.0%}' for v in vals)}  avg={sum(vals)/len(vals):.1%}")

    # Top combos
    print(f"\n  Control combos (top 10):")
    for combo, count in ep_combos.most_common(10):
        print(f"    {count:5d}  {combo}")

    # Save
    end_epoch = start_epoch + EPOCHS
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "cw_opt_state": cw_optimizer.state_dict(),
        "epoch": end_epoch,
    }, CKPT_OUT)
    print(f"\nSaved to {CKPT_OUT} (epoch {end_epoch})")


if __name__ == "__main__":
    main()
