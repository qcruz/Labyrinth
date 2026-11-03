#!/usr/bin/env python3
"""Llama Conversation training suite.

Flow:
  1. PRE-BENCHMARK: Eval all domains (3 eps each)
  2. TRAIN: 5 epochs on 3 shuffled domains (standard incremental)
  3. CONVERSATION: N episodes of Llama conversation (WM absorbs during convo)
  4. POST-BENCHMARK: Same eval — measure delta from conversation
  5. Save checkpoint

Usage: python3 -u scripts/train_llama_conversation.py
"""

import sys, os, time, random, torch
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_an, collect_episodes, ppo_update,
)
from scripts.train_incremental import (
    build_wm_enriched, ALL_DOMAINS, ENABLED_CONTROLS,
    DOMAINS_PER_EPOCH, ALWAYS_INCLUDE, DOMAIN_GROUPS,
)
from src.environments.llama_conversation import LlamaConversationEnv

CKPT_PATH = "checkpoints/llama_convo_v1.pt"
SOURCE_CKPT = "checkpoints/incremental_v16.pt"
TRAIN_EPOCHS = 5
CONVO_EPISODES = 3
BENCH_EPS = 3


def build_envs(wm, an):
    """Build all standard training domains."""
    all_domains = []
    for name, cls, diff in ALL_DOMAINS:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an)
        env._enabled_controls = set(ENABLED_CONTROLS)
        all_domains.append((name, env))
    return all_domains


def benchmark(wm, an, all_domains, n_eps=BENCH_EPS):
    """Quick benchmark: n_eps per domain, return {name: acc}."""
    results = {}
    for name, env in all_domains:
        accs = []
        for _ in range(n_eps):
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=1)
            accs.append(acc)
        results[name] = sum(accs) / len(accs)
    return results


def train_block(wm, an, all_domains, n_epochs, optimizer, cw_optimizer):
    """Standard incremental training block."""
    t0 = time.time()
    for ep in range(n_epochs):
        always = [(n, e) for n, e in all_domains if n in ALWAYS_INCLUDE]
        rest = [(n, e) for n, e in all_domains if n not in ALWAYS_INCLUDE]
        random.shuffle(rest)
        n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
        domains = always + rest[:n_pick]
        random.shuffle(domains)

        ep_accs = {}
        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(
                wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_accs[name] = acc

        acc_str = " ".join(f"{n}={v:.0%}" for n, v in sorted(ep_accs.items()))
        print(f"    ep {ep+1}: {acc_str} [{time.time()-t0:.0f}s]", flush=True)


ALL_CONTROLS = {"optionState", "submit", "retrieve", "generate", "review",
                "absorb", "skip"}

def train_conversations(wm, an, optimizer, cw_optimizer, n_epochs, difficulty=1):
    """Train on Llama conversation env with full controls."""
    env = LlamaConversationEnv(difficulty=difficulty)
    env.set_tools(wm, an=an)
    env._enabled_controls = set(ALL_CONTROLS)

    t0 = time.time()
    for ep in range(n_epochs):
        steps, acc, counts, combos, sub_samples = collect_episodes(
            wm, an, env, batch_size=3)
        ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                   submit_samples=sub_samples, cw_optimizer=cw_optimizer)

        ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"    ep {ep+1}: acc={acc:.0%} controls=[{ctrl_str}] [{time.time()-t0:.0f}s]",
              flush=True)


def print_benchmark(results, label):
    """Print benchmark results."""
    print(f"\n  [{label}]")
    for group, members in DOMAIN_GROUPS.items():
        vals = [results.get(m, None) for m in members]
        vals = [v for v in vals if v is not None]
        if vals:
            avg = sum(vals) / len(vals)
            pp = (avg - 0.20) * 100
            print(f"    {group:>12s}: {avg:.1%}  ({pp:+.0f}pp above random)")


def print_comparison(pre, post):
    """Print pre vs post benchmark comparison."""
    print(f"\n  [COMPARISON]")
    print(f"  {'Domain':>12s}  {'Pre':>7s}  {'Post':>7s}  {'Delta':>8s}")
    print(f"  {'-'*40}")
    for group, members in DOMAIN_GROUPS.items():
        pre_vals = [pre.get(m, None) for m in members]
        post_vals = [post.get(m, None) for m in members]
        pre_vals = [v for v in pre_vals if v is not None]
        post_vals = [v for v in post_vals if v is not None]
        if pre_vals and post_vals:
            pre_avg = sum(pre_vals) / len(pre_vals)
            post_avg = sum(post_vals) / len(post_vals)
            delta = (post_avg - pre_avg) * 100
            print(f"  {group:>12s}  {pre_avg:>6.1%}  {post_avg:>6.1%}  {delta:>+7.1f}pp")


def main():
    random.seed(42); torch.manual_seed(42)

    wm = build_wm_enriched()
    an = build_an(wm)

    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)
    start_epoch = 0

    # Load checkpoint
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        if "cw_opt_state" in ckpt:
            cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed from epoch {start_epoch}")
    elif os.path.exists(SOURCE_CKPT):
        ckpt = torch.load(SOURCE_CKPT, weights_only=False)
        an.load_state_dict(ckpt["an_state"])
        optimizer.load_state_dict(ckpt["opt_state"])
        if "cw_opt_state" in ckpt:
            cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
        start_epoch = ckpt["epoch"]
        print(f"Loaded v16 epoch {start_epoch} as starting point")
    else:
        print("Starting fresh")

    def save_ckpt(label=""):
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            "an_state": an.state_dict(),
            "opt_state": optimizer.state_dict(),
            "cw_opt_state": cw_optimizer.state_dict(),
            "epoch": start_epoch,
        }, CKPT_PATH)
        print(f"  Saved checkpoint {label}", flush=True)

    # ── LLAMA CONVERSATION TRAINING ──
    print(f"\n{'='*60}")
    print(f"Llama conversation training (5-epoch batches, 3 eps/epoch)")
    print(f"{'='*60}")
    convo_epoch = 0
    for batch in range(10):
        wm_diag_before = wm.get_diagnostics()
        print(f"\n  --- Batch {batch+1} (epochs {convo_epoch+1}-{convo_epoch+5}) ---")
        train_conversations(wm, an, optimizer, cw_optimizer, n_epochs=5, difficulty=1)
        convo_epoch += 5
        wm_diag_after = wm.get_diagnostics()
        print(f"  WM: {wm_diag_before['total_nodes']}→{wm_diag_after['total_nodes']} nodes, "
              f"{wm_diag_before['total_edges']}→{wm_diag_after['total_edges']} edges")
        save_ckpt(f"(+{convo_epoch} convo epochs)")


if __name__ == "__main__":
    main()
