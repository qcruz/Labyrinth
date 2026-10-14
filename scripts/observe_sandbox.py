"""
Observe the leading model in the sandbox environment.

Loads checkpoint, runs sandbox with zero reward, reports behavior.
Fast — no training, just observation.

Usage:
    python3 -u scripts/observe_sandbox.py
    python3 -u scripts/observe_sandbox.py --steps 500
    python3 -u scripts/observe_sandbox.py --checkpoint checkpoints/my_model.pt
"""

import argparse
import os
import sys
import time
import random
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.checkpoint import load_checkpoint
from src.environments.sandbox import SandboxEnv, PAGE_TYPES


def run_sandbox(wm, an, steps=200, time_limit=60):
    sandbox = SandboxEnv(max_steps=steps)
    sandbox.reset(); wm.reset_memory()
    done = False; start = time.time()

    while not done:
        if time.time() - start > time_limit:
            print(f"  (time limit {time_limit}s reached)", flush=True)
            break
        tokens = sandbox.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        state = wm.get_compact_state_tensor(
            sandbox.get_option_tokens(), context_tokens=sandbox.get_context_tokens())
        with torch.no_grad():
            logits, _ = an(state)
            action = torch.distributions.Categorical(
                F.softmax(logits, dim=-1)).sample().item()
        obs, reward, done, info = sandbox.step(action)
        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    summary = info.get("summary", {})
    action_log = info.get("action_log", [])
    total = summary.get("total_steps", len(action_log))
    pv = summary.get("page_visits", {})
    elapsed = time.time() - start

    return {
        "unique_pages": len(set(e["page"] for e in action_log)),
        "unique_actions": len(set(e["chosen"] for e in action_log)),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "nav_actions": summary.get("nav_actions", 0),
        "total_steps": total,
        "elapsed_sec": round(elapsed, 1),
        "activity_pct": {p: round(pv.get(p, 0) / max(total, 1) * 100, 1)
                         for p in PAGE_TYPES},
        "action_log": action_log,
    }


def main(args):
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        print(f"Train first: python3 -u scripts/train_leading_model.py")
        sys.exit(1)

    print(f"Loading {ckpt_path}...", flush=True)
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]
    meta = result["metadata"]

    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges", flush=True)
    if meta:
        print(f"Trained: {meta.get('eps_per_domain', '?')} eps/domain, "
              f"{meta.get('num_domains', '?')} domains", flush=True)
        if "domain_names" in meta:
            print(f"Domains: {', '.join(meta['domain_names'])}", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\nSandbox ({args.steps} steps, {args.time_limit}s limit)...", flush=True)
    sb = run_sandbox(wm, an, steps=args.steps, time_limit=args.time_limit)

    print(f"\n{'═' * 50}")
    print(f"  SANDBOX OBSERVATION")
    print(f"{'═' * 50}")
    print(f"  Pages visited:   {sb['unique_pages']}/5")
    print(f"  Unique actions:  {sb['unique_actions']}")
    print(f"  Total steps:     {sb['total_steps']}")
    print(f"  Nav actions:     {sb['nav_actions']}")
    print(f"  Absorptions:     {sb['absorptions']}")
    print(f"  Game attempts:   {sb['game_attempts']}")
    print(f"  Tokens written:  {sb['tokens_written']}")
    print(f"  Time:            {sb['elapsed_sec']}s")
    print(f"\n  Page activity:")
    for page in PAGE_TYPES:
        pct = sb["activity_pct"].get(page, 0)
        bar = "#" * int(pct / 2)
        print(f"    {page:<12} {pct:>5.1f}% {bar}")
    print(f"{'═' * 50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leading_model.pt")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--time_limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
