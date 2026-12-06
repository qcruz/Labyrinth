#!/usr/bin/env python3
"""Run a sandbox snapshot — fixed number of action steps, save full data.

Called by auto_train.py every N epochs for long-term behavioral tracking.
Step count increases each session to observe how the model uses more time.

Usage:
    python3 -u scripts/run_sandbox_snapshot.py --steps 100
    python3 -u scripts/run_sandbox_snapshot.py --steps 150 --greedy

Output: data/sandbox_snapshots/sandbox_ep{epoch}_{timestamp}.json
Index:  data/sandbox_snapshots/index.json
"""

import argparse
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAPSHOT_DIR = os.path.join(ROOT, "data", "sandbox_snapshots")

from src.environments.sandbox import SandboxEnv
from src.environments.control_env import CTRL_DISPLAY_NAMES
from scripts.train_focused import build_wm, build_an


def load_checkpoint():
    """Load AN + WM from the current training checkpoint."""
    candidates = [
        os.path.join(ROOT, "checkpoints", "incremental_v43_ctx_only.pt"),
        os.path.join(ROOT, "checkpoints", "leading_model.pt"),
    ]
    ckpt_path = None
    for c in candidates:
        if os.path.exists(c):
            ckpt_path = c
            break
    if ckpt_path is None:
        return None, None, None, None, None

    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")

    # Load WM from checkpoint
    wm = None
    if "wm_state" in ckpt:
        from src.world_model.token_graph_world_model import TokenGraphWorldModel
        wm = TokenGraphWorldModel()
        wm.load_state_dict(ckpt["wm_state"])
    else:
        wm = build_wm()

    # Build AN
    an = build_an(wm)
    if "an_state" in ckpt:
        state = ckpt["an_state"]
        new_sd = an.state_dict()
        for k in list(state):
            if k in new_sd and state[k].shape != new_sd[k].shape:
                del state[k]
        an.load_state_dict(state, strict=False)

    # Scoring AN
    scoring_an = build_an(wm)
    if "scoring_an_state" in ckpt:
        sc_state = ckpt["scoring_an_state"]
        sc_sd = scoring_an.state_dict()
        for k in list(sc_state):
            if k in sc_sd and sc_state[k].shape != sc_sd[k].shape:
                del sc_state[k]
        scoring_an.load_state_dict(sc_state, strict=False)

    # TextGen
    textgen = None
    if "textgen_state" in ckpt:
        try:
            from src.tools.text_gen import TextGenTool
            tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
            tg.load_state_dict(ckpt["textgen_state"])
            if tg._trained:
                textgen = tg
        except Exception:
            pass

    return wm, an, scoring_an, textgen, ckpt.get("epoch", 0)


def update_index(entry):
    """Append entry to the snapshot index file."""
    index_path = os.path.join(SNAPSHOT_DIR, "index.json")
    index = []
    if os.path.exists(index_path):
        try:
            with open(index_path) as f:
                index = json.load(f)
        except (json.JSONDecodeError, IOError):
            index = []
    index.append(entry)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)


def run(args):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    wm, an, scoring_an, textgen, epoch = load_checkpoint()
    if wm is None:
        print("No checkpoint found — skipping sandbox snapshot.")
        return

    print(f"Sandbox snapshot: epoch={epoch}, max_steps={args.steps}, "
          f"greedy={args.greedy}, WM={len(wm.vocab)}n/{len(wm._edges)}e")

    # Use a large round limit — we're step-limited, not round-limited
    sandbox = SandboxEnv(max_rounds=9999, textgen=textgen)
    sandbox.set_tools(wm, textgen=textgen, an=an)
    sandbox._scoring_an = scoring_an

    sandbox.reset()
    wm.reset_memory()

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)

    steps = []
    start = time.time()
    skip_decay = True
    step_num = 0
    done = False

    while step_num < args.steps and not done:
        if time.time() - start > 600:  # 10 min hard limit
            break

        tokens = sandbox.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        if not skip_decay:
            wm.step_decay_activation()
        skip_decay = False

        ctx_t, opt_t = wm.get_compact_state_activated(
            sandbox.get_option_tokens())

        with torch.no_grad():
            logits, value = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            if args.greedy:
                action = probs.argmax().item()
            else:
                action = torch.distributions.Categorical(probs).sample().item()

        # Head values
        conf = getattr(an, 'last_confidence', None)
        conf_val = conf.item() if conf is not None and conf.dim() == 0 else (
            conf.mean().item() if conf is not None else 0.5)

        nov = getattr(an, 'last_novelty', None)
        nov_val = nov.item() if nov is not None and nov.dim() == 0 else (
            nov.mean().item() if nov is not None else 0.5)

        rew_pred = getattr(an, 'last_reward_pred', None)
        if rew_pred is not None and rew_pred.dim() > 0:
            rew_pred_val = rew_pred[action].item()
        else:
            rew_pred_val = rew_pred.item() if rew_pred is not None else 0.0

        familiarity = wm.compute_familiarity()

        chosen_option = sandbox.options[action] if action < len(sandbox.options) else "?"
        display_name = CTRL_DISPLAY_NAMES.get(chosen_option, chosen_option)

        obs, reward, done, info = sandbox.step(action)
        step_num += 1

        text_output = ""
        if info.get("generated_text"):
            text_output = " ".join(info["generated_text"])
        elif info.get("content_selected"):
            text_output = info["content_selected"]

        steps.append({
            "step": step_num,
            "round": sandbox.round_num,
            "page": sandbox._current_page,
            "control": display_name,
            "confidence": round(conf_val, 4),
            "novelty": round(nov_val, 4),
            "familiarity": round(familiarity, 4),
            "value": round(value.item(), 4),
            "reward_pred": round(rew_pred_val, 4),
            "reward": round(reward, 4),
            "text_output": text_output,
        })

        if info.get("new_question"):
            new_ctx = sandbox.get_initial_context()
            wm.clear_context_activation()
            wm.activate_context(new_ctx)
            skip_decay = True

    elapsed = time.time() - start

    # Compute summary stats
    from collections import Counter
    control_counts = Counter(s["control"] for s in steps)
    page_visits = Counter(s["page"] for s in steps)
    avg_conf = sum(s["confidence"] for s in steps) / len(steps) if steps else 0
    avg_nov = sum(s["novelty"] for s in steps) / len(steps) if steps else 0
    avg_fam = sum(s["familiarity"] for s in steps) / len(steps) if steps else 0
    avg_value = sum(s["value"] for s in steps) / len(steps) if steps else 0
    unique_controls = len(control_counts)
    text_steps = sum(1 for s in steps if s["text_output"])

    summary = {
        "total_steps": step_num,
        "max_steps": args.steps,
        "rounds_completed": sandbox.round_num,
        "elapsed_sec": round(elapsed, 1),
        "control_counts": dict(control_counts.most_common()),
        "page_visits": dict(page_visits.most_common()),
        "unique_controls": unique_controls,
        "text_outputs": text_steps,
        "avg_confidence": round(avg_conf, 4),
        "avg_novelty": round(avg_nov, 4),
        "avg_familiarity": round(avg_fam, 4),
        "avg_value": round(avg_value, 4),
    }

    # Save full snapshot
    timestamp = int(time.time())
    filename = f"sandbox_ep{epoch}_{timestamp}.json"
    filepath = os.path.join(SNAPSHOT_DIR, filename)

    snapshot = {
        "epoch": epoch,
        "timestamp": timestamp,
        "max_steps": args.steps,
        "greedy": args.greedy,
        "wm_nodes": len(wm.vocab),
        "wm_edges": len(wm._edges),
        "summary": summary,
        "steps": steps,
    }

    with open(filepath, "w") as f:
        json.dump(snapshot, f)

    # Update index
    index_entry = {
        "epoch": epoch,
        "timestamp": timestamp,
        "filename": filename,
        "max_steps": args.steps,
        "greedy": args.greedy,
        "total_steps": step_num,
        "rounds": sandbox.round_num,
        "unique_controls": unique_controls,
        "text_outputs": text_steps,
        "avg_confidence": round(avg_conf, 4),
        "avg_novelty": round(avg_nov, 4),
        "avg_familiarity": round(avg_fam, 4),
        "avg_value": round(avg_value, 4),
        "top_controls": dict(control_counts.most_common(5)),
        "elapsed_sec": round(elapsed, 1),
    }
    update_index(index_entry)

    print(f"  Sandbox snapshot saved: {filename}")
    print(f"  {step_num} steps, {sandbox.round_num} rounds, "
          f"{unique_controls} unique controls, {text_steps} text outputs, "
          f"{elapsed:.1f}s")
    print(f"  Top controls: {', '.join(f'{k}={v}' for k, v in control_counts.most_common(5))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100,
                        help="Number of action steps to run")
    parser.add_argument("--greedy", action="store_true",
                        help="Use greedy (argmax) instead of stochastic sampling")
    args = parser.parse_args()
    run(args)
