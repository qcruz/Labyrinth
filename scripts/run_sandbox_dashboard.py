"""
Run sandbox for the dashboard — writes step-by-step JSONL for live polling.

Usage (called by dashboard/serve.py, not directly):
    python3 -u scripts/run_sandbox_dashboard.py --rounds 20
    python3 -u scripts/run_sandbox_dashboard.py --rounds 20 --greedy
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
OUTPUT_PATH = os.path.join(ROOT, "logs", "sandbox_live.jsonl")

from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.environments.control_env import CTRL_DISPLAY_NAMES
from scripts.sandbox_eval import feedback, start_growth_window


def load_checkpoint():
    """Use the same active checkpoint and scorer as automatic snapshots."""
    from scripts.run_sandbox_snapshot import load_checkpoint as active_checkpoint
    try:
        return active_checkpoint(None)
    except FileNotFoundError:
        return None, None, None, None, None


def write_step(entry):
    """Append one JSON line to the output file."""
    with open(OUTPUT_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run(args):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    # Clear previous output — write header line
    with open(OUTPUT_PATH, "w") as f:
        f.write(json.dumps({"type": "header", "status": "running",
                            "rounds": args.rounds, "greedy": args.greedy,
                            "started": time.time()}) + "\n")

    wm, an, scoring_an, textgen, epoch = load_checkpoint()
    if wm is None:
        write_step({"type": "error", "msg": "No checkpoint found"})
        return

    write_step({"type": "info", "epoch": epoch,
                "wm_nodes": len(wm.vocab),
                "wm_edges": len(wm._edges)})

    sandbox = SandboxEnv(max_rounds=args.rounds, textgen=textgen)
    sandbox.audio_path = os.path.join(os.path.dirname(OUTPUT_PATH),"sandbox_audio.wav")
    sandbox.set_tools(wm, textgen=textgen, an=an, teach_controls=False)
    sandbox._scoring_an = scoring_an

    sandbox.reset()
    wm.reset_memory()
    start_growth_window(wm)

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)
    sandbox.activate_frame()

    done = False
    start = time.time()
    skip_decay = True
    step_num = 0

    while not done:
        if time.time() - start > 300:  # 5 min hard limit
            write_step({"type": "timeout"})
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

        requested = action
        requested_token, executed, _, _ = sandbox.resolve_control(requested)
        action = sandbox.options.index(executed)
        context_nov = an.last_novelty.item()
        an.select_transition(action)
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

        # Get content options for context
        content_opts = list(sandbox.option_slots)

        fingerprint = wm.compute_activation_fingerprint()
        obs, reward, done, info = sandbox.step(requested)
        measured = feedback(wm, familiarity, fingerprint, conf_val, nov_val, rew_pred_val, reward, context_nov)
        step_num += 1

        # Check for text generation output
        text_output = ""
        if info.get("content_selected") and not info.get("empty_submit"):
            text_output = info["content_selected"]

        step_entry = {
            "type": "step",
            "step": step_num,
            **info["visit"],
            "requested": requested_token.strip("«»"),
            "control": display_name,
            "confidence": round(conf_val, 4),
            "novelty": round(nov_val, 4),
            "familiarity": round(familiarity, 4),
            "value": round(value.item(), 4),
            **measured,
            "reward_pred": round(rew_pred_val, 4),
            "reward": round(reward, 4),
            "text_output": text_output,
            "tool_status": info.get("tool_status"),
            "content_options": content_opts,
            "probs": [round(p, 3) for p in probs.tolist()[:10]],
        }
        write_step(step_entry)

        # Re-activate on new question
        if info.get("new_question"):
            new_ctx = sandbox.get_initial_context()
            wm.clear_context_activation()
            wm.activate_context(new_ctx)
            sandbox.activate_frame()
            skip_decay = True

    # Write summary
    summary = sandbox._compute_summary()
    elapsed = time.time() - start
    write_step({
        "type": "summary",
        "status": "done",
        "control_counts": summary.get("control_counts", {}),
        "page_visits": summary.get("page_visits", {}),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "game_correct": summary.get("game_correct", 0),
        "rounds_completed": summary.get("rounds_completed", 0),
        "total_steps": summary.get("total_steps", step_num),
        "elapsed_sec": round(elapsed, 1),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    run(args)
