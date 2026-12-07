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
from scripts.train_focused import build_wm, build_an


def load_checkpoint():
    """Load AN + WM from checkpoint."""
    candidates = [
        os.path.join(ROOT, "checkpoints", "incremental_v44_rewhead.pt"),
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

    # Load WM
    wm = None
    if "wm_state" in ckpt:
        from src.world_model.token_graph_world_model import TokenGraphWorldModel
        wm = TokenGraphWorldModel()
        wm.load_state_dict(ckpt["wm_state"])
    else:
        wm = build_wm()

    # Try leading WM
    leading_path = os.path.join(ROOT, "checkpoints", "leading_wm.pt")
    if os.path.exists(leading_path):
        try:
            from src.world_model.token_graph_world_model import TokenGraphWorldModel
            state = torch.load(leading_path, weights_only=False, map_location="cpu")
            cfg = state["wm_config"]
            leading_wm = TokenGraphWorldModel(
                node_dim=cfg["node_dim"],
                max_window_nodes=cfg["max_window_nodes"],
            )
            leading_wm.load_state_dict(state["world_model"])
            wm = leading_wm
        except Exception:
            pass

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

    return wm, an, scoring_an, textgen, ckpt.get("epoch", "?")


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
    sandbox.set_tools(wm, textgen=textgen, an=an)
    sandbox._scoring_an = scoring_an

    sandbox.reset()
    wm.reset_memory()

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)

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
        content_opts = list(sandbox._content_options) if sandbox._content_options else []

        obs, reward, done, info = sandbox.step(action)
        step_num += 1

        # Check for text generation output
        text_output = ""
        if info.get("generated_text"):
            text_output = " ".join(info["generated_text"])
        elif info.get("content_selected"):
            text_output = info["content_selected"]

        step_entry = {
            "type": "step",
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
            "content_options": content_opts[:5],
            "probs": [round(p, 3) for p in probs.tolist()[:10]],
        }
        write_step(step_entry)

        # Re-activate on new question
        if info.get("new_question"):
            new_ctx = sandbox.get_initial_context()
            wm.clear_context_activation()
            wm.activate_context(new_ctx)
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
