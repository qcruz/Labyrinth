"""
Observe the trained model in the sandbox environment.

Loads incremental checkpoint, runs sandbox with zero reward via ControlEnv
architecture (control tokens, WM activation-based state, buffer separation).

Runs both GREEDY (argmax) and STOCHASTIC (sampled) policies.
No seeds — observe actual behavior.

Usage:
    python3 -u scripts/observe_sandbox.py
    python3 -u scripts/observe_sandbox.py --steps 500
    python3 -u scripts/observe_sandbox.py --checkpoint checkpoints/incremental_v43_ctx_only.pt
"""

import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.environments.control_env import CTRL_DISPLAY_NAMES, ALL_CONTROL_TOKENS
from scripts.train_focused import build_wm, build_an
from scripts.sandbox_eval import feedback, start_growth_window


def load_checkpoint_for_sandbox(ckpt_path: str):
    """Load AN + WM from an incremental-style checkpoint."""
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print(f"Loading {ckpt_path}...", flush=True)
    ckpt = torch.load(ckpt_path, weights_only=False)

    # Load WM from checkpoint if available, else build fresh
    wm = None
    if "wm_state" in ckpt:
        from src.world_model.token_graph_world_model import TokenGraphWorldModel
        wm = TokenGraphWorldModel()
        wm.load_state_dict(ckpt["wm_state"])
        diag = wm.get_diagnostics()
        print(f"WM from checkpoint: {diag['total_nodes']} nodes, {diag['total_edges']} edges",
              flush=True)
    else:
        wm = build_wm()
        print(f"No WM in checkpoint — built fresh", flush=True)

    # Try loading leading WM for richer sandbox content
    leading_wm_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                    "checkpoints", "leading_wm.pt")
    if os.path.exists(leading_wm_path):
        try:
            from src.world_model.token_graph_world_model import TokenGraphWorldModel
            state = torch.load(leading_wm_path, weights_only=False, map_location="cpu")
            cfg = state["wm_config"]
            leading_wm = TokenGraphWorldModel(
                node_dim=cfg["node_dim"],
                max_window_nodes=cfg["max_window_nodes"],
            )
            leading_wm.load_state_dict(state["world_model"])
            diag = leading_wm.get_diagnostics()
            print(f"Leading WM loaded: {diag['total_nodes']} nodes, {diag['total_edges']} edges",
                  flush=True)
            wm = leading_wm  # Use leading WM for richer sandbox experience
        except Exception as e:
            print(f"Leading WM load failed ({e}), using checkpoint WM", flush=True)

    # Build AN and load weights
    an = build_an(wm)
    if "an_state" in ckpt:
        state = ckpt["an_state"]
        new_sd = an.state_dict()
        # Drop shape-mismatched keys
        for k in list(state):
            if k in new_sd and state[k].shape != new_sd[k].shape:
                del state[k]
        an.load_state_dict(state, strict=False)
        print(f"AN loaded from checkpoint", flush=True)
    else:
        print(f"No AN state in checkpoint — using random weights", flush=True)

    # Also load scoring AN if available
    scoring_an = build_an(wm)
    if "scoring_an_state" in ckpt:
        sc_state = ckpt["scoring_an_state"]
        sc_sd = scoring_an.state_dict()
        for k in list(sc_state):
            if k in sc_sd and sc_state[k].shape != sc_sd[k].shape:
                del sc_state[k]
        scoring_an.load_state_dict(sc_state, strict=False)

    epoch = ckpt.get("epoch", "?")
    print(f"Checkpoint epoch: {epoch}", flush=True)

    return wm, an, scoring_an, ckpt


def run_sandbox(wm, an, scoring_an, max_rounds=30, time_limit=120, greedy=False,
                textgen=None, verbose=False):
    """Run sandbox observation using ControlEnv architecture."""
    sandbox = SandboxEnv(max_rounds=max_rounds, textgen=textgen)
    sandbox.set_tools(wm, textgen=textgen, an=an)
    sandbox._scoring_an = scoring_an

    sandbox.reset()
    wm.reset_memory()
    done = False
    start = time.time()

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)
    sandbox.activate_frame()

    control_counts = {}
    step_log = []
    start_growth_window(wm)
    skip_decay = True

    while not done:
        if time.time() - start > time_limit:
            print(f"  (time limit {time_limit}s reached)", flush=True)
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
            if greedy:
                action = probs.argmax().item()
            else:
                action = torch.distributions.Categorical(probs).sample().item()

        requested = action
        requested_token, executed, _, _ = sandbox.resolve_control(requested)
        action = sandbox.options.index(executed)
        context_nov = an.last_novelty.item()
        an.select_transition(action)
        # Get reward head prediction for the chosen action
        rew_pred = getattr(an, 'last_reward_pred', None)
        if rew_pred is not None and rew_pred.dim() > 0:
            rew_pred_val = rew_pred[action].item()
        else:
            rew_pred_val = rew_pred.item() if rew_pred is not None else 0.0

        # Get confidence
        conf = getattr(an, 'last_confidence', None)
        conf_val = conf.mean().item() if conf is not None and conf.dim() > 0 else (
            conf.item() if conf is not None else 0.5)

        chosen_option = sandbox.options[action] if action < len(sandbox.options) else "?"
        display_name = CTRL_DISPLAY_NAMES.get(chosen_option, chosen_option)
        control_counts[display_name] = control_counts.get(display_name, 0) + 1

        familiarity = wm.compute_familiarity()
        fingerprint = wm.compute_activation_fingerprint()
        nov_val = an.last_novelty.item()
        obs, reward, done, info = sandbox.step(requested)
        measured = feedback(wm, familiarity, fingerprint, conf_val, nov_val, rew_pred_val, reward, context_nov)

        step_entry = {
            "step": sandbox.step_count,
            **info["visit"],
            "requested": requested_token.strip("«»"),
            "text_output": "" if info.get("empty_submit") else info.get("content_selected", ""),
            "tool_status": info.get("tool_status"),
            "control": display_name,
            **measured,
            "reward": reward, "novelty": nov_val,
            "confidence": round(conf_val, 3),
            "reward_pred": round(rew_pred_val, 3),
            "value": round(value.item(), 3),
        }
        step_log.append(step_entry)

        if verbose and sandbox.step_count <= 50:
            print(f"  [{sandbox.step_count:3d}] {step_entry['page']:<10} "
                  f"{display_name:<15} conf={conf_val:.2f} "
                  f"rew_pred={rew_pred_val:+.2f} val={value.item():+.2f}",
                  flush=True)

        # Re-activate on new question (round advance)
        if info.get("new_question"):
            new_ctx = sandbox.get_initial_context()
            wm.clear_context_activation()
            wm.activate_context(new_ctx)
            sandbox.activate_frame()
            skip_decay = True

    summary = info.get("summary", {})
    elapsed = time.time() - start

    return {
        "control_counts": control_counts,
        "page_visits": summary.get("page_visits", {}),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "game_correct": summary.get("game_correct", 0),
        "rounds_completed": summary.get("rounds_completed", 0),
        "total_steps": summary.get("total_steps", len(step_log)),
        "elapsed_sec": round(elapsed, 1),
        "step_log": step_log,
        "action_log": info.get("action_log", []),
    }


def print_results(sb, label):
    print(f"\n{'═' * 60}")
    print(f"  SANDBOX — {label}")
    print(f"{'═' * 60}")
    print(f"  Rounds completed: {sb['rounds_completed']}")
    print(f"  Total steps:      {sb['total_steps']}")
    print(f"  Absorptions:      {sb['absorptions']}")
    print(f"  Game attempts:    {sb['game_attempts']}")
    if sb['game_attempts'] > 0:
        print(f"  Game correct:     {sb['game_correct']}/{sb['game_attempts']}")
    print(f"  Time:             {sb['elapsed_sec']}s")

    # Page activity
    pv = sb.get("page_visits", {})
    total = max(sum(pv.values()), 1)
    print(f"\n  Page activity:")
    for page, count in pv.items():
        pct = count / total * 100
        bar = "#" * int(pct / 2)
        print(f"    {page:<12} {pct:>5.1f}% ({count:>3}) {bar}")

    # Control token usage
    cc = sb.get("control_counts", {})
    if cc:
        print(f"\n  Control usage:")
        for ctrl, count in sorted(cc.items(), key=lambda x: -x[1]):
            pct = count / total * 100
            print(f"    {ctrl:<20} {count:>4} ({pct:>5.1f}%)")

    print(f"{'═' * 60}")


def main(args):
    # Find checkpoint — try explicit, then incremental, then leading_model
    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        # Try common incremental paths
        candidates = [
            "checkpoints/incremental_v43_ctx_only.pt",
            "checkpoints/leading_model.pt",
        ]
        for c in candidates:
            if os.path.exists(c):
                ckpt_path = c
                break
        else:
            print(f"No checkpoint found. Tried: {ckpt_path}, {', '.join(candidates)}")
            sys.exit(1)

    wm, an, scoring_an, ckpt = load_checkpoint_for_sandbox(ckpt_path)

    # Try loading TextGen
    textgen = None
    if "textgen_state" in ckpt:
        try:
            from src.tools.text_gen import TextGenTool
            tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
            tg.load_state_dict(ckpt["textgen_state"])
            if tg._trained:
                textgen = tg
                print(f"TextGen loaded from checkpoint", flush=True)
        except Exception as e:
            print(f"TextGen load failed: {e}", flush=True)

    max_rounds = args.steps  # In the new architecture, --steps means rounds

    # Run GREEDY observation
    print(f"\nGreedy sandbox ({max_rounds} rounds)...", flush=True)
    sb_greedy = run_sandbox(wm, an, scoring_an, max_rounds=max_rounds,
                            time_limit=args.time_limit, greedy=True,
                            textgen=textgen, verbose=args.verbose)
    print_results(sb_greedy, "GREEDY (argmax)")

    # Run STOCHASTIC observation
    print(f"\nStochastic sandbox ({max_rounds} rounds)...", flush=True)
    sb_stoch = run_sandbox(wm, an, scoring_an, max_rounds=max_rounds,
                           time_limit=args.time_limit, greedy=False,
                           textgen=textgen, verbose=args.verbose)
    print_results(sb_stoch, "STOCHASTIC (sampled)")

    # Convergence check — compare control token distributions
    print(f"\n{'─' * 60}")
    print(f"  CONVERGENCE CHECK")
    print(f"{'─' * 60}")

    all_ctrls = set(sb_greedy["control_counts"]) | set(sb_stoch["control_counts"])
    g_total = max(sum(sb_greedy["control_counts"].values()), 1)
    s_total = max(sum(sb_stoch["control_counts"].values()), 1)

    total_delta = 0.0
    for ctrl in sorted(all_ctrls):
        g_pct = sb_greedy["control_counts"].get(ctrl, 0) / g_total * 100
        s_pct = sb_stoch["control_counts"].get(ctrl, 0) / s_total * 100
        delta = abs(g_pct - s_pct)
        total_delta += delta
        marker = "  ✓" if delta < 5.0 else ""
        print(f"    {ctrl:<20} greedy={g_pct:>5.1f}%  stoch={s_pct:>5.1f}%  Δ={delta:>5.1f}%{marker}")

    print(f"    {'Total Δ':<20} {total_delta:.1f}%")
    if total_delta < 20:
        print(f"    Policies are CONVERGING")
    else:
        print(f"    Policies are DIVERGENT — stochastic differs from greedy")
    print(f"{'─' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/incremental_v43_ctx_only.pt")
    parser.add_argument("--steps", type=int, default=20,
                        help="Number of rounds (page themes) to cycle through")
    parser.add_argument("--time_limit", type=int, default=120)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print step-by-step control choices")
    args = parser.parse_args()
    main(args)
