#!/usr/bin/env python3
"""Test different per-step penalty levels on focused domains.

Measures steps/episode, accuracy, and wall time for each penalty variant.
Uses the current checkpoint AN weights — no training, just evaluation
to see how behavior changes with different penalties.

Then does a short 3-epoch training run per variant to see learning signal.
"""

import sys, os, time, random, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import build_wm, build_an, ppo_update
from src.environments.token_math import TokenMathEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.general_train import GeneralTrainEnv
from src.tools.text_gen import TextGenTool
from collections import Counter
import copy

CKPT = "checkpoints/incremental_v18.pt"
ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review",
                    "evaluate", "absorb", "retrieve", "generate"}
PENALTIES = [0.02, 0.05, 0.10, 0.15]
EVAL_EPISODES = 2
TRAIN_EPOCHS = 3
TRAIN_BATCH = 3

DOMAINS = [
    ("TokenMath_lv1", TokenMathEnv, 1),
    ("AdvMath_lv1", AdvancedMathEnv, 1),
    ("SignalRec_lv2", SignalRecognitionEnv, 2),
    ("GenTrain_lv1", GeneralTrainEnv, 1),
]

# Override max_rounds for speed — we care about steps/round behavior, not volume
MAX_ROUNDS_OVERRIDE = 10


def collect_episodes_with_penalty(wm, an, env, batch_size, step_penalty):
    """Collect episodes, overriding the step penalty."""
    all_steps = []
    total_steps_count = 0
    total_correct = 0
    total_rounds = 0
    control_counts = Counter()

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, nov_targets = \
            [], [], [], [], [], [], [], []
        content_steps = []
        env.reset(); wm.reset_memory(); done = False
        ep_steps = 0
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            nov_targets.append(None)
            obs, reward, done, info = env.step(action.item())

            # Override the step penalty
            if not done:
                # Remove old penalty, apply new one
                reward = reward + 0.02 - step_penalty  # undo old -0.02, apply new

            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)
            ep_steps += 1

            # Track controls
            if action.item() < len(env.options):
                control_counts[env.options[action.item()]] += 1

            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx = info["_content_ctx"]
                c_opts = info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_dist = torch.distributions.Categorical(
                        F.softmax(c_logits, dim=-1))
                    c_action = c_logits.argmax().item()
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                step_idx = len(rews) - 1
                content_steps.append((step_idx, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))

        total_steps_count += ep_steps
        if hasattr(env, 'correct_count'):
            total_correct += env.correct_count
            total_rounds += env.total_count

        if not rews:
            continue

        for insert_idx, c_ctx, c_opts, c_action, c_lp, c_val, c_correct_idx in reversed(content_steps):
            c_reward = rews[insert_idx]
            c_correct_flag = 1.0 if c_action == c_correct_idx else 0.0
            pos = insert_idx + 1
            ctxs.insert(pos, c_ctx)
            opts_list.insert(pos, c_opts)
            actions.insert(pos, c_action)
            lps.insert(pos, c_lp)
            vals.insert(pos, c_val)
            rews.insert(pos, c_reward)
            corrects.insert(pos, c_correct_flag)
            nov_targets.insert(pos, None)

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t], lps[t],
                              advs[t], rets[t], corrects[t], nov_targets[t]))

    acc = total_correct / max(total_rounds, 1)
    avg_steps = total_steps_count / max(batch_size, 1)
    return all_steps, acc, avg_steps, control_counts


def main():
    print("Loading checkpoint...")
    wm = build_wm()
    an = build_an(wm)
    cp = torch.load(CKPT, weights_only=False)
    if "wm_state" in cp:
        wm.load_state_dict(cp["wm_state"])
    an.load_state_dict(cp["an_state"])
    textgen = TextGenTool(wm)
    print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges")

    # Save base AN state for resetting between variants
    base_an_state = copy.deepcopy(an.state_dict())
    base_opt_state = None

    for penalty in PENALTIES:
        print(f"\n{'='*60}")
        print(f"PENALTY = -{penalty:.2f} per step")
        print(f"{'='*60}")

        # Reset AN to base state
        an.load_state_dict(copy.deepcopy(base_an_state))
        optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
        cw_optimizer = torch.optim.Adam(
            an.scoring_head.parameters(), lr=0.01) if hasattr(an, 'scoring_head') else None

        # Build envs
        envs = []
        for name, cls, diff in DOMAINS:
            env = cls(difficulty=diff, max_rounds=MAX_ROUNDS_OVERRIDE)
            env.set_tools(wm, an=an, textgen=textgen)
            env._enabled_controls = set(ENABLED_CONTROLS)
            envs.append((name, env))

        # Phase 1: Eval (no training) — see immediate behavioral effect
        print(f"\n  --- Eval (no training, {EVAL_EPISODES} eps) ---")
        for name, env in envs:
            t0 = time.time()
            _, acc, avg_steps, ctrls = collect_episodes_with_penalty(
                wm, an, env, EVAL_EPISODES, penalty)
            dt = time.time() - t0
            ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ctrls.items())
                                if v > 0)
            print(f"  {name:15s}: acc={acc:.0%}  steps/ep={avg_steps:.0f}  "
                  f"time={dt:.0f}s  | {ctrl_str}", flush=True)

        # Phase 2: Train 3 epochs — see if learning signal changes
        print(f"\n  --- Train ({TRAIN_EPOCHS} epochs × {len(envs)} domains) ---")
        for ep in range(TRAIN_EPOCHS):
            ep_results = []
            ep_steps_total = 0
            t0 = time.time()
            for name, env in envs:
                steps, acc, avg_steps, ctrls = collect_episodes_with_penalty(
                    wm, an, env, TRAIN_BATCH, penalty)
                sub_samples = [(s[0], s[1], s[2]) for s in steps
                               if s[1] is not None and s[1].shape[0] <= 10]
                ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                           submit_samples=sub_samples[:50],
                           cw_optimizer=cw_optimizer)
                ep_results.append(f"{name.split('_')[0]}={acc:.0%}({avg_steps:.0f}st)")
                ep_steps_total += avg_steps * TRAIN_BATCH
            dt = time.time() - t0
            print(f"  ep {ep+1}: {' '.join(ep_results)}  [{dt:.0f}s]", flush=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
