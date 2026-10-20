"""
Test three approaches to fix the control token learning blocker.

Variant 1: Learned control embeddings — unique fixed signal per control token
Variant 3: Forced curriculum — first N eps use scripted retrieve→optionState
Variant 4: Compound optionState — skip control step, start in content mode

Tests on FactsQA at Full WM (340 nodes) — the known failure case.
"""

import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.control_env import ALL_CONTROL_TOKENS, CTRL_RETRIEVE, CTRL_OPTION_STATE
from src.environments.room_navigation import ROOMS


def log(msg):
    print(msg, flush=True)


def build_full_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["sandbox", "home", "welcome", "choose"],
        ["solve", "x", "=", "equation", "answer"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])
    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


# ── Control token embedding map ──
# Each control token gets a unique 12-channel signature
CONTROL_EMBEDDINGS = {
    "retrieve":    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "optionState": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "generate":    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "review":      [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "submit":      [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "absorb":      [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "skip":        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}


def inject_control_embeddings(opt_t, options):
    """Replace zero signal with unique control embeddings."""
    for i, opt in enumerate(options):
        if opt in CONTROL_EMBEDDINGS:
            opt_t[i] = torch.tensor(CONTROL_EMBEDDINGS[opt], dtype=torch.float32)
    return opt_t


def get_state(wm, env, use_control_embeddings=False):
    """Get (ctx_t, opt_t) with optional control embeddings and context zeroing."""
    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)
    ctx_t, opt_t = wm.get_compact_state_structured(
        env.get_option_tokens(), context_tokens=env.get_context_tokens())
    if use_control_embeddings and not env._in_option_state:
        opt_t = inject_control_embeddings(opt_t, env.options)
    return ctx_t, opt_t


def ppo_update_single(an, ctxs, opts_list, actions, lps, advs, rets, corrects):
    """Single-episode PPO update."""
    if not actions:
        return
    by_width = {}
    for t in range(len(actions)):
        n = opts_list[t].shape[0]
        by_width.setdefault(n, []).append(t)

    all_advs = torch.tensor(advs)
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    optimizer = getattr(an, '_optimizer', None)
    if optimizer is None:
        return

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0
        for width, indices in by_width.items():
            ctx_b = torch.stack([ctxs[i] for i in indices])
            opt_b = torch.stack([opts_list[i] for i in indices])
            act_b = torch.tensor([actions[i] for i in indices], dtype=torch.long)
            olp_b = torch.tensor([lps[i] for i in indices])
            adv_b = (torch.tensor([advs[i] for i in indices]) - adv_mean) / adv_std
            ret_b = torch.tensor([rets[i] for i in indices])
            corr_b = torch.tensor([corrects[i] for i in indices])

            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            d = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = d.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)

            ppo = (-torch.min(ratio * adv_b,
                              torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                   + 0.5 * F.smooth_l1_loss(v, ret_b)
                   - 0.05 * d.entropy().mean())
            bce = F.binary_cross_entropy(conf, corr_b)
            batch_loss = ppo + 0.5 * bce

            total_loss = total_loss + batch_loss * len(indices)
            total_steps += len(indices)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad()
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def train_and_eval(wm, an, env, train_eps=100, eval_eps=20,
                   use_control_embeddings=False,
                   forced_curriculum_eps=0,
                   compound_option_state=False,
                   auto_retrieve=False):
    """Train and eval with variant options."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    an._optimizer = optimizer

    for ep in range(train_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        forced = (ep < forced_curriculum_eps)

        while not done:
            # Variant 4: compound — skip control step, auto-enter optionState
            if compound_option_state and not env._in_option_state:
                # Auto-retrieve first if enabled
                if auto_retrieve and not env._has_retrieved:
                    for i, opt in enumerate(env.options):
                        if opt == CTRL_RETRIEVE:
                            obs, r, done, info = env.step(i)
                            if done:
                                break
                    if done:
                        break
                # Force optionState immediately
                idx = None
                for i, opt in enumerate(env.options):
                    if opt == CTRL_OPTION_STATE:
                        idx = i
                        break
                if idx is not None:
                    obs, r, done, info = env.step(idx)
                    continue  # skip to content step

            ctx_t, opt_t = get_state(wm, env,
                                     use_control_embeddings=use_control_embeddings)

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))

                if forced and not env._in_option_state:
                    # Variant 3: scripted workflow
                    if not env._has_retrieved:
                        # Pick retrieve
                        for i, opt in enumerate(env.options):
                            if opt == CTRL_RETRIEVE:
                                action = torch.tensor(i)
                                break
                        else:
                            action = dist.sample()
                    else:
                        # Pick optionState
                        for i, opt in enumerate(env.options):
                            if opt == CTRL_OPTION_STATE:
                                action = torch.tensor(i)
                                break
                        else:
                            action = dist.sample()
                else:
                    action = dist.sample()

            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone())
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)

        if not rews:
            continue

        # GAE
        gae, nv = 0.0, 0.0
        advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae)
            rets.insert(0, gae + vals[t])
            nv = vals[t]

        ppo_update_single(an, ctxs, opts_list, actions, lps, advs, rets, corrects)

    # ── Eval (greedy) ──
    correct_count = 0
    total_count = 0
    total_reward = 0.0
    total_steps = 0
    control_usage = {}

    for ep in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False

        while not done:
            if compound_option_state and not env._in_option_state:
                # Auto-retrieve first if enabled
                if auto_retrieve and not env._has_retrieved:
                    for i, opt in enumerate(env.options):
                        if opt == CTRL_RETRIEVE:
                            obs, r, done, info = env.step(i)
                            total_reward += r
                            total_steps += 1
                            break
                    if done:
                        if info.get("accuracy") is not None:
                            correct_count += int(info["accuracy"] * max(info.get("total_count", 1), 1))
                            total_count += max(info.get("total_count", 1), 1)
                        break
                for i, opt in enumerate(env.options):
                    if opt == CTRL_OPTION_STATE:
                        obs, r, done, info = env.step(i)
                        break
                if done or env._in_option_state:
                    total_reward += r
                    total_steps += 1
                    if done:
                        if info.get("accuracy") is not None:
                            correct_count += int(info["accuracy"] * max(info.get("total_count", 1), 1))
                            total_count += max(info.get("total_count", 1), 1)
                    continue

            ctx_t, opt_t = get_state(wm, env,
                                     use_control_embeddings=use_control_embeddings)
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()

            opts = env.options
            if action < len(opts):
                chosen = opts[action]
                if chosen in ALL_CONTROL_TOKENS:
                    control_usage[chosen] = control_usage.get(chosen, 0) + 1

            obs, reward, done, info = env.step(action)
            total_reward += reward
            total_steps += 1

            if done:
                if info.get("accuracy") is not None:
                    correct_count += int(info["accuracy"] * max(info.get("total_count", 1), 1))
                    total_count += max(info.get("total_count", 1), 1)

    accuracy = correct_count / max(total_count, 1)
    return {
        "accuracy": round(accuracy * 100, 1),
        "avg_reward": round(total_reward / max(eval_eps, 1), 2),
        "avg_steps": round(total_steps / max(eval_eps, 1), 1),
        "control_usage": control_usage,
    }


def main():
    log("=" * 60)
    log("  CONTROL TOKEN FIX COMPARISON")
    log("  FactsQA @ Full WM (340 nodes)")
    log("  3 seeds × 5 variants × 100 train eps × 20 eval eps")
    log("=" * 60)

    variants = [
        ("Baseline",        dict()),
        ("V1: Ctrl Embeds", dict(use_control_embeddings=True)),
        ("V3: Curriculum",  dict(forced_curriculum_eps=30)),
        ("V4: Compound",    dict(compound_option_state=True)),
        ("V4+: Cmpd+Retr",  dict(compound_option_state=True,
                                  auto_retrieve=True)),
    ]

    seeds = [42, 123, 999]

    for vname, vkwargs in variants:
        accs = []
        ctrl_counts = {}
        t0 = time.time()

        for seed in seeds:
            random.seed(seed)
            torch.manual_seed(seed)
            wm = build_full_wm()
            an = build_an(wm)
            env = FactsQAEnv(difficulty=3)
            env.set_tools(wm, an=an)

            result = train_and_eval(wm, an, env, train_eps=100, eval_eps=20,
                                    **vkwargs)
            accs.append(result["accuracy"])
            for k, v in result["control_usage"].items():
                ctrl_counts[k] = ctrl_counts.get(k, 0) + v

        elapsed = time.time() - t0
        avg_acc = sum(accs) / len(accs)
        ctrl_str = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts.items()))
        log(f"\n  {vname}:")
        log(f"    Accuracy: {accs}  avg={avg_acc:.1f}%")
        log(f"    Controls: {ctrl_str}")
        log(f"    Time: {elapsed:.1f}s")

    log(f"\n{'=' * 60}")
    log("  DONE")
    log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
