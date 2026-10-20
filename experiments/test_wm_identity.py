"""
Validate WM identity for control tokens — the AN learns workflow
orchestration through natural WM signal, no zeroing or compound mode.

Tests:
  1. FactsQA (MC) — does the AN learn optionState without compound mode?
  2. FactsQA with retrieve bonus — does the AN learn to retrieve when it helps?

3 seeds × 100 train × 20 eval per test.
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
from src.environments.control_env import ALL_CONTROL_TOKENS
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


def train_and_eval(wm, an, env, train_eps=100, eval_eps=20):
    """Standard train+eval loop."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    an._optimizer = optimizer

    for ep in range(train_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []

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

        # PPO update
        by_width = {}
        for t in range(len(actions)):
            n = opts_list[t].shape[0]
            by_width.setdefault(n, []).append(t)
        all_advs = torch.tensor(advs)
        adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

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

    # ── Eval ──
    correct_count = total_count = 0
    total_reward = 0.0
    total_steps = 0
    control_usage = {}

    for ep in range(eval_eps):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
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
            if done and info.get("accuracy") is not None:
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
    log("  WM IDENTITY VALIDATION")
    log("  3 seeds × 100 train × 20 eval")
    log("=" * 60)

    seeds = [42, 123, 999]

    # Test 1: FactsQA MC — no compound mode, AN learns control tokens
    log("\n  TEST 1: FactsQA (MC, no compound mode)")
    log("  Can the AN learn retrieve→optionState→content?")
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
        result = train_and_eval(wm, an, env)
        accs.append(result["accuracy"])
        for k, v in result["control_usage"].items():
            ctrl_counts[k] = ctrl_counts.get(k, 0) + v
    elapsed = time.time() - t0
    ctrl_str = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts.items()))
    log(f"    Accuracy: {accs}  avg={sum(accs)/len(accs):.1f}%")
    log(f"    Controls: {ctrl_str}")
    log(f"    Time: {elapsed:.1f}s")

    # Test 2: FactsQA difficulty 1 (simpler, to see if retrieve helps)
    log("\n  TEST 2: FactsQA d1 (simpler questions)")
    log("  Does retrieve usage emerge naturally?")
    accs2 = []
    ctrl_counts2 = {}
    t0 = time.time()
    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        wm = build_full_wm()
        an = build_an(wm)
        env = FactsQAEnv(difficulty=1)
        env.set_tools(wm, an=an)
        result = train_and_eval(wm, an, env)
        accs2.append(result["accuracy"])
        for k, v in result["control_usage"].items():
            ctrl_counts2[k] = ctrl_counts2.get(k, 0) + v
    elapsed = time.time() - t0
    ctrl_str2 = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts2.items()))
    log(f"    Accuracy: {accs2}  avg={sum(accs2)/len(accs2):.1f}%")
    log(f"    Controls: {ctrl_str2}")
    log(f"    Time: {elapsed:.1f}s")

    # Test 3: Category (different MC domain)
    log("\n  TEST 3: Category Membership (MC, different domain)")
    from src.environments.category_membership import CategoryMembershipEnv
    accs3 = []
    ctrl_counts3 = {}
    t0 = time.time()
    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        wm = build_full_wm()
        an = build_an(wm)
        env = CategoryMembershipEnv()
        env.set_tools(wm, an=an)
        result = train_and_eval(wm, an, env)
        accs3.append(result["accuracy"])
        for k, v in result["control_usage"].items():
            ctrl_counts3[k] = ctrl_counts3.get(k, 0) + v
    elapsed = time.time() - t0
    ctrl_str3 = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts3.items()))
    log(f"    Accuracy: {accs3}  avg={sum(accs3)/len(accs3):.1f}%")
    log(f"    Controls: {ctrl_str3}")
    log(f"    Time: {elapsed:.1f}s")

    # Test 4: TokenMath (numeric domain, WM signal different)
    log("\n  TEST 4: TokenMath (numeric MC domain)")
    from src.environments.token_math import TokenMathEnv
    accs4 = []
    ctrl_counts4 = {}
    t0 = time.time()
    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        wm = build_full_wm()
        an = build_an(wm)
        env = TokenMathEnv()
        env.set_tools(wm, an=an)
        result = train_and_eval(wm, an, env)
        accs4.append(result["accuracy"])
        for k, v in result["control_usage"].items():
            ctrl_counts4[k] = ctrl_counts4.get(k, 0) + v
    elapsed = time.time() - t0
    ctrl_str4 = "  ".join(f"{k}:{v}" for k, v in sorted(ctrl_counts4.items()))
    log(f"    Accuracy: {accs4}  avg={sum(accs4)/len(accs4):.1f}%")
    log(f"    Controls: {ctrl_str4}")
    log(f"    Time: {elapsed:.1f}s")

    log(f"\n{'=' * 60}")
    log("  DONE")
    log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
