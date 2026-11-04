#!/usr/bin/env python3
"""Training test: interleaved d1+d2 with combinatorial decompose.

Phase 1: D1 only (optionState+submit) — build signal reading
Phase 2: Interleaved D1+D2 — maintain d1 while learning d2
Phase 3: Evaluate both

Interleaved prevents catastrophic forgetting of d1 signal reading.
"""

import sys, os, random, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences,
)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def collect_episodes(wm, an, env, batch_size=10):
    all_steps = []
    total_correct = 0
    total_attempts = 0
    total_decompose = 0

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []

        env.reset(); wm.reset_memory(); done = False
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

            if info.get("control") == "decompose":
                total_decompose += 1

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
                total_attempts += 1
                if c_action == c_correct:
                    total_correct += 1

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

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, total_attempts, total_decompose


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.05):
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0
        for width, steps in by_width.items():
            ctx_batch = torch.stack([s[0] for s in steps])
            opt_batch = torch.stack([s[1] for s in steps])
            act_batch = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_batch = torch.tensor([s[3] for s in steps])
            adv_batch = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_batch = torch.tensor([s[5] for s in steps])
            corr_batch = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_batch, opt_batch))
            conf = an.last_confidence
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_batch)
            ratio = torch.exp(nlp - olp_batch)

            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_batch)
                        - entropy_coeff * dist.entropy().mean())
            mean_conf = conf.mean(dim=-1) if conf.dim() > 1 else conf
            bce_loss = F.binary_cross_entropy(mean_conf, corr_batch)
            batch_loss = ppo_loss + 0.5 * bce_loss
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def evaluate(wm, an, difficulty, controls, n_episodes=30, label=""):
    env = EquivalenceProofEnv(difficulty=difficulty, max_rounds=20,
                               max_steps_per_round=8, enabled_controls=controls)
    env.set_tools(wm, an=an)

    total_correct = 0
    total_attempts = 0
    total_decompose = 0

    for _ in range(n_episodes):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            obs, reward, done, info = env.step(action.item())
            if info.get("control") == "decompose":
                total_decompose += 1
            if info.get("correct") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

    acc = total_correct / max(total_attempts, 1)
    dec_rate = total_decompose / max(total_attempts, 1)
    print(f"  {label}: {total_correct}/{total_attempts} = {acc:.1%}  "
          f"(decompose/round: {dec_rate:.2f})")
    return acc


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    env_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                  enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    env_d2 = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=8,
                                  enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # ── Phase 1: D1 only ──
    print("\n=== Phase 1: D1 Training (25 eps) ===")
    for ep in range(25):
        steps, acc, n, _ = collect_episodes(wm, an, env_d1, batch_size=10)
        ent = 0.15 if ep < 12 else 0.08
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        if ep % 5 == 0 or ep == 24:
            print(f"  D1 ep {ep+1:3d} | acc={acc:.1%} ({n})")

    print("\nPost-D1 eval:")
    evaluate(wm, an, 1, ["optionState", "submit"], label="D1")
    evaluate(wm, an, 2, ["optionState", "submit"], label="D2 (no decompose)")
    evaluate(wm, an, 2, ["decompose", "optionState", "submit"], label="D2 (w/ decompose)")

    # ── Phase 2: Interleaved D1+D2 ──
    print("\n=== Phase 2: Interleaved D1+D2 (50 eps) ===")
    for ep in range(50):
        # Collect from both envs
        steps_d1, acc_d1, n_d1, _ = collect_episodes(wm, an, env_d1, batch_size=5)
        steps_d2, acc_d2, n_d2, decomps = collect_episodes(wm, an, env_d2, batch_size=5)

        # Combine and train
        all_steps = steps_d1 + steps_d2
        ent = 0.12 if ep < 25 else 0.06
        ppo_update(an, all_steps, optimizer, entropy_coeff=ent)

        if ep % 5 == 0 or ep == 49:
            dec_rate = decomps / max(n_d2, 1)
            print(f"  Ep {ep+1:3d} | d1={acc_d1:.1%}({n_d1}) d2={acc_d2:.1%}({n_d2}) "
                  f"| decompose/round={dec_rate:.2f}")

    # ── Phase 3: Final eval ──
    print("\n=== Phase 3: Final Evaluation ===")
    evaluate(wm, an, 1, ["optionState", "submit"], label="D1")
    evaluate(wm, an, 2, ["optionState", "submit"], label="D2 (no decompose)")
    evaluate(wm, an, 2, ["decompose", "optionState", "submit"], label="D2 (w/ decompose)")

    print("\nDone.")


if __name__ == "__main__":
    main()
