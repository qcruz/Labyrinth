#!/usr/bin/env python3
"""D2-first training: fresh AN learns decompose→optionState→submit.

A/B comparison:
  A) WM has no control token data (baseline)
  B) WM observes control token workflow sequences after each episode

Tests whether feeding control workflows into the WM helps the AN
learn to use decompose productively.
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


def collect_episodes(wm, an, env, batch_size=5, observe_controls=False):
    """Collect episodes, optionally feeding control workflows into WM."""
    all_steps = []
    total_content_correct = 0
    total_content_attempts = 0
    total_intermediate_finds = 0

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []
        control_trace = []  # track control tokens chosen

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

            # Track control tokens for WM observation
            ctrl = info.get("control")
            if ctrl:
                control_trace.append(ctrl)
            decompose_chunk = info.get("decompose_chunk")
            if decompose_chunk:
                control_trace.extend(decompose_chunk)
            decompose_results = info.get("decompose_results")
            if decompose_results:
                control_trace.extend(decompose_results)

            if info.get("intermediate_found"):
                total_intermediate_finds += 1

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
                total_content_attempts += 1
                if c_action == c_correct:
                    total_content_correct += 1
                # Add outcome to trace
                selected = info.get("content_selected", "")
                correct_flag = "correct" if info.get("correct") else "wrong"
                control_trace.extend([selected, correct_flag])

        # Feed control workflow into WM if enabled
        if observe_controls and len(control_trace) >= 3:
            wm.observe_sequence(control_trace, weight_multiplier=0.5)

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

    content_acc = total_content_correct / max(total_content_attempts, 1)
    return all_steps, content_acc, total_content_attempts, total_intermediate_finds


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
            bce_loss = F.binary_cross_entropy(conf, corr_batch)
            batch_loss = ppo_loss + 0.5 * bce_loss
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def run_condition(label, wm, observe_controls=False):
    """Train d2-first with fresh AN, return accuracy history."""
    random.seed(42); torch.manual_seed(42)
    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    env = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=6,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm, an=an)

    print(f"\n{'='*60}")
    print(f"Condition {label}: observe_controls={observe_controls}")
    print(f"D2 only, fresh AN, 500 episodes")
    print(f"Controls: decompose + optionState + submit")
    print(f"{'='*60}")

    w_correct = w_attempts = w_finds = 0

    for ep in range(50):
        steps, acc, n, finds = collect_episodes(
            wm, an, env, batch_size=10, observe_controls=observe_controls)
        ppo_update(an, steps, optimizer, entropy_coeff=0.15 if ep < 25 else 0.08)

        w_correct += int(acc * n)
        w_attempts += n
        w_finds += finds

        if ep % 10 == 9:
            wacc = w_correct / max(w_attempts, 1)
            print(f"  >> Window: acc={wacc:.1%} ({w_correct}/{w_attempts}) finds={w_finds}")
            w_correct = w_attempts = w_finds = 0

        if ep % 5 == 0 or ep == 49:
            print(f"  Batch {ep+1:3d} | acc={acc:.1%} ({n}) finds={finds} | steps={len(steps)}")

    return an


def main():
    random.seed(42)
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Condition A: no control data in WM
    wm_a = copy.deepcopy(wm)
    run_condition("A (no control data)", wm_a, observe_controls=False)

    # Condition B: control workflows fed into WM
    wm_b = copy.deepcopy(wm)
    run_condition("B (control data in WM)", wm_b, observe_controls=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
