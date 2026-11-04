#!/usr/bin/env python3
"""Diagnose D1 compute PPO collapse. Test LR, clip, and epoch variants."""

import sys, os, random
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
    generate_property_sequences, generate_true_false_sequences,
)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    data += generate_true_false_sequences(count=500, max_val=20)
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


# Compute-only env
class ComputeOnlyEnv(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_direct()


def collect_episodes(wm, an, env, batch_size=10):
    all_steps = []
    correct_count = 0
    total_count = 0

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

            if info.get("content_selected") is not None:
                total_count += 1
                if info.get("correct"):
                    correct_count += 1

            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx = info["_content_ctx"]
                c_opts = info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_action = c_logits.argmax().item()
                    c_dist = torch.distributions.Categorical(
                        F.softmax(c_logits, dim=-1))
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                step_idx = len(rews) - 1
                content_steps.append((step_idx, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))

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

    acc = correct_count / max(total_count, 1)
    return all_steps, acc


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.05,
               clip_range=0.2, n_epochs=4):
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(n_epochs):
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

            lo = 1.0 - clip_range
            hi = 1.0 + clip_range
            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, lo, hi) * adv_batch).mean()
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


def run_variant(name, wm, lr, clip_range, n_epochs, lr_decay=False, n_eps=200):
    print(f"\n--- {name} (lr={lr}, clip={clip_range}, epochs={n_epochs}, decay={lr_decay}) ---")

    random.seed(42); torch.manual_seed(42)
    an = build_an(wm)
    env = ComputeOnlyEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                          enabled_controls=["optionState", "submit"])
    env.set_tools(wm, an=an)
    optimizer = torch.optim.Adam(an.parameters(), lr=lr)

    if lr_decay:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_eps)
    else:
        scheduler = None

    accs = []
    for ep in range(n_eps):
        steps, acc = collect_episodes(wm, an, env, batch_size=10)
        ent = 0.15 if ep < 30 else (0.08 if ep < 100 else 0.04)
        ppo_update(an, steps, optimizer, entropy_coeff=ent,
                   clip_range=clip_range, n_epochs=n_epochs)
        if scheduler:
            scheduler.step()
        accs.append(acc)

        if ep % 25 == 0 or ep == n_eps - 1:
            cur_lr = optimizer.param_groups[0]['lr']
            print(f"  ep {ep+1:3d}: acc={acc:.1%}  lr={cur_lr:.6f}")

    # Stability summary
    last_50 = accs[-50:]
    print(f"  SUMMARY: mean(last 50)={sum(last_50)/len(last_50):.1%}  "
          f"min={min(last_50):.1%}  max={max(last_50):.1%}  "
          f"range={max(last_50)-min(last_50):.1%}")


def main():
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Baseline: current settings
    run_variant("Baseline", wm, lr=5e-4, clip_range=0.2, n_epochs=4)

    # Lower LR
    run_variant("LR 1e-4", wm, lr=1e-4, clip_range=0.2, n_epochs=4)

    # LR decay
    run_variant("LR 5e-4 + cosine decay", wm, lr=5e-4, clip_range=0.2, n_epochs=4, lr_decay=True)

    # Tighter clip
    run_variant("Clip 0.1", wm, lr=5e-4, clip_range=0.1, n_epochs=4)

    # Fewer PPO epochs
    run_variant("2 PPO epochs", wm, lr=5e-4, clip_range=0.2, n_epochs=2)

    # Combined: lower LR + decay + tighter clip
    run_variant("LR 2e-4 + decay + clip 0.1", wm, lr=2e-4, clip_range=0.1, n_epochs=4, lr_decay=True)

    print("\nDone.")


if __name__ == "__main__":
    main()
