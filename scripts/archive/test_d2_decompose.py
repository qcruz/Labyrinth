#!/usr/bin/env python3
"""Test D2 decompose workflow: pre-train D1 (stable), then train D2.

Phase 1: D1 compute-only with cosine LR decay (100 eps) — establish baseline
Phase 2: D2 one-hop with decompose enabled (200 eps) — test decompose learning
Phase 3: Re-eval D1 to check for forgetting
"""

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


class ComputeOnlyEnv(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_direct()


class OneHopOnlyEnv(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_one_hop()


def collect_episodes(wm, an, env, batch_size=10):
    all_steps = []
    stats = {"total": 0, "correct": 0, "decompose_calls": 0,
             "intermediate_found": 0}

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
                stats["total"] += 1
                if info.get("correct"):
                    stats["correct"] += 1

            if info.get("decompose_results") is not None:
                stats["decompose_calls"] += 1
            if info.get("intermediate_found"):
                stats["intermediate_found"] += 1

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

    acc = stats["correct"] / max(stats["total"], 1)
    return all_steps, acc, stats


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


def run_phase(name, wm, an, env, optimizer, scheduler, n_eps, report_every=25):
    print(f"\n{'='*60}")
    print(f"  {name} ({n_eps} eps)")
    print(f"{'='*60}")

    accs = []
    for ep in range(n_eps):
        steps, acc, stats = collect_episodes(wm, an, env, batch_size=10)
        ent = 0.15 if ep < 30 else (0.08 if ep < 100 else 0.04)
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        scheduler.step()
        accs.append(acc)

        if ep % report_every == 0 or ep == n_eps - 1:
            lr = optimizer.param_groups[0]['lr']
            extra = ""
            if stats["decompose_calls"] > 0:
                extra = (f" decompose={stats['decompose_calls']} "
                         f"intermed={stats['intermediate_found']}")
            print(f"  ep {ep+1:3d}: acc={acc:.1%} lr={lr:.6f}{extra}")

    last_50 = accs[-min(50, len(accs)):]
    print(f"  SUMMARY: mean={sum(last_50)/len(last_50):.1%} "
          f"min={min(last_50):.1%} max={max(last_50):.1%} "
          f"range={max(last_50)-min(last_50):.1%}")
    return accs


def eval_phase(name, wm, an, env, n_eps=20):
    print(f"\n  Eval: {name} ({n_eps} eps, no training)")
    all_acc = []
    all_stats = {"total": 0, "correct": 0, "decompose_calls": 0,
                 "intermediate_found": 0}
    for _ in range(n_eps):
        _, acc, stats = collect_episodes(wm, an, env, batch_size=10)
        all_acc.append(acc)
        for k in all_stats:
            all_stats[k] += stats[k]

    mean_acc = sum(all_acc) / len(all_acc)
    overall_acc = all_stats["correct"] / max(all_stats["total"], 1)
    extra = ""
    if all_stats["decompose_calls"] > 0:
        extra = (f" decompose={all_stats['decompose_calls']} "
                 f"intermed={all_stats['intermediate_found']}")
    print(f"  {name}: acc={overall_acc:.1%} (mean_ep={mean_acc:.1%}){extra}")
    return overall_acc


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)

    # D1 env: compute only, optionState + submit
    env_d1 = ComputeOnlyEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                              enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    # D2 env: one-hop only, decompose + optionState + submit
    env_d2 = OneHopOnlyEnv(difficulty=2, max_rounds=20, max_steps_per_round=8,
                             enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # Total training: 100 (D1) + 200 (D2) = 300 eps
    total_eps = 300
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_eps, eta_min=1e-5)

    # Phase 1: Stabilize D1
    d1_accs = run_phase("Phase 1: D1 Compute (stabilize)", wm, an, env_d1,
                         optimizer, scheduler, n_eps=100)

    # Eval D1 before D2 training
    d1_pre = eval_phase("D1 pre-D2", wm, an, env_d1)

    # Eval D2 zero-shot (before any D2 training)
    d2_zero = eval_phase("D2 zero-shot", wm, an, env_d2)

    # Phase 2: Train D2 with decompose
    d2_accs = run_phase("Phase 2: D2 One-Hop (decompose)", wm, an, env_d2,
                         optimizer, scheduler, n_eps=200)

    # Phase 3: Re-eval both
    print(f"\n{'='*60}")
    print(f"  Phase 3: Final Evaluation")
    print(f"{'='*60}")
    d1_post = eval_phase("D1 post-D2", wm, an, env_d1)
    d2_final = eval_phase("D2 final", wm, an, env_d2)

    print(f"\n{'='*60}")
    print(f"  Results Summary")
    print(f"{'='*60}")
    print(f"  D1 pre-D2:    {d1_pre:.1%}")
    print(f"  D1 post-D2:   {d1_post:.1%}  (forgetting: {d1_pre - d1_post:+.1%})")
    print(f"  D2 zero-shot: {d2_zero:.1%}")
    print(f"  D2 final:     {d2_final:.1%}  (gain: {d2_final - d2_zero:+.1%})")
    print("\nDone.")


if __name__ == "__main__":
    main()
