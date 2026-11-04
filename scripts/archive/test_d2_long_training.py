#!/usr/bin/env python3
"""Longer D2 training: can the AN learn to use prec channel?

200 eps interleaved D1+D2 with cosine LR decay.
Tracks accuracy + runs signal detail at end to see if AN learns
to weight prec channel from decompose-enriched context.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.control_env import ALL_CONTROL_TOKENS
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


class OneHopOnly(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_one_hop()


class ComputeOnly(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_direct()


def collect_episodes(wm, an, env, batch_size=10):
    all_steps = []
    total_correct = 0
    total_attempts = 0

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
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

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

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc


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


def signal_probe(wm, an, n_problems=20):
    """Quick signal probe: check if AN learned to use prec channel."""
    from itertools import combinations

    env = OneHopOnly(difficulty=2, max_rounds=1, max_steps_per_round=10,
                      enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm, an=an)

    baseline_rank_sum = 0
    d1_rank_sum = 0
    baseline_wins = 0
    d1_wins = 0
    prec_helps = 0

    for trial in range(n_problems):
        random.seed(trial + 500)
        env.reset(); wm.reset_memory()

        context = list(env.context_tokens)
        options = list(env._answer_options)
        correct_idx = env._answer_correct_idx

        tokens = env.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        # Baseline
        opt_tokens = [[t] for t in options]
        ctx_b, opt_b = wm.get_compact_state_structured(opt_tokens, context_tokens=context)
        with torch.no_grad():
            logits_b, _ = an((ctx_b, opt_b))
        rank_b = sum(1 for i in range(len(options)) if logits_b[i] > logits_b[correct_idx]) + 1
        if rank_b == 1: baseline_wins += 1
        baseline_rank_sum += rank_b

        # Decompose pass 1
        content = [t for t in context if t and t not in ALL_CONTROL_TOKENS]
        combos = list(combinations(content, 2))
        if len(content) >= 3:
            combos.extend(combinations(content, 3))
        if len(combos) > 60:
            combos = random.sample(combos, 60)
        exclude = set(context) | set(ALL_CONTROL_TOKENS)
        new_tokens = []
        for combo in combos:
            try:
                pivots = wm.find_pivot_candidates(list(combo), k=5)
            except Exception:
                continue
            for token, score in pivots:
                if token not in exclude:
                    new_tokens.append(token)
                    exclude.add(token)
            if len(new_tokens) >= 10:
                break
        ctx1 = context + new_tokens

        ctx_d1, opt_d1 = wm.get_compact_state_structured(opt_tokens, context_tokens=ctx1)
        with torch.no_grad():
            logits_d1, _ = an((ctx_d1, opt_d1))
        rank_d1 = sum(1 for i in range(len(options)) if logits_d1[i] > logits_d1[correct_idx]) + 1
        if rank_d1 == 1: d1_wins += 1
        d1_rank_sum += rank_d1

        # Check if prec improved for correct
        prec_base = opt_b[correct_idx][12].item()  # ch12 = prec
        prec_d1 = opt_d1[correct_idx][12].item()
        if prec_d1 > prec_base + 0.01 and rank_d1 < rank_b:
            prec_helps += 1

    print(f"\n  Signal probe ({n_problems} problems):")
    print(f"    Rank 1:  baseline={baseline_wins}  +decompose={d1_wins}")
    print(f"    Avg rank: baseline={baseline_rank_sum/n_problems:.2f}  "
          f"+decompose={d1_rank_sum/n_problems:.2f}")
    print(f"    Prec improved AND rank improved: {prec_helps}/{n_problems}")


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)

    env_d1 = ComputeOnly(difficulty=1, max_rounds=20, max_steps_per_round=4,
                           enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    env_d2 = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                          enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # Total: 50 D1 warmup + 200 interleaved = 250 eps
    total_eps = 250
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_eps, eta_min=1e-5)

    # Phase 1: D1 warmup
    print("\n=== Phase 1: D1 Warmup (50 eps) ===")
    for ep in range(50):
        steps, acc = collect_episodes(wm, an, env_d1, batch_size=10)
        ent = 0.15 if ep < 20 else 0.08
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        scheduler.step()
        if ep % 10 == 0 or ep == 49:
            lr = optimizer.param_groups[0]['lr']
            print(f"  ep {ep+1:3d}: d1={acc:.1%}  lr={lr:.6f}")

    print("\nPre-D2 signal probe:")
    signal_probe(wm, an)

    # Phase 2: Interleaved D1+D2
    print("\n=== Phase 2: Interleaved D1+D2 (200 eps) ===")
    for ep in range(200):
        steps_d1, acc_d1 = collect_episodes(wm, an, env_d1, batch_size=5)
        steps_d2, acc_d2 = collect_episodes(wm, an, env_d2, batch_size=5)
        all_steps = steps_d1 + steps_d2
        ent = 0.12 if ep < 50 else (0.06 if ep < 150 else 0.03)
        ppo_update(an, all_steps, optimizer, entropy_coeff=ent)
        scheduler.step()
        if ep % 25 == 0 or ep == 199:
            lr = optimizer.param_groups[0]['lr']
            print(f"  ep {ep+1:3d}: d1={acc_d1:.1%}  d2={acc_d2:.1%}  lr={lr:.6f}")

    print("\nPost-training signal probe:")
    signal_probe(wm, an)

    # Final eval
    print("\n=== Final Evaluation ===")
    # D1 eval
    _, d1_acc = collect_episodes(wm, an, env_d1, batch_size=20)
    print(f"  D1: {d1_acc:.1%}")

    # D2 with decompose
    _, d2_acc = collect_episodes(wm, an, env_d2, batch_size=20)
    print(f"  D2 (w/ decompose): {d2_acc:.1%}")

    # D2 without decompose
    env_d2_nodec = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                                enabled_controls=["optionState", "submit"])
    env_d2_nodec.set_tools(wm, an=an)
    _, d2_nodec_acc = collect_episodes(wm, an, env_d2_nodec, batch_size=20)
    print(f"  D2 (no decompose): {d2_nodec_acc:.1%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
