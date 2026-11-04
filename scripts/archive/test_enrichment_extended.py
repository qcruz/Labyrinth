#!/usr/bin/env python3
"""Extended enrichment suite training with behavior logging.

Same progressive structure as test_enrichment_suite.py but:
- 50 eps per phase (doubled budget)
- Tracks control token usage rates per phase
- Logs content selection accuracy separately
- Evals every 25 eps within each phase to show learning curves
"""

import sys, os, random
from collections import Counter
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


class OneHopOnly(EquivalenceProofEnv):
    def _new_question(self):
        self.steps_this_round = 0
        self._intermediate_value = None
        self._intermediate_found = False
        self._decompose_count = 0
        self._is_true_false = False
        self._generate_one_hop()


def collect_episodes(wm, an, env, batch_size=10):
    """Collect episodes, return steps + accuracy + control usage counts."""
    all_steps = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()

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

            # Track control token usage
            if "control" in info:
                control_counts[info["control"]] += 1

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
    return all_steps, acc, control_counts


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08):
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


def print_control_usage(counts, label=""):
    """Print control token usage summary."""
    total = sum(counts.values())
    if total == 0:
        print(f"  {label} controls: (none)")
        return
    parts = []
    for ctrl in sorted(counts.keys()):
        pct = counts[ctrl] / total * 100
        parts.append(f"{ctrl}={counts[ctrl]}({pct:.0f}%)")
    print(f"  {label} controls: {' '.join(parts)}  [total={total}]")


def eval_d2(wm, an, controls, n_eps=20, label=""):
    env = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=10,
                      enabled_controls=list(controls))
    env.set_tools(wm, an=an)
    _, acc, counts = collect_episodes(wm, an, env, batch_size=n_eps)
    print(f"  {label:30s} D2 acc: {acc:.1%}")
    if any(c not in ("optionState", "submit") for c in counts):
        print_control_usage(counts, "    ")
    return acc


def eval_d1(wm, an, n_eps=20):
    env = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                enabled_controls=["optionState", "submit"])
    env.set_tools(wm, an=an)
    _, acc, _ = collect_episodes(wm, an, env, batch_size=n_eps)
    print(f"  {'D1 baseline':30s} D1 acc: {acc:.1%}")
    return acc


def run_phase(phase_name, wm, an, env_d1, env_d2, optimizer, scheduler,
              n_eps=50, ent_start=0.12, ent_end=0.06, eval_controls=None):
    """Run a training phase with mid-point eval and behavior logging."""
    print(f"\n=== {phase_name} ({n_eps} eps interleaved) ===")

    phase_d2_counts = Counter()
    mid = n_eps // 2

    for ep in range(n_eps):
        # Linearly decay entropy within phase
        ent = ent_start + (ent_end - ent_start) * ep / max(n_eps - 1, 1)

        steps_d1, acc_d1, _ = collect_episodes(wm, an, env_d1, batch_size=5)
        steps_d2, acc_d2, d2_counts = collect_episodes(wm, an, env_d2, batch_size=5)
        phase_d2_counts += d2_counts
        ppo_update(an, steps_d1 + steps_d2, optimizer, entropy_coeff=ent)
        scheduler.step()

        if ep % 10 == 0 or ep == n_eps - 1:
            print(f"  ep {ep+1:3d}: D1={acc_d1:.1%}  D2={acc_d2:.1%}  ent={ent:.3f}")

        # Mid-phase eval
        if ep == mid - 1:
            print(f"\n  --- Mid-phase eval ({mid} eps) ---")
            print_control_usage(phase_d2_counts, "  D2 usage so far")
            eval_d1(wm, an)
            if eval_controls:
                for label, ctrls in eval_controls:
                    eval_d2(wm, an, ctrls, label=label)
            print()

    print(f"\n  --- End-of-phase eval ({n_eps} eps) ---")
    print_control_usage(phase_d2_counts, "  D2 total usage")
    eval_d1(wm, an)
    if eval_controls:
        for label, ctrls in eval_controls:
            eval_d2(wm, an, ctrls, label=label)

    return phase_d2_counts


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    total_eps = 280  # 30 warmup + 4*50 phases + buffer
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_eps, eta_min=1e-5)

    # D1 env
    env_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                   enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    # ── Phase 0: D1 warmup ──
    print("\n=== Phase 0: D1 Warmup (30 eps) ===")
    for ep in range(30):
        steps, acc, _ = collect_episodes(wm, an, env_d1, batch_size=10)
        ent = 0.15 if ep < 15 else 0.08
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        scheduler.step()
        if ep % 10 == 0 or ep == 29:
            print(f"  ep {ep+1:3d}: D1={acc:.1%}  lr={optimizer.param_groups[0]['lr']:.6f}")

    print("\nBaseline eval:")
    eval_d1(wm, an)
    eval_d2(wm, an, {"optionState", "submit"}, label="D2 no enrichment")
    eval_d2(wm, an, {"decompose", "optionState", "submit"}, label="D2 +decompose (untrained)")

    # ── Phase 1: + decompose ──
    env_d2_dec = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                              enabled_controls=["decompose", "optionState", "submit"])
    env_d2_dec.set_tools(wm, an=an)
    run_phase("Phase 1: +decompose", wm, an, env_d1, env_d2_dec, optimizer, scheduler,
              n_eps=50, ent_start=0.12, ent_end=0.06,
              eval_controls=[
                  ("D2 no enrichment", {"optionState", "submit"}),
                  ("D2 +decompose", {"decompose", "optionState", "submit"}),
              ])

    # ── Phase 2: + review ──
    env_d2_rev = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=10,
                              enabled_controls=["decompose", "review", "optionState", "submit"])
    env_d2_rev.set_tools(wm, an=an)
    run_phase("Phase 2: +review", wm, an, env_d1, env_d2_rev, optimizer, scheduler,
              n_eps=50, ent_start=0.10, ent_end=0.05,
              eval_controls=[
                  ("D2 no enrichment", {"optionState", "submit"}),
                  ("D2 +decompose", {"decompose", "optionState", "submit"}),
                  ("D2 +dec +review", {"decompose", "review", "optionState", "submit"}),
              ])

    # ── Phase 3: + query_compare ──
    env_d2_qc = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=12,
                             enabled_controls=["decompose", "review", "query_compare",
                                               "optionState", "submit"])
    env_d2_qc.set_tools(wm, an=an)
    run_phase("Phase 3: +query_compare", wm, an, env_d1, env_d2_qc, optimizer, scheduler,
              n_eps=50, ent_start=0.08, ent_end=0.04,
              eval_controls=[
                  ("D2 no enrichment", {"optionState", "submit"}),
                  ("D2 +dec +review", {"decompose", "review", "optionState", "submit"}),
                  ("D2 +dec +rev +qc", {"decompose", "review", "query_compare",
                                         "optionState", "submit"}),
              ])

    # ── Phase 4: + rephrase (full suite) ──
    env_d2_full = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=14,
                               enabled_controls=["decompose", "rephrase", "review",
                                                  "query_compare", "optionState", "submit"])
    env_d2_full.set_tools(wm, an=an)
    run_phase("Phase 4: Full suite", wm, an, env_d1, env_d2_full, optimizer, scheduler,
              n_eps=50, ent_start=0.06, ent_end=0.03,
              eval_controls=[
                  ("D2 no enrichment", {"optionState", "submit"}),
                  ("D2 +dec +review", {"decompose", "review", "optionState", "submit"}),
                  ("D2 +dec +rev +qc", {"decompose", "review", "query_compare",
                                         "optionState", "submit"}),
                  ("D2 full suite", {"decompose", "rephrase", "review", "query_compare",
                                      "optionState", "submit"}),
              ])

    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)
    eval_d1(wm, an)
    eval_d2(wm, an, {"optionState", "submit"}, label="D2 no enrichment")
    eval_d2(wm, an, {"decompose", "optionState", "submit"}, label="D2 +decompose only")
    eval_d2(wm, an, {"decompose", "review", "optionState", "submit"}, label="D2 +decompose +review")
    eval_d2(wm, an, {"decompose", "review", "query_compare", "optionState", "submit"},
            label="D2 +dec +rev +qc")
    eval_d2(wm, an, {"decompose", "rephrase", "review", "query_compare",
                      "optionState", "submit"}, label="D2 full suite")

    print("\nDone.")


if __name__ == "__main__":
    main()
