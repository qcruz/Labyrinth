#!/usr/bin/env python3
"""Test review reward variants × WM scale on D2.

3 reward variants:
  A) Context size penalty: -0.01 * len(context) on every non-submit step
  B) Wrong-answer penalty increase: wrong base_reward * 2.5 (net negative after ATTEMPT_REWARD)
  C) Direct review reward: +0.1 * num_removed

3 WM scales:
  Small  (~300 nodes)  — minimal data, answer may not be in WM
  Medium (~1500 nodes) — more chains, answer likely present
  Large  (~5000 nodes) — dense, most answers present

Also runs a baseline (no variant, no review) for comparison at each scale.
Tests decompose+review only (best combo from prior experiments).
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


def build_wm(scale="small"):
    """Build WM at different scales."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))

    if scale == "small":
        data += generate_equivalence_chains(500, difficulty=2, max_val=20)
        data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
        data += generate_property_sequences(max_val=20, count=100)
    elif scale == "medium":
        data += generate_equivalence_chains(2000, difficulty=2, max_val=50)
        data += generate_proof_sequences(2000, max_val=50, ops=["+", "-", "*"])
        data += generate_property_sequences(max_val=50, count=500)
    elif scale == "large":
        data += generate_equivalence_chains(5000, difficulty=3, max_val=100)
        data += generate_proof_sequences(5000, max_val=100, ops=["+", "-", "*"])
        data += generate_property_sequences(max_val=100, count=1000)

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


# ── Patched environments for each variant ──

class VariantA_Env(OneHopOnly):
    """Context size penalty: every non-submit control step costs -0.01 * len(context)."""
    _CONTEXT_PENALTY_RATE = 0.01

    def step(self, action):
        obs, reward, done, info = super().step(action)
        ctrl = info.get("control", "")
        if ctrl and ctrl != "submit":
            penalty = -self._CONTEXT_PENALTY_RATE * len(self.context_tokens)
            reward += penalty
            info["context_penalty"] = penalty
        return obs, reward, done, info


class VariantB_Env(OneHopOnly):
    """Wrong-answer penalty increase: scale wrong base_reward by 2.5x."""
    def _on_content_selected(self, idx, option, info):
        base = super()._on_content_selected(idx, option, info)
        if not info.get("correct", False):
            base = base * 2.5  # -0.5 to -2.5 instead of -0.2 to -1.0
        return base


class VariantC_Env(OneHopOnly):
    """Direct review reward: +0.1 per token removed."""
    def step(self, action):
        obs, reward, done, info = super().step(action)
        if info.get("control") == "review":
            n_removed = info.get("review_filtered", 0)
            bonus = 0.1 * n_removed
            reward += bonus
            info["review_bonus"] = bonus
        return obs, reward, done, info


def collect_episodes(wm, an, env, batch_size=10):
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

    for _ in range(2):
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


def print_controls(counts, indent="    "):
    total = sum(counts.values())
    if total == 0:
        return
    parts = []
    for ctrl in sorted(counts.keys()):
        pct = counts[ctrl] / total * 100
        parts.append(f"{ctrl}={counts[ctrl]}({pct:.0f}%)")
    print(f"{indent}{' '.join(parts)}")


def run_condition(wm, label, env_cls, controls, n_warmup=15, n_train=25):
    """Run one full condition: D2 warmup + decompose+review training + eval."""
    random.seed(42); torch.manual_seed(42)

    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_warmup + n_train, eta_min=1e-5)

    # D2-only warmup with optionState+submit
    env_warmup = env_cls(difficulty=2, max_rounds=20, max_steps_per_round=4,
                         enabled_controls=["optionState", "submit"])
    env_warmup.set_tools(wm, an=an)

    for ep in range(n_warmup):
        steps, acc, _ = collect_episodes(wm, an, env_warmup, batch_size=5)
        ent = 0.15 if ep < 8 else 0.08
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        scheduler.step()

    # Eval baseline (no enrichment)
    _, base_acc, _ = collect_episodes(wm, an, env_warmup, batch_size=10)

    # Train with decompose+review
    env_enrich = env_cls(difficulty=2, max_rounds=20, max_steps_per_round=10,
                         enabled_controls=list(controls))
    env_enrich.set_tools(wm, an=an)

    phase_counts = Counter()
    mid_acc = None
    for ep in range(n_train):
        ent = 0.10 - 0.06 * ep / max(n_train - 1, 1)
        steps, acc, counts = collect_episodes(wm, an, env_enrich, batch_size=5)
        phase_counts += counts
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        scheduler.step()
        if ep == n_train // 2 - 1:
            _, mid_acc, _ = collect_episodes(wm, an, env_enrich, batch_size=10)

    # Final eval
    _, final_acc, final_counts = collect_episodes(wm, an, env_enrich, batch_size=10)

    print(f"  {label:40s}  base={base_acc:.1%}  mid={mid_acc:.1%}  final={final_acc:.1%}  delta={final_acc-base_acc:+.1%}")
    print_controls(final_counts)

    return base_acc, mid_acc, final_acc, phase_counts


def main():
    scales = ["small", "medium"]
    enrichment_controls = {"decompose", "review", "optionState", "submit"}

    all_results = {}

    for scale in scales:
        print(f"\n{'='*70}")
        print(f"WM SCALE: {scale.upper()}")
        print(f"{'='*70}")

        random.seed(42)
        wm = build_wm(scale)
        diag = wm.get_diagnostics()
        print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges\n")

        # Baseline: no enrichment (optionState + submit only)
        base, mid, final, counts = run_condition(
            wm, f"Baseline (no enrichment)",
            OneHopOnly, {"optionState", "submit"},
            n_warmup=30, n_train=50)
        all_results[(scale, "baseline")] = (base, mid, final)

        # Variant A: context size penalty
        base, mid, final, counts = run_condition(
            wm, f"A: Context size penalty",
            VariantA_Env, enrichment_controls,
            n_warmup=30, n_train=50)
        all_results[(scale, "A")] = (base, mid, final)

        # Variant B: wrong-answer penalty increase
        base, mid, final, counts = run_condition(
            wm, f"B: Wrong penalty increase",
            VariantB_Env, enrichment_controls,
            n_warmup=30, n_train=50)
        all_results[(scale, "B")] = (base, mid, final)

        # Variant C: direct review reward
        base, mid, final, counts = run_condition(
            wm, f"C: Direct review reward",
            VariantC_Env, enrichment_controls,
            n_warmup=30, n_train=50)
        all_results[(scale, "C")] = (base, mid, final)

    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    print(f"  {'Scale':>8}  {'Variant':>25}  {'Base':>6}  {'Mid':>6}  {'Final':>6}  {'Delta':>7}")
    print(f"  {'-'*8}  {'-'*25}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*7}")
    for scale in scales:
        for variant, vlabel in [("baseline", "Baseline"),
                                ("A", "A: Ctx size penalty"),
                                ("B", "B: Wrong penalty 2.5x"),
                                ("C", "C: Review reward")]:
            b, m, f = all_results[(scale, variant)]
            print(f"  {scale:>8}  {vlabel:>25}  {b:>5.1%}  {m:>5.1%}  {f:>5.1%}  {f-b:>+6.1%}")
        print()

    print("Done.")


if __name__ == "__main__":
    main()
