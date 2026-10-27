#!/usr/bin/env python3
"""Quick review variant test: shared warmup, short fine-tune bursts.

Trains ONE base AN on D2 (optionState+submit), saves state,
then fine-tunes copies under each variant for 10 eps.
Tests small + medium WM. Should complete in ~2-3 min.
"""

import sys, os, random, copy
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


class VariantA_Env(OneHopOnly):
    """Context size penalty on non-submit steps."""
    def step(self, action):
        obs, reward, done, info = super().step(action)
        ctrl = info.get("control", "")
        if ctrl and ctrl != "submit":
            reward += -0.01 * len(self.context_tokens)
        return obs, reward, done, info


class VariantB_Env(OneHopOnly):
    """Wrong-answer penalty 2.5x."""
    def _on_content_selected(self, idx, option, info):
        base = super()._on_content_selected(idx, option, info)
        if not info.get("correct", False):
            base = base * 2.5
        return base


class VariantC_Env(OneHopOnly):
    """Direct review reward: +0.1 per token removed."""
    def step(self, action):
        obs, reward, done, info = super().step(action)
        if info.get("control") == "review":
            reward += 0.1 * info.get("review_filtered", 0)
        return obs, reward, done, info


def collect_episodes(wm, an, env, batch_size=5):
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
            ctxs.append(ctx_t.clone()); opts_list.append(opt_t.clone())
            actions.append(action.item()); lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward); corrects.append(1.0 if info.get("correct", False) else 0.0)
            if "control" in info:
                control_counts[info["control"]] += 1
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1
            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx, c_opts = info["_content_ctx"], info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_action = c_logits.argmax().item()
                    c_dist = torch.distributions.Categorical(F.softmax(c_logits, dim=-1))
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                content_steps.append((len(rews)-1, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))
        if not rews:
            continue
        for ins_idx, c_ctx, c_opts, c_act, c_lp, c_val, c_ci in reversed(content_steps):
            pos = ins_idx + 1
            ctxs.insert(pos, c_ctx); opts_list.insert(pos, c_opts)
            actions.insert(pos, c_act); lps.insert(pos, c_lp)
            vals.insert(pos, c_val); rews.insert(pos, rews[ins_idx])
            corrects.insert(pos, 1.0 if c_act == c_ci else 0.0)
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
        total_loss = torch.tensor(0.0); total_steps = 0
        for width, steps in by_width.items():
            ctx_b = torch.stack([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_b = torch.tensor([s[5] for s in steps])
            corr_b = torch.tensor([s[6] for s in steps])
            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)
            ppo_loss = (-torch.min(ratio * adv_b,
                        torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_b)
                        - entropy_coeff * dist.entropy().mean())
            mean_conf = conf.mean(dim=-1) if conf.dim() > 1 else conf
            bce = F.binary_cross_entropy(mean_conf, corr_b)
            batch_loss = ppo_loss + 0.5 * bce
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)
        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def fmt_controls(counts):
    total = sum(counts.values())
    if total == 0:
        return "(none)"
    parts = []
    for c in sorted(counts.keys()):
        parts.append(f"{c}={counts[c]/total*100:.0f}%")
    return " ".join(parts)


def run_variant(wm, an_state, label, env_cls, n_finetune=10):
    """Fine-tune a copy of base AN under a variant env for n_finetune eps."""
    an = build_an(wm)
    an.load_state_dict(copy.deepcopy(an_state))
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    env = env_cls(difficulty=2, max_rounds=20, max_steps_per_round=10,
                  enabled_controls=["decompose", "review", "optionState", "submit"])
    env.set_tools(wm, an=an)

    for ep in range(n_finetune):
        steps, acc, counts = collect_episodes(wm, an, env, batch_size=5)
        ppo_update(an, steps, optimizer, entropy_coeff=0.08)

    # Eval
    _, final_acc, final_counts = collect_episodes(wm, an, env, batch_size=10)
    print(f"  {label:35s}  acc={final_acc:.1%}  {fmt_controls(final_counts)}")
    return final_acc, final_counts


def main():
    for scale in ["small", "medium"]:
        print(f"\n{'='*60}")
        print(f"WM: {scale.upper()}")
        print(f"{'='*60}")

        random.seed(42); torch.manual_seed(42)
        wm = build_wm(scale)
        diag = wm.get_diagnostics()
        print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

        # Shared warmup: train base AN on D2 with decompose+review from start
        an = build_an(wm)
        optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
        env_base = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                              enabled_controls=["decompose", "review", "optionState", "submit"])
        env_base.set_tools(wm, an=an)

        print("  Warmup (15 eps, dec+rev+opt+sub)...")
        for ep in range(15):
            steps, acc, counts = collect_episodes(wm, an, env_base, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.12 if ep < 8 else 0.06)

        _, base_acc, base_counts = collect_episodes(wm, an, env_base, batch_size=10)
        print(f"  Base D2 acc: {base_acc:.1%}  {fmt_controls(base_counts)}\n")

        # Save base state
        base_state = copy.deepcopy(an.state_dict())

        # Fine-tune variants (10 eps each from same starting point)
        print("  Fine-tuning variants (10 eps each):")
        run_variant(wm, base_state, "Baseline (dec+rev, no mod)", OneHopOnly)
        run_variant(wm, base_state, "A: Context size penalty", VariantA_Env)
        run_variant(wm, base_state, "B: Wrong penalty 2.5x", VariantB_Env)
        run_variant(wm, base_state, "C: Direct review reward", VariantC_Env)

    print("\nDone.")


if __name__ == "__main__":
    main()
