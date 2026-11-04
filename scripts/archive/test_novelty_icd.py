#!/usr/bin/env python3
"""Test novelty head v2: Inverse Co-occurrence Density (ICD).

Novelty = how unexplored is this combination of context tokens?
Computed from WM pairwise co-occurrence, adjusted for rarity.
Head learns to predict ICD from transformer representation.
"""

import sys, os, random, math
from collections import Counter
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


def compute_new_token_rarity(wm, before_tokens, after_tokens):
    """Compute rarity of tokens that appeared in context after an action.

    Returns value in [0, 1]:
      0.0 = no new tokens appeared, or all new tokens are very common
      1.0 = new tokens are maximally rare / unknown to WM

    This is the novelty training target: actions that surface rare tokens
    score high, actions that don't change context score 0.
    """
    exclude = set(ALL_CONTROL_TOKENS) | {"options:", "equiv:", "?", "??", "???",
                                          "=", "+", "-", "*", "/", ":", ","}
    before_set = set(before_tokens)
    new_tokens = [t for t in after_tokens
                  if t and t not in before_set and t not in exclude]

    if not new_tokens:
        return 0.0  # no new tokens = no novelty

    max_freq = max(max(wm._node_frequency) if wm._node_frequency else 1.0, 1.0)

    rarity_scores = []
    for tok in new_tokens:
        if tok not in wm.vocab:
            rarity_scores.append(1.0)  # unknown = maximally novel
        else:
            nid = wm.vocab[tok]
            freq = wm._node_frequency[nid] if nid < len(wm._node_frequency) else 0
            # Inverse normalized frequency: rare = high score
            rarity_scores.append(1.0 - min(freq / max_freq, 1.0))

    return sum(rarity_scores) / len(rarity_scores)


def collect_episodes(wm, an, env, batch_size=5):
    """Collect episodes, compute ICD novelty target at each step."""
    all_steps = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    # novelty_targets: list of (action_idx, post_action_icd) or None per step
    novelty_targets = []

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []
        ep_novelty = []  # per-step: (action_idx, post_icd) or None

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

            # Compute ICD AFTER the action — this is the target for the chosen option
            post_icd = compute_icd(wm, env.context_tokens if hasattr(env, 'context_tokens') else [])
            ep_novelty.append((action.item(), post_icd))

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
            ep_novelty.insert(pos, None)  # content steps don't have novelty targets

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]

        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
            novelty_targets.append(ep_novelty[t])

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, control_counts, novelty_targets


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               novelty_targets=None, novelty_coeff=0.3):
    if not all_steps:
        return
    by_width = {}
    width_indices = {}
    for gi, step in enumerate(all_steps):
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)
        width_indices.setdefault(n, []).append(gi)

    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(2):
        total_loss = torch.tensor(0.0); total_steps = 0
        for width in by_width:
            steps = by_width[width]
            gidxs = width_indices[width]
            ctx_b = torch.stack([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_b = torch.tensor([s[5] for s in steps])
            corr_b = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            novelty = an.last_novelty  # [batch, num_options]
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

            # Per-option novelty loss: train chosen option's novelty to predict
            # post-action ICD. Each option learns what context novelty looks like
            # AFTER it executes.
            if novelty_targets is not None and novelty.dim() > 1:
                nov_preds = []
                nov_targs = []
                for bi, gi in enumerate(gidxs):
                    if gi < len(novelty_targets) and novelty_targets[gi] is not None:
                        act_idx, post_icd = novelty_targets[gi]
                        if act_idx < novelty.shape[1]:
                            nov_preds.append(novelty[bi, act_idx])
                            nov_targs.append(post_icd)
                if nov_preds:
                    nov_pred_t = torch.stack(nov_preds)
                    nov_targ_t = torch.tensor(nov_targs, dtype=torch.float32)
                    novelty_loss = F.mse_loss(nov_pred_t, nov_targ_t)
                    batch_loss = batch_loss + novelty_coeff * novelty_loss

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
    return " ".join(f"{c}={counts[c]/total*100:.0f}%" for c in sorted(counts.keys()))


def main():
    for scale in ["small", "medium"]:
        print(f"\n{'='*60}")
        print(f"WM: {scale.upper()}")
        print(f"{'='*60}")

        random.seed(42); torch.manual_seed(42)
        wm = build_wm(scale)
        diag = wm.get_diagnostics()
        print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

        # Compute some sample ICDs to verify the signal
        print("\n  Sample ICD values:")
        env_sample = OneHopOnly(difficulty=2, max_rounds=1, max_steps_per_round=1,
                                enabled_controls=["optionState", "submit"])
        env_sample.set_tools(wm)
        icds = []
        for i in range(10):
            random.seed(i + 100)
            env_sample.reset()
            icd = compute_icd(wm, env_sample.context_tokens)
            icds.append(icd)
        print(f"    Range: {min(icds):.3f} - {max(icds):.3f}, Mean: {sum(icds)/len(icds):.3f}")

        controls = ["decompose", "review", "optionState", "submit"]
        env = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                         enabled_controls=controls)
        env.set_tools(wm)

        # ── Baseline: no novelty ──
        print("\n  --- Baseline (no novelty loss) ---")
        random.seed(42); torch.manual_seed(42)
        an_base = build_an(wm)
        env.set_tools(wm, an=an_base)
        opt_base = torch.optim.Adam(an_base.parameters(), lr=5e-4)
        for ep in range(20):
            steps, acc, counts, _ = collect_episodes(wm, an_base, env, batch_size=5)
            ppo_update(an_base, steps, opt_base,
                       entropy_coeff=0.12 if ep < 10 else 0.06,
                       novelty_targets=None)
            if ep % 10 == 0 or ep == 19:
                print(f"    ep {ep+1:3d}: acc={acc:.1%}  {fmt_controls(counts)}")
        _, base_acc, base_counts, _ = collect_episodes(wm, an_base, env, batch_size=10)
        print(f"  Baseline final: acc={base_acc:.1%}  {fmt_controls(base_counts)}")

        # ── With ICD novelty training ──
        print("\n  --- With ICD novelty training ---")
        random.seed(42); torch.manual_seed(42)
        an_nov = build_an(wm)
        env.set_tools(wm, an=an_nov)
        opt_nov = torch.optim.Adam(an_nov.parameters(), lr=5e-4)
        icd_samples = []
        for ep in range(20):
            steps, acc, counts, nov_tgts = collect_episodes(wm, an_nov, env, batch_size=5)
            valid_icds = [t[1] for t in nov_tgts if t is not None]
            if valid_icds:
                icd_samples.extend(valid_icds[-20:])  # keep recent samples
            ppo_update(an_nov, steps, opt_nov,
                       entropy_coeff=0.12 if ep < 10 else 0.06,
                       novelty_targets=nov_tgts, novelty_coeff=0.3)
            if ep % 10 == 0 or ep == 19:
                avg_icd = sum(valid_icds) / len(valid_icds) if valid_icds else 0
                print(f"    ep {ep+1:3d}: acc={acc:.1%}  {fmt_controls(counts)}  avg_icd={avg_icd:.3f}")

        _, nov_acc, nov_counts, nov_tgts_final = collect_episodes(wm, an_nov, env, batch_size=10)
        print(f"  Novelty final: acc={nov_acc:.1%}  {fmt_controls(nov_counts)}")

        # Show what the novelty head predicts per control token
        print(f"\n  Novelty head predictions (trained):")
        with torch.no_grad():
            random.seed(42)
            env.reset(); wm.reset_memory()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx = env.context_tokens if hasattr(env, 'context_tokens') else []
            actual_icd = compute_icd(wm, ctx)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            _, _ = an_nov((ctx_t, opt_t))
            nov_vals = an_nov.last_novelty
            opts = env.options
            print(f"    Actual ICD: {actual_icd:.3f}")
            print(f"    Predicted (mean): {nov_vals.mean().item():.3f}")
            for i, o in enumerate(opts):
                if i < len(nov_vals):
                    print(f"      {o:15s} novelty={nov_vals[i].item():.3f}")

        # Compare: does ICD change after decompose?
        print(f"\n  ICD shift test (before/after decompose):")
        for trial in range(3):
            random.seed(trial + 200)
            env.reset(); wm.reset_memory()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_before = list(env.context_tokens)
            icd_before = compute_icd(wm, ctx_before)
            # Force decompose
            dec_idx = None
            for i, o in enumerate(env.options):
                if o == "decompose":
                    dec_idx = i
                    break
            if dec_idx is not None:
                env.step(dec_idx)
                ctx_after = list(env.context_tokens)
                icd_after = compute_icd(wm, ctx_after)
                print(f"    Trial {trial+1}: before={icd_before:.3f} after={icd_after:.3f} "
                      f"delta={icd_after-icd_before:+.3f} "
                      f"ctx_len: {len(ctx_before)}→{len(ctx_after)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
