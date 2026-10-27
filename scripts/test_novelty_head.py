#!/usr/bin/env python3
"""Test novelty head: per-option P(new_tokens) prediction.

Trains AN with novelty head on D2 decompose+review,
compares novelty-aware vs baseline.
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


def compute_novelty_target(wm, info):
    """Compute novelty target from step info: fraction of surfaced tokens that are rare.

    Rare = below median WM frequency. Returns None if no tokens were surfaced.
    """
    new_tokens = []
    if "decompose_results" in info:
        new_tokens.extend(info["decompose_results"])
    if "rephrase_results" in info:
        new_tokens.extend(info["rephrase_results"])
    if "query_compare_annotations" in info:
        for ann in info["query_compare_annotations"]:
            if isinstance(ann, list):
                new_tokens.extend([t for t in ann if t != "equiv:"])
            else:
                new_tokens.append(ann)

    if not new_tokens:
        return None

    # Compute median frequency across WM
    freqs = [f for f in wm._node_frequency if f > 0]
    if not freqs:
        return 1.0  # empty WM = everything is novel
    median_freq = sorted(freqs)[len(freqs) // 2]

    rare_count = 0
    total = 0
    for tok in new_tokens:
        if tok in wm.vocab:
            nid = wm.vocab[tok]
            freq = wm._node_frequency[nid] if nid < len(wm._node_frequency) else 0
            if freq < median_freq:
                rare_count += 1
        else:
            rare_count += 1  # unknown token = maximally novel
        total += 1

    return rare_count / max(total, 1)


def collect_episodes(wm, an, env, batch_size=5, track_novelty=True):
    """Collect episodes with optional novelty targets."""
    all_steps = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    novelty_data = []  # (step_idx_in_all_steps, action_idx, novelty_target)

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []
        ep_novelty = []  # per-step novelty targets for this episode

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

            # Compute novelty target for this step
            if track_novelty:
                nt = compute_novelty_target(wm, info)
                ep_novelty.append((action.item(), nt))
            else:
                ep_novelty.append((action.item(), None))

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

        # Insert content steps (novelty=None for these)
        for ins_idx, c_ctx, c_opts, c_act, c_lp, c_val, c_ci in reversed(content_steps):
            pos = ins_idx + 1
            ctxs.insert(pos, c_ctx); opts_list.insert(pos, c_opts)
            actions.insert(pos, c_act); lps.insert(pos, c_lp)
            vals.insert(pos, c_val); rews.insert(pos, rews[ins_idx])
            corrects.insert(pos, 1.0 if c_act == c_ci else 0.0)
            ep_novelty.insert(pos, (c_act, None))

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]

        base_idx = len(all_steps)
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
            act_idx, nt = ep_novelty[t]
            if nt is not None:
                novelty_data.append((base_idx + t, act_idx, nt))

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, control_counts, novelty_data


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               novelty_data=None, novelty_coeff=0.3):
    """PPO update with optional novelty head training."""
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    # Build novelty target lookup: step_global_idx -> (action_idx, target)
    novelty_lookup = {}
    if novelty_data:
        for global_idx, act_idx, target in novelty_data:
            novelty_lookup[global_idx] = (act_idx, target)

    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    # Map steps to global indices for novelty lookup
    step_to_global = {}
    gi = 0
    for width, steps in by_width.items():
        for s in steps:
            # Find this step's global index by matching identity
            step_to_global[id(s)] = gi
            gi += 1
    # Rebuild: need contiguous global indices
    global_idx_map = []
    gi = 0
    for step in all_steps:
        global_idx_map.append(gi)
        gi += 1

    for _ in range(2):
        total_loss = torch.tensor(0.0); total_steps = 0
        # Track which global indices map to which batch positions
        offset = 0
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
            novelty = an.last_novelty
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

            # Novelty loss: MSE on chosen action's novelty prediction
            # Only for steps that have novelty targets
            if novelty_data and novelty.dim() > 1:
                nov_targets = []
                nov_preds = []
                for bi, step in enumerate(steps):
                    # Find global index for this step
                    for gidx, s in enumerate(all_steps):
                        if s is step:
                            if gidx in novelty_lookup:
                                act_idx, target = novelty_lookup[gidx]
                                if act_idx < novelty.shape[1]:
                                    nov_preds.append(novelty[bi, act_idx])
                                    nov_targets.append(target)
                            break

                if nov_preds:
                    nov_pred_t = torch.stack(nov_preds)
                    nov_targ_t = torch.tensor(nov_targets, dtype=torch.float32)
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
    parts = []
    for c in sorted(counts.keys()):
        parts.append(f"{c}={counts[c]/total*100:.0f}%")
    return " ".join(parts)


def main():
    for scale in ["small", "medium"]:
        print(f"\n{'='*60}")
        print(f"WM: {scale.upper()}")
        print(f"{'='*60}")

        random.seed(42); torch.manual_seed(42)
        wm = build_wm(scale)
        diag = wm.get_diagnostics()
        print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

        controls = ["decompose", "review", "optionState", "submit"]
        env = OneHopOnly(difficulty=2, max_rounds=20, max_steps_per_round=8,
                         enabled_controls=controls)
        env.set_tools(wm)

        # ── Baseline: no novelty training ──
        print("\n  --- Baseline (no novelty loss) ---")
        random.seed(42); torch.manual_seed(42)
        an_base = build_an(wm)
        env.set_tools(wm, an=an_base)
        opt_base = torch.optim.Adam(an_base.parameters(), lr=5e-4)

        for ep in range(20):
            steps, acc, counts, _ = collect_episodes(wm, an_base, env,
                                                      batch_size=5, track_novelty=False)
            ppo_update(an_base, steps, opt_base,
                       entropy_coeff=0.12 if ep < 10 else 0.06,
                       novelty_data=None)
            if ep % 10 == 0 or ep == 19:
                print(f"    ep {ep+1:3d}: acc={acc:.1%}  {fmt_controls(counts)}")

        _, base_acc, base_counts, _ = collect_episodes(wm, an_base, env,
                                                        batch_size=10, track_novelty=False)
        print(f"  Baseline final: acc={base_acc:.1%}  {fmt_controls(base_counts)}")

        # Check novelty head outputs (untrained)
        with torch.no_grad():
            env.reset(); wm.reset_memory()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            _, _ = an_base((ctx_t, opt_t))
            print(f"  Novelty (untrained): {an_base.last_novelty.tolist()}")

        # ── With novelty training ──
        print("\n  --- With novelty head training ---")
        random.seed(42); torch.manual_seed(42)
        an_nov = build_an(wm)
        env.set_tools(wm, an=an_nov)
        opt_nov = torch.optim.Adam(an_nov.parameters(), lr=5e-4)

        novelty_targets_seen = 0
        for ep in range(20):
            steps, acc, counts, nov_data = collect_episodes(wm, an_nov, env,
                                                             batch_size=5, track_novelty=True)
            novelty_targets_seen += len(nov_data)
            ppo_update(an_nov, steps, opt_nov,
                       entropy_coeff=0.12 if ep < 10 else 0.06,
                       novelty_data=nov_data, novelty_coeff=0.3)
            if ep % 10 == 0 or ep == 19:
                print(f"    ep {ep+1:3d}: acc={acc:.1%}  {fmt_controls(counts)}  nov_targets={len(nov_data)}")

        _, nov_acc, nov_counts, _ = collect_episodes(wm, an_nov, env,
                                                      batch_size=10, track_novelty=True)
        print(f"  Novelty final: acc={nov_acc:.1%}  {fmt_controls(nov_counts)}")
        print(f"  Total novelty targets trained: {novelty_targets_seen}")

        # Check novelty head outputs (trained)
        with torch.no_grad():
            env.reset(); wm.reset_memory()
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            _, _ = an_nov((ctx_t, opt_t))
            nov_vals = an_nov.last_novelty
            opts = env.options
            print(f"  Novelty (trained):")
            for i, o in enumerate(opts):
                if i < len(nov_vals):
                    print(f"    {o:15s} novelty={nov_vals[i].item():.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
