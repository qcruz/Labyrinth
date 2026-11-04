#!/usr/bin/env python3
"""Quick D2 test: does confidence-modulated context weighting help?

Compares three conditions on D2 one-hop problems:
  A) Original context only (no decompose)
  B) Enriched context, NO weighting (old behavior)
  C) Enriched context, WITH context weighting at various confidence levels

Trains AN briefly on D1, then evaluates D2 signal quality.
"""

import sys, os, random, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from itertools import combinations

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


def decompose_pass(wm, context_tokens):
    """One pass of combinatorial decompose."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return list(context_tokens), []

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    if len(combos) > 60:
        combos = random.sample(combos, 60)

    exclude = set(context_tokens) | set(ALL_CONTROL_TOKENS)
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

    return list(context_tokens) + new_tokens, new_tokens


def compute_context_weights(context, confidence):
    """Replicate ControlEnv._compute_context_weights for testing."""
    k = 3.0
    steepness = k * (1.0 - confidence)
    n = len(context)
    raw = [math.exp(-i * steepness / max(n, 1)) for i in range(n)]
    mean_w = sum(raw) / n if n > 0 else 1.0
    if mean_w < 1e-8:
        mean_w = 1e-8
    weights = {}
    for i, token in enumerate(context):
        w = raw[i] / mean_w
        if token not in weights or w > weights[token]:
            weights[token] = w
    return weights


def evaluate(wm, an, context, options, correct_idx, context_weights=None):
    """Run AN forward pass on options with given context, return rank of correct."""
    opt_tokens = [[t] for t in options]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context, context_weights=context_weights)
    with torch.no_grad():
        logits, _ = an((ctx_t, opt_t))
    rank = sum(1 for i in range(len(options)) if logits[i] > logits[correct_idx]) + 1
    return rank, logits


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Brief D1 pre-training
    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    env_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                   enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    print("Pre-training on D1 (25 eps)...")
    for ep in range(25):
        env_d1.reset(); wm.reset_memory(); done = False
        ctxs, opts_list, actions, lps, vals, rews, corrects = [], [], [], [], [], [], []
        content_steps = []
        while not done:
            tokens = env_d1.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env_d1.get_option_tokens(), context_tokens=env_d1.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone()); opts_list.append(opt_t.clone())
            actions.append(action.item()); lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env_d1.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)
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
        for idx, c_ctx, c_opts, c_act, c_lp, c_val, c_ci in reversed(content_steps):
            pos = idx + 1
            ctxs.insert(pos, c_ctx); opts_list.insert(pos, c_opts)
            actions.insert(pos, c_act); lps.insert(pos, c_lp)
            vals.insert(pos, c_val); rews.insert(pos, rews[idx])
            corrects.insert(pos, 1.0 if c_act == c_ci else 0.0)
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        all_steps = [(ctxs[t], opts_list[t], actions[t], lps[t], advs[t], rets[t], corrects[t])
                     for t in range(len(rews))]
        by_width = {}
        for step in all_steps:
            n = step[1].shape[0]
            by_width.setdefault(n, []).append(step)
        all_advs_t = torch.tensor([s[4] for s in all_steps])
        adv_mean, adv_std = all_advs_t.mean(), all_advs_t.std() + 1e-8
        for _ in range(4):
            total_loss = torch.tensor(0.0); total_steps = 0
            for width, steps in by_width.items():
                ctx_b = torch.stack([s[0] for s in steps])
                opt_b = torch.stack([s[1] for s in steps])
                act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
                olp_b = torch.tensor([s[3] for s in steps])
                adv_b = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
                ret_b = torch.tensor([s[5] for s in steps])
                corr_b = torch.tensor([s[6] for s in steps])
                logits_b, v_b = an((ctx_b, opt_b))
                conf_b = an.last_confidence
                dist_b = torch.distributions.Categorical(F.softmax(logits_b, dim=-1))
                nlp_b = dist_b.log_prob(act_b)
                ratio_b = torch.exp(nlp_b - olp_b)
                ppo_loss = (-torch.min(ratio_b * adv_b,
                            torch.clamp(ratio_b, 0.8, 1.2) * adv_b).mean()
                            + 0.5 * F.smooth_l1_loss(v_b, ret_b)
                            - 0.1 * dist_b.entropy().mean())
                mean_conf = conf_b.mean(dim=-1) if conf_b.dim() > 1 else conf_b
                bce = F.binary_cross_entropy(mean_conf, corr_b)
                batch_loss = ppo_loss + 0.5 * bce
                total_loss = total_loss + batch_loss * len(steps)
                total_steps += len(steps)
            if total_steps > 0:
                avg_loss = total_loss / total_steps
                optimizer.zero_grad(); avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

    print("D1 pre-training done.\n")

    # === D2 Evaluation ===
    n_problems = 100
    confidences = [0.1, 0.3, 0.5, 0.7, 0.9]

    env_d2 = OneHopOnly(difficulty=2, max_rounds=1, max_steps_per_round=10,
                          enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # Conditions: original, enriched_no_weight, enriched_conf_X
    conditions = ["original", "enriched_nowt"] + [f"enriched_c{c}" for c in confidences]
    results = {c: {"rank_sum": 0, "wins": 0} for c in conditions}

    for trial in range(n_problems):
        random.seed(trial + 300)
        env_d2.reset(); wm.reset_memory()

        context = list(env_d2.context_tokens)
        options = list(env_d2._answer_options)
        correct_idx = env_d2._answer_correct_idx

        tokens = env_d2.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        # Decompose
        ctx_enriched, new_tokens = decompose_pass(wm, context)

        # A) Original context only
        rank, _ = evaluate(wm, an, context, options, correct_idx)
        results["original"]["rank_sum"] += rank
        if rank == 1: results["original"]["wins"] += 1

        # B) Enriched, no weighting
        rank, _ = evaluate(wm, an, ctx_enriched, options, correct_idx)
        results["enriched_nowt"]["rank_sum"] += rank
        if rank == 1: results["enriched_nowt"]["wins"] += 1

        # C) Enriched with weighting at each confidence level
        for conf in confidences:
            cw = compute_context_weights(ctx_enriched, conf)
            rank, _ = evaluate(wm, an, ctx_enriched, options, correct_idx, context_weights=cw)
            key = f"enriched_c{conf}"
            results[key]["rank_sum"] += rank
            if rank == 1: results[key]["wins"] += 1

        # Detail for first 5
        if trial < 5:
            print(f"Problem {trial+1}: {' '.join(context[:7])}")
            print(f"  Answer: {options[correct_idx]}  Added: {new_tokens[:5]}")
            r_orig, _ = evaluate(wm, an, context, options, correct_idx)
            r_nowt, _ = evaluate(wm, an, ctx_enriched, options, correct_idx)
            print(f"    original:      rank={r_orig}")
            print(f"    enriched_nowt: rank={r_nowt}")
            for conf in [0.2, 0.5, 0.8]:
                cw = compute_context_weights(ctx_enriched, conf)
                r, _ = evaluate(wm, an, ctx_enriched, options, correct_idx, context_weights=cw)
                print(f"    enriched c={conf}: rank={r}")
            print()

    print(f"{'='*70}")
    print(f"SUMMARY ({n_problems} D2 one-hop problems)")
    print(f"{'='*70}")
    print(f"  {'Condition':>20}  {'Rank 1':>8}  {'Avg Rank':>10}")
    print(f"  {'-'*20}  {'-'*8}  {'-'*10}")
    for cond in conditions:
        r = results[cond]
        avg = r["rank_sum"] / n_problems
        print(f"  {cond:>20}  {r['wins']:>6}/{n_problems}  {avg:>10.2f}")

    best = min(conditions, key=lambda c: results[c]["rank_sum"])
    print(f"\n  Best: {best} "
          f"(rank 1: {results[best]['wins']}/{n_problems}, "
          f"avg rank: {results[best]['rank_sum']/n_problems:.2f})")


if __name__ == "__main__":
    main()
