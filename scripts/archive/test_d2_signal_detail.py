#!/usr/bin/env python3
"""Detailed D2 signal diagnostic.

For each problem, show:
  1. Original context (before decompose)
  2. Context after each decompose pass
  3. For the 5 answer options: full WM channel signals, policy logits, confidence
     - At baseline (no decompose)
     - After 1 decompose pass
     - After 2 decompose passes
  4. Whether the correct answer gets stronger or weaker signal after decompose

Goal: understand exactly how decompose-enriched context affects WM signal
discriminability on the predefined answer options.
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


def decompose_pass(wm, context_tokens, working_buffer):
    """One pass of combinatorial decompose. Returns enriched context + new tokens."""
    from itertools import combinations
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return list(context_tokens), list(working_buffer), []

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    if len(combos) > 60:
        combos = random.sample(combos, 60)

    exclude = set(context_tokens) | set(working_buffer) | set(ALL_CONTROL_TOKENS)
    new_tokens = []

    for combo in combos:
        try:
            pivots = wm.find_pivot_candidates(list(combo), k=5)
        except Exception:
            continue
        for token, score in pivots:
            if token not in exclude:
                new_tokens.append((token, score, list(combo)))
                exclude.add(token)
        if len(new_tokens) >= 10:
            break

    added = [t for t, s, c in new_tokens]
    ctx = list(context_tokens) + added
    buf = list(working_buffer) + added
    return ctx, buf, new_tokens


def get_signals(wm, an, context_tokens, answer_options):
    """Get WM signals, AN logits, and confidence for each answer option."""
    opt_tokens = [[t] for t in answer_options]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context_tokens)

    with torch.no_grad():
        logits, value = an((ctx_t, opt_t))
        probs = F.softmax(logits, dim=-1)
        conf = an.last_confidence

    results = []
    for i, opt in enumerate(answer_options):
        results.append({
            "option": opt,
            "channels": opt_t[i].tolist(),
            "logit": logits[i].item(),
            "prob": probs[i].item(),
            "confidence": conf[i].item() if conf.dim() > 0 else conf.item(),
        })
    return results, ctx_t, opt_t


def print_option_table(label, results, correct_idx, channel_names):
    """Print formatted table of option signals."""
    print(f"\n  {label}:")

    # Header
    ch_header = "  ".join(f"{n:>6}" for n in channel_names)
    print(f"    {'Opt':>6}  {ch_header}  {'logit':>7} {'prob':>6} {'conf':>6}")
    print(f"    {'-'*6}  {'-'*len(ch_header)}  {'-'*7} {'-'*6} {'-'*6}")

    for i, r in enumerate(results):
        marker = " <<<" if i == correct_idx else ""
        ch_vals = "  ".join(f"{v:6.3f}" for v in r["channels"])
        print(f"    {r['option']:>6}  {ch_vals}  {r['logit']:>7.3f} {r['prob']:>5.1%} {r['confidence']:>5.3f}{marker}")

    # Summary
    correct_logit = results[correct_idx]["logit"]
    other_logits = [r["logit"] for i, r in enumerate(results) if i != correct_idx]
    max_other = max(other_logits)
    margin = correct_logit - max_other
    correct_rank = sum(1 for r in results if r["logit"] > correct_logit) + 1
    print(f"    Correct rank: {correct_rank}/5  margin: {margin:+.3f}")


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Train AN briefly on D1 so it has some signal reading ability
    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    from src.environments.equivalence_proof import EquivalenceProofEnv as EPE
    env_d1 = EPE(difficulty=1, max_rounds=20, max_steps_per_round=4,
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
        # Quick PPO update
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

    # Channel names for display
    ch_names = ["blend", "decay", "ndeg", "eaff", "prank",
                "novlp", "recnc", "posit", "pivot", "multi",
                "absaf", "ofam", "prec", "sqco"]
    # Truncate to actual channel count
    n_ch = wm.compact_num_signals()
    ch_names = ch_names[:n_ch]

    # Now run D2 problems with detailed signal comparison
    class OneHopOnly(EquivalenceProofEnv):
        def _new_question(self):
            self.steps_this_round = 0
            self._intermediate_value = None
            self._intermediate_found = False
            self._decompose_count = 0
            self._is_true_false = False
            self._generate_one_hop()

    env_d2 = OneHopOnly(difficulty=2, max_rounds=1, max_steps_per_round=10,
                         enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    n_problems = 15
    baseline_wins = 0
    decompose1_wins = 0
    decompose2_wins = 0
    baseline_rank_sum = 0
    d1_rank_sum = 0
    d2_rank_sum = 0

    for trial in range(n_problems):
        random.seed(trial + 200)
        env_d2.reset()
        wm.reset_memory()

        context = list(env_d2.context_tokens)
        options = list(env_d2._answer_options)
        correct_idx = env_d2._answer_correct_idx
        correct_answer = env_d2.correct_answer
        intermediate = env_d2._intermediate_value
        working = list(env_d2.working_buffer)

        tokens = env_d2.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        print(f"{'='*100}")
        print(f"Problem {trial+1}: {' '.join(context)}")
        print(f"  Answer: {correct_answer} (idx {correct_idx})  Intermediate: {intermediate}")
        print(f"  Options: {options}")

        # Baseline signals
        base_results, _, _ = get_signals(wm, an, context, options)
        print_option_table("BASELINE (no decompose)", base_results, correct_idx, ch_names)
        base_rank = sum(1 for r in base_results if r["logit"] > base_results[correct_idx]["logit"]) + 1

        # Decompose pass 1
        ctx1, buf1, new1 = decompose_pass(wm, context, working)
        added1 = [t for t, s, c in new1]
        inter_in_1 = str(intermediate) in added1 if intermediate else False
        answer_in_1 = str(correct_answer) in added1
        print(f"\n  Decompose pass 1: +{len(added1)} tokens: {added1}")
        if inter_in_1:
            print(f"    >>> Intermediate {intermediate} FOUND")
        if answer_in_1:
            print(f"    >>> Answer {correct_answer} FOUND")

        d1_results, _, _ = get_signals(wm, an, ctx1, options)
        print_option_table("AFTER DECOMPOSE x1", d1_results, correct_idx, ch_names)
        d1_rank = sum(1 for r in d1_results if r["logit"] > d1_results[correct_idx]["logit"]) + 1

        # Decompose pass 2
        ctx2, buf2, new2 = decompose_pass(wm, ctx1, buf1)
        added2 = [t for t, s, c in new2]
        inter_in_2 = str(intermediate) in added2 if intermediate else False
        answer_in_2 = str(correct_answer) in added2
        print(f"\n  Decompose pass 2: +{len(added2)} tokens: {added2}")
        if inter_in_2:
            print(f"    >>> Intermediate {intermediate} FOUND in pass 2")
        if answer_in_2:
            print(f"    >>> Answer {correct_answer} FOUND in pass 2")

        d2_results, _, _ = get_signals(wm, an, ctx2, options)
        print_option_table("AFTER DECOMPOSE x2", d2_results, correct_idx, ch_names)
        d2_rank = sum(1 for r in d2_results if r["logit"] > d2_results[correct_idx]["logit"]) + 1

        # Track
        if base_rank == 1: baseline_wins += 1
        if d1_rank == 1: decompose1_wins += 1
        if d2_rank == 1: decompose2_wins += 1
        baseline_rank_sum += base_rank
        d1_rank_sum += d1_rank
        d2_rank_sum += d2_rank

        # Per-channel delta summary
        print(f"\n  Channel deltas (correct option, decompose x1 - baseline):")
        deltas = []
        for ch_i, ch_name in enumerate(ch_names):
            base_val = base_results[correct_idx]["channels"][ch_i]
            d1_val = d1_results[correct_idx]["channels"][ch_i]
            delta = d1_val - base_val
            deltas.append((ch_name, delta, base_val, d1_val))
        pos = [(n, d, b, a) for n, d, b, a in deltas if d > 0.001]
        neg = [(n, d, b, a) for n, d, b, a in deltas if d < -0.001]
        if pos:
            print(f"    Improved: {', '.join(f'{n}({d:+.3f})' for n, d, _, _ in pos)}")
        if neg:
            print(f"    Degraded: {', '.join(f'{n}({d:+.3f})' for n, d, _, _ in neg)}")
        if not pos and not neg:
            print(f"    No change")

    print(f"\n{'='*100}")
    print(f"SUMMARY ({n_problems} problems)")
    print(f"{'='*100}")
    print(f"  Correct at rank 1:  baseline={baseline_wins}  +1decompose={decompose1_wins}  +2decompose={decompose2_wins}")
    print(f"  Avg correct rank:   baseline={baseline_rank_sum/n_problems:.2f}  "
          f"+1decompose={d1_rank_sum/n_problems:.2f}  +2decompose={d2_rank_sum/n_problems:.2f}")


if __name__ == "__main__":
    main()
