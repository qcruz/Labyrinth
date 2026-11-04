#!/usr/bin/env python3
"""Detailed step-by-step trace of D2 decompose problems.

For each problem, shows:
  1. Initial context and correct answer
  2. What decompose surfaces (all pivots, which are new)
  3. What optionState sees (all numeric candidates, their WM signals)
  4. AN forward pass on candidates: per-option logits, confidence
  5. What submit picks and whether it's correct
  6. Full context buffer at each stage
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


def train_d1(wm, an, n_eps=25):
    """Quick D1 training."""
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    env = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                               enabled_controls=["optionState", "submit"])
    env.set_tools(wm, an=an)

    for ep in range(n_eps):
        steps = []
        for _ in range(10):
            env.reset(); wm.reset_memory(); done = False
            ctxs, opts_list, actions, lps, vals, rews = [], [], [], [], [], []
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
                rews.append(reward)
            if not rews:
                continue
            gae, nv = 0.0, 0.0; advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
            for t in range(len(rews)):
                steps.append((ctxs[t], opts_list[t], actions[t], lps[t], advs[t], rets[t]))

        by_width = {}
        for s in steps:
            n = s[1].shape[0]
            by_width.setdefault(n, []).append(s)
        all_advs = torch.tensor([s[4] for s in steps])
        adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8
        for _ in range(4):
            total_loss = torch.tensor(0.0); total_n = 0
            for width, ws in by_width.items():
                ctx_b = torch.stack([s[0] for s in ws])
                opt_b = torch.stack([s[1] for s in ws])
                act_b = torch.tensor([s[2] for s in ws], dtype=torch.long)
                olp_b = torch.tensor([s[3] for s in ws])
                adv_b = (torch.tensor([s[4] for s in ws]) - adv_mean) / adv_std
                ret_b = torch.tensor([s[5] for s in ws])
                logits, v = an((ctx_b, opt_b))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                nlp = dist.log_prob(act_b)
                ratio = torch.exp(nlp - olp_b)
                loss = (-torch.min(ratio * adv_b,
                                   torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_b)
                        - 0.1 * dist.entropy().mean())
                total_loss = total_loss + loss * len(ws); total_n += len(ws)
            if total_n > 0:
                avg = total_loss / total_n
                optimizer.zero_grad(); avg.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()
        if ep % 10 == 0 or ep == n_eps - 1:
            print(f"  D1 ep {ep+1}/{n_eps}")


def trace_problem(wm, an, seed):
    """Full step trace of one D2 problem through decompose→optionState→submit."""
    from itertools import combinations
    random.seed(seed)

    env = EquivalenceProofEnv(difficulty=2, max_rounds=1, max_steps_per_round=15,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm, an=an)
    env.reset()
    wm.reset_memory()

    context = list(env.context_tokens)
    correct_answer = env.correct_answer
    answer_str = str(correct_answer)
    intermediate = env._intermediate_value
    options = list(env._answer_options)

    tokens = env.get_problem_tokens()
    if tokens:
        wm.observe_tokens(tokens, read_only=True)

    print(f"\n{'='*80}")
    print(f"PROBLEM (seed={seed})")
    print(f"  Context: {context}")
    print(f"  Correct answer: {correct_answer} (intermediate: {intermediate})")
    print(f"  Predefined options: {options}")

    # ── STEP 1: Initial AN view of control tokens ──
    print(f"\n{'─'*60}")
    print(f"STEP 1: AN sees control token options")
    ctrl_opts = env.get_option_tokens()
    ctrl_ctx = env.get_context_tokens()
    print(f"  Control options: {ctrl_opts}")
    print(f"  Context for AN: {ctrl_ctx}")

    ctx_t, opt_t = wm.get_compact_state_structured(ctrl_opts, context_tokens=ctrl_ctx)
    with torch.no_grad():
        logits, value, conf = an.forward_with_confidence((ctx_t, opt_t))
        probs = F.softmax(logits, dim=-1)

    ctrl_names = [tok[0] if tok else "?" for tok in ctrl_opts]
    print(f"  AN logits:  {' '.join(f'{ctrl_names[i]}={logits[i]:.3f}' for i in range(len(ctrl_names)))}")
    print(f"  AN probs:   {' '.join(f'{ctrl_names[i]}={probs[i]:.3f}' for i in range(len(ctrl_names)))}")
    print(f"  AN value:   {value.item():.3f}")
    print(f"  AN confidence: {conf.item():.3f}")
    print(f"  AN would pick: {ctrl_names[logits.argmax().item()]}")

    # ── STEP 2: Simulate decompose ──
    print(f"\n{'─'*60}")
    print(f"STEP 2: DECOMPOSE (combinatorial)")
    content = [t for t in context if t and t not in ALL_CONTROL_TOKENS]
    print(f"  Content tokens: {content}")

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    print(f"  Total combinations: {len(combos)} (pairs + triples)")
    if len(combos) > 60:
        combos = random.sample(combos, 60)
        print(f"  Sampled down to: {len(combos)}")

    exclude = set(context) | set(ALL_CONTROL_TOKENS)
    all_pivots = []
    new_tokens = []

    for combo in combos:
        try:
            pivots = wm.find_pivot_candidates(list(combo), k=5)
        except Exception:
            continue
        for token, score in pivots:
            all_pivots.append((token, score, list(combo)))
            if token not in exclude:
                new_tokens.append((token, score, list(combo)))
                exclude.add(token)
        if len(new_tokens) >= 10:
            break

    print(f"\n  All pivots found ({len(all_pivots)}):")
    for t, s, c in all_pivots[:20]:
        combo_str = " + ".join(c)
        marker = ""
        if t == answer_str:
            marker = " <<< ANSWER"
        elif str(intermediate) is not None and t == str(intermediate):
            marker = " <<< INTERMEDIATE"
        already = "(already in ctx)" if t in set(context) else "(NEW)"
        print(f"    [{combo_str}] → {t} ({s:.3f}) {already}{marker}")

    print(f"\n  New tokens added ({len(new_tokens)}):")
    for t, s, c in new_tokens:
        combo_str = " + ".join(c)
        marker = ""
        if t == answer_str:
            marker = " <<< ANSWER"
        elif str(intermediate) is not None and t == str(intermediate):
            marker = " <<< INTERMEDIATE"
        print(f"    [{combo_str}] → {t} ({s:.3f}){marker}")

    enriched_context = list(context) + [t for t, s, c in new_tokens]
    print(f"\n  Enriched context: {enriched_context}")
    print(f"  Answer '{answer_str}' in enriched context: {answer_str in enriched_context}")

    # ── STEP 3: optionState — filter numeric tokens ──
    print(f"\n{'─'*60}")
    print(f"STEP 3: OPTIONSTATE (context filter)")

    numeric = []
    seen = set()
    for t in enriched_context:
        if t and t not in ALL_CONTROL_TOKENS and t.lstrip('-').isdigit() and t not in seen:
            numeric.append(t)
            seen.add(t)

    print(f"  Numeric tokens in context: {numeric} ({len(numeric)} total)")
    print(f"  Answer '{answer_str}' in numeric list: {answer_str in numeric}")

    if len(numeric) >= 2:
        # Get WM signals for each
        opt_tokens = [[t] for t in numeric]
        ctx_t, opt_t = wm.get_compact_state_structured(
            opt_tokens, context_tokens=enriched_context)

        # Show WM signal per token
        ch_names = ["blend", "recncy", "freq", "edge_w", "neigh", "mhop",
                    "pivot", "actsp", "conf", "decay", "ndeg", "prank",
                    "seqco", "ctrlid"]

        print(f"\n  WM signals per candidate:")
        print(f"  {'Token':>8}  {'magnitude':>9}  {'blend':>6} {'neigh':>6} {'pivot':>6} {'seqco':>6}  note")
        for i, tok in enumerate(numeric):
            sig = opt_t[i]
            mag = sig.norm().item()
            blend = sig[0].item()
            neigh = sig[4].item() if sig.shape[0] > 4 else 0
            pivot = sig[6].item() if sig.shape[0] > 6 else 0
            seqco = sig[12].item() if sig.shape[0] > 12 else 0
            note = " << ANSWER" if tok == answer_str else ""
            print(f"  {tok:>8}  {mag:9.4f}  {blend:6.3f} {neigh:6.3f} {pivot:6.3f} {seqco:6.3f}  {note}")

        # Show AN forward pass on these candidates
        print(f"\n  AN forward pass on {len(numeric)} candidates:")
        with torch.no_grad():
            logits, value, conf = an.forward_with_confidence((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)

        print(f"  AN confidence (global): {conf.item():.3f}")
        print(f"  AN value: {value.item():.3f}")
        print(f"\n  {'Token':>8}  {'logit':>8}  {'prob':>8}  {'rank':>4}  note")

        # Sort by logit for ranking
        indexed = [(numeric[i], logits[i].item(), probs[i].item()) for i in range(len(numeric))]
        indexed.sort(key=lambda x: -x[1])

        for rank, (tok, logit, prob) in enumerate(indexed):
            note = " << ANSWER" if tok == answer_str else ""
            picked = " << PICKED" if rank == 0 else ""
            print(f"  {tok:>8}  {logit:8.3f}  {prob:8.4f}  #{rank+1:>3}{note}{picked}")

        # What would the AN submit?
        picked_idx = logits.argmax().item()
        picked_token = numeric[picked_idx]
        print(f"\n  AN would submit: '{picked_token}' (correct: '{answer_str}') "
              f"→ {'CORRECT' if picked_token == answer_str else 'WRONG'}")

        # Find answer rank
        answer_rank = next((r+1 for r, (t, _, _) in enumerate(indexed) if t == answer_str), -1)
        if answer_rank > 0:
            print(f"  Answer rank: #{answer_rank} of {len(numeric)}")
        else:
            print(f"  Answer NOT in candidates")

        # ── STEP 4: Ablation-based per-token confidence ──
        print(f"\n{'─'*60}")
        print(f"STEP 4: ABLATION CONFIDENCE (leave-one-out)")
        print(f"  Baseline confidence (all {len(numeric)} tokens): {conf.item():.4f}")

        ablation_results = []
        for drop_idx in range(len(numeric)):
            # Build candidate list with one token removed
            remaining = [t for i, t in enumerate(numeric) if i != drop_idx]
            if len(remaining) < 1:
                continue
            abl_opt_tokens = [[t] for t in remaining]
            abl_ctx_t, abl_opt_t = wm.get_compact_state_structured(
                abl_opt_tokens, context_tokens=enriched_context)
            with torch.no_grad():
                abl_logits, abl_value, abl_conf = an.forward_with_confidence(
                    (abl_ctx_t, abl_opt_t))
            delta = conf.item() - abl_conf.item()
            ablation_results.append((numeric[drop_idx], delta, abl_conf.item()))

        # Sort by delta (most positive = removing hurts confidence most = most important)
        ablation_results.sort(key=lambda x: -x[1])

        print(f"\n  {'Token':>8}  {'delta_conf':>10}  {'conf_without':>12}  {'interpretation':>20}")
        for tok, delta, conf_without in ablation_results:
            note = ""
            if tok == answer_str:
                note = "<< ANSWER"
            if delta > 0.005:
                interp = "supports confidence"
            elif delta < -0.005:
                interp = "hurts confidence"
            else:
                interp = "negligible"
            print(f"  {tok:>8}  {delta:>+10.4f}  {conf_without:12.4f}  {interp:>20}  {note}")

        # Also show: what does the AN pick when ONLY the answer is available?
        if answer_str in numeric:
            print(f"\n  Single-token test: AN confidence when only '{answer_str}' is an option:")
            solo_ctx_t, solo_opt_t = wm.get_compact_state_structured(
                [[answer_str]], context_tokens=enriched_context)
            with torch.no_grad():
                solo_logits, solo_value, solo_conf = an.forward_with_confidence(
                    (solo_ctx_t, solo_opt_t))
            print(f"    Confidence: {solo_conf.item():.4f}  Value: {solo_value.item():.3f}")

    print(f"\n{'─'*60}")


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    wm.register_control_tokens(ALL_CONTROL_TOKENS)

    print("\nTraining AN on D1 (25 eps)...")
    an = build_an(wm)
    train_d1(wm, an, n_eps=25)
    print("D1 training done.\n")

    # Trace 10 problems
    for seed in range(500, 510):
        trace_problem(wm, an, seed)

    print(f"\n{'='*80}")
    print("Done.")


if __name__ == "__main__":
    main()
