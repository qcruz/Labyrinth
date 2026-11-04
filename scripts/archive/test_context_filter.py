#!/usr/bin/env python3
"""Test decompose → optionState(filter) → submit pipeline.

Key metrics:
  - How often is the correct answer in the filtered candidates?
  - What rank is it?
  - What's the accuracy if we pick the top candidate vs AN pick?
"""

import sys, os, random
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


def decompose_pass_manual(wm, context_tokens, working_buffer):
    """Manually run combinatorial decompose (outside env)."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    if len(content) < 2:
        return context_tokens, working_buffer

    combos = list(combinations(content, 2))
    if len(content) >= 3:
        combos.extend(combinations(content, 3))
    if len(combos) > 30:
        combos = random.sample(combos, 30)

    exclude = set(context_tokens) | set(working_buffer) | set(ALL_CONTROL_TOKENS)
    new_tokens = []

    for combo in combos:
        try:
            pivots = wm.find_pivot_candidates(list(combo), k=3)
        except Exception:
            continue
        for token, score in pivots:
            if token not in exclude:
                new_tokens.append(token)
                exclude.add(token)
        if len(new_tokens) >= 5:
            break

    ctx = list(context_tokens) + new_tokens
    buf = list(working_buffer) + new_tokens
    return ctx, buf


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def filter_context_magnitude(wm, context_tokens, top_k=5):
    """Rank numeric tokens by raw WM signal magnitude."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    numeric = []
    seen = set()
    for t in content:
        if t.lstrip('-').isdigit() and t not in seen:
            numeric.append(t)
            seen.add(t)

    if len(numeric) < 2:
        return numeric, []

    opt_tokens = [[t] for t in numeric]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context_tokens)

    ranked = [(numeric[i], opt_t[i].norm().item()) for i in range(len(numeric))]
    ranked.sort(key=lambda x: -x[1])

    candidates = [t for t, mag in ranked[:top_k]]
    return candidates, ranked


def filter_context_an(wm, an, context_tokens, top_k=5):
    """Rank numeric tokens by AN logit scores (learned weighting)."""
    content = [t for t in context_tokens if t and t not in ALL_CONTROL_TOKENS]
    numeric = []
    seen = set()
    for t in content:
        if t.lstrip('-').isdigit() and t not in seen:
            numeric.append(t)
            seen.add(t)

    if len(numeric) < 2:
        return numeric, []

    opt_tokens = [[t] for t in numeric]
    ctx_t, opt_t = wm.get_compact_state_structured(
        opt_tokens, context_tokens=context_tokens)

    with torch.no_grad():
        logits, _ = an((ctx_t, opt_t))
        scores = logits.squeeze()
        if scores.dim() == 0:
            scores = scores.unsqueeze(0)

    ranked = [(numeric[i], scores[i].item()) for i in range(len(numeric))]
    ranked.sort(key=lambda x: -x[1])

    candidates = [t for t, score in ranked[:top_k]]
    return candidates, ranked


def train_d1_an(wm, an, n_episodes=25):
    """Quick D1 training to give AN learned signal weighting."""
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    env = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                               enabled_controls=["optionState", "submit"])
    env.set_tools(wm, an=an)

    for ep in range(n_episodes):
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

        # PPO update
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
                avg_loss = total_loss / total_n
                optimizer.zero_grad(); avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

        if ep % 5 == 0 or ep == n_episodes - 1:
            print(f"  D1 train ep {ep+1}/{n_episodes}")
    return an


def main():
    random.seed(42)
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    wm.register_control_tokens(ALL_CONTROL_TOKENS)

    # Build and train AN on D1 so it has learned signal weighting
    print("\nTraining AN on D1 (25 eps)...")
    an = build_an(wm)
    an = train_d1_an(wm, an, n_episodes=25)
    print("D1 training done.\n")

    env = EquivalenceProofEnv(difficulty=2, max_rounds=1, max_steps_per_round=15,
                               enabled_controls=["decompose", "optionState", "submit"])
    env.set_tools(wm)

    n_trials = 200

    for n_passes in [0, 1, 2, 3]:
        # Stats for each method
        mag_stats = {"top5": 0, "top1": 0, "rank_sum": 0, "rank_count": 0}
        an_stats = {"top5": 0, "top1": 0, "rank_sum": 0, "rank_count": 0}
        answer_in_context = 0

        for trial in range(n_trials):
            random.seed(trial + 500)
            env.reset()
            wm.reset_memory()

            context = list(env.context_tokens)
            correct_answer = env.correct_answer
            answer_str = str(correct_answer)
            working = list(env.working_buffer)

            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)

            ctx = list(context)
            buf = list(working)
            for _ in range(n_passes):
                ctx, buf = decompose_pass_manual(wm, ctx, buf)

            # Check if answer is in context
            content_tokens = [t for t in ctx if t not in ALL_CONTROL_TOKENS]
            if answer_str in content_tokens:
                answer_in_context += 1

            # Magnitude filter
            cands_mag, ranked_mag = filter_context_magnitude(wm, ctx, top_k=5)
            if answer_str in cands_mag:
                mag_stats["top5"] += 1
            if cands_mag and cands_mag[0] == answer_str:
                mag_stats["top1"] += 1
            for i, (t, _) in enumerate(ranked_mag):
                if t == answer_str:
                    mag_stats["rank_sum"] += i + 1
                    mag_stats["rank_count"] += 1
                    break

            # AN filter
            cands_an, ranked_an = filter_context_an(wm, an, ctx, top_k=5)
            if answer_str in cands_an:
                an_stats["top5"] += 1
            if cands_an and cands_an[0] == answer_str:
                an_stats["top1"] += 1
            for i, (t, _) in enumerate(ranked_an):
                if t == answer_str:
                    an_stats["rank_sum"] += i + 1
                    an_stats["rank_count"] += 1
                    break

        mag_avg = mag_stats["rank_sum"] / max(mag_stats["rank_count"], 1)
        an_avg = an_stats["rank_sum"] / max(an_stats["rank_count"], 1)
        print(f"\n  {n_passes} decompose passes ({n_trials} trials):")
        print(f"    Answer in context:       {answer_in_context:3d}/{n_trials} = {answer_in_context/n_trials:.1%}")
        print(f"    --- Magnitude filter ---")
        print(f"    Answer in top-5:         {mag_stats['top5']:3d}/{n_trials} = {mag_stats['top5']/n_trials:.1%}")
        print(f"    Answer is #1:            {mag_stats['top1']:3d}/{n_trials} = {mag_stats['top1']/n_trials:.1%}")
        print(f"    Avg rank when present:   {mag_avg:.1f} (of {mag_stats['rank_count']})")
        print(f"    --- AN logit filter ---")
        print(f"    Answer in top-5:         {an_stats['top5']:3d}/{n_trials} = {an_stats['top5']/n_trials:.1%}")
        print(f"    Answer is #1:            {an_stats['top1']:3d}/{n_trials} = {an_stats['top1']/n_trials:.1%}")
        print(f"    Avg rank when present:   {an_avg:.1f} (of {an_stats['rank_count']})")

    print("\nDone.")


if __name__ == "__main__":
    main()
