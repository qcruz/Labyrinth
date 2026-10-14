"""
Variable-Width Training Test — Train on mixed option counts.

Validates that a single AN trained with the structured (context, options)
format handles 2, 5, and variable (3-7) option environments simultaneously.

Conditions:
  A) Fixed-5 baseline: FactsQA + TokenMath (flat format, 5 options only)
  B) Structured-5: Same envs but using structured format (regression check)
  C) Mixed-width: TrueFalse(2) + FactsQA(5) + Ranking(3-7)
  D) Mixed-width + eval cross-width: Train mixed, eval on all widths

Metrics:
  - Per-env accuracy after training
  - Cross-width generalization: does training on 2-opt help 5-opt and vice versa?

Usage:
    python3 -u -m experiments.variable_width_test
    python3 -u -m experiments.variable_width_test --episodes 200
"""

import argparse
import json
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.true_false import TrueFalseEnv
from src.environments.ranking import RankingEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library


def build_wm(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = (list(starter_library("standard"))
            + list(facts_starter_library("standard")))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def build_an(wm):
    """Build AN with structured format support."""
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5),
        num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def train_episode_structured(wm, an, env):
    """Run one episode using structured (ctx, opts) format."""
    env.reset()
    wm.reset_memory()
    states_ctx, states_opts, actions, lps, vals, rews = [], [], [], [], [], []
    done = False

    while not done:
        tokens = env.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        context = env.get_context_tokens()
        options = env.get_option_tokens()

        ctx_t, opt_t = wm.get_compact_state_structured(
            options, context_tokens=context)

        with torch.no_grad():
            logits, value = an((ctx_t, opt_t))
            n_opts = logits.shape[0]
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

        states_ctx.append(ctx_t.clone())
        states_opts.append(opt_t.clone())
        actions.append(action.item())
        lps.append(dist.log_prob(action).item())
        vals.append(value.item())

        obs, reward, done, info = env.step(action.item())
        rews.append(reward)

    return states_ctx, states_opts, actions, lps, vals, rews


def train_episode_flat(wm, an, env):
    """Run one episode using flat format (backward compat)."""
    env.reset()
    wm.reset_memory()
    states, actions, lps, vals, rews = [], [], [], [], []
    done = False

    while not done:
        tokens = env.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        context = env.get_context_tokens()
        options = env.get_option_tokens()
        state = wm.get_compact_state_tensor(options, context_tokens=context)

        with torch.no_grad():
            logits, value = an(state)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

        states.append(state.clone())
        actions.append(action.item())
        lps.append(dist.log_prob(action).item())
        vals.append(value.item())

        obs, reward, done, info = env.step(action.item())
        rews.append(reward)

    return states, actions, lps, vals, rews


def ppo_update_flat(an, optimizer, all_s, all_a, all_lp, all_adv, all_ret):
    """PPO update with flat states (all same width)."""
    st = torch.stack(all_s)
    at = torch.tensor(all_a, dtype=torch.long)
    olp = torch.tensor(all_lp)
    advt = torch.tensor(all_adv)
    rt = torch.tensor(all_ret)
    advt = (advt - advt.mean()) / (advt.std() + 1e-8)

    for _ in range(4):
        logits, v = an(st)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        nlp = dist.log_prob(at)
        ent = dist.entropy().mean()
        ratio = torch.exp(nlp - olp)
        loss = (-torch.min(ratio * advt,
                          torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                + 0.5 * F.smooth_l1_loss(v, rt)
                - 0.05 * ent)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
        optimizer.step()


def ppo_update_structured(an, optimizer, episodes_data):
    """PPO update with structured states — handles variable widths.

    Each episode's steps may have different option counts, so we
    do per-step forward passes and accumulate the loss.
    """
    # Compute GAE for all episodes, collect per-step data
    all_steps = []
    for ctx_list, opt_list, actions, lps, vals, rews in episodes_data:
        if not rews:
            continue
        gae, nv = 0.0, 0.0
        advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae)
            rets.insert(0, gae + vals[t])
            nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctx_list[t], opt_list[t], actions[t],
                              lps[t], advs[t], rets[t]))

    if not all_steps:
        return

    # Group steps by option count for efficient batching
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]  # num options
        by_width.setdefault(n, []).append(step)

    # Normalize advantages globally
    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0

        for width, steps in by_width.items():
            # Batch all steps of the same width
            ctx_batch = torch.stack([s[0] for s in steps])
            opt_batch = torch.stack([s[1] for s in steps])
            act_batch = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_batch = torch.tensor([s[3] for s in steps])
            adv_batch = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_batch = torch.tensor([s[5] for s in steps])

            logits, v = an((ctx_batch, opt_batch))
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(act_batch)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp_batch)

            policy_loss = -torch.min(
                ratio * adv_batch,
                torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
            value_loss = F.smooth_l1_loss(v, ret_batch)

            batch_loss = policy_loss + 0.5 * value_loss - 0.05 * ent
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad()
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def eval_structured(wm, an, env, episodes=50) -> float:
    """Evaluate using structured format."""
    total_correct = 0
    total = 0
    for _ in range(episodes):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
        total_correct += info.get("accuracy", 0) * 100
        total += 1
    return total_correct / max(total, 1)


def eval_flat(wm, an, env, episodes=50) -> float:
    """Evaluate using flat format."""
    total_correct = 0
    total = 0
    for _ in range(episodes):
        env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
        total_correct += info.get("accuracy", 0) * 100
        total += 1
    return total_correct / max(total, 1)


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  VARIABLE-WIDTH TRAINING TEST")
    log(f"  {args.episodes} episodes per domain, seed={args.seed}")
    log("=" * 70)

    wm = build_wm(args.seed)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    results = {}

    # ── Condition A: Fixed-5 baseline (flat format) ──
    log(f"\n{'─' * 70}")
    log("  CONDITION A: Fixed-5 baseline (flat format)")
    log(f"{'─' * 70}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    an_a = build_an(wm)
    opt_a = torch.optim.Adam(an_a.parameters(), lr=3e-4)

    envs_a = [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2)]
    batch_size = 5

    for env in envs_a:
        for _ in range(args.episodes // batch_size):
            all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
            for _ in range(batch_size):
                states, actions, lps, vals, rews = train_episode_flat(wm, an_a, env)
                if not rews:
                    continue
                gae, nv = 0.0, 0.0
                advs, rets = [], []
                for t in reversed(range(len(rews))):
                    delta = rews[t] + 0.99 * nv - vals[t]
                    gae = delta + 0.99 * 0.95 * gae
                    advs.insert(0, gae)
                    rets.insert(0, gae + vals[t])
                    nv = vals[t]
                all_s.extend(states)
                all_a.extend(actions)
                all_lp.extend(lps)
                all_adv.extend(advs)
                all_ret.extend(rets)
            if all_s:
                ppo_update_flat(an_a, opt_a, all_s, all_a, all_lp, all_adv, all_ret)

    facts_a = eval_flat(wm, an_a, FactsQAEnv(difficulty=2))
    math_a = eval_flat(wm, an_a, TokenMathEnv(difficulty=2))
    log(f"  Facts: {facts_a:.1f}%  Math: {math_a:.1f}%")
    results["A"] = {"facts": facts_a, "math": math_a}

    # ── Condition B: Structured-5 (same envs, structured format) ──
    log(f"\n{'─' * 70}")
    log("  CONDITION B: Structured-5 (regression check)")
    log(f"{'─' * 70}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    an_b = build_an(wm)
    opt_b = torch.optim.Adam(an_b.parameters(), lr=3e-4)

    for env in [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2)]:
        for _ in range(args.episodes // batch_size):
            episodes_data = []
            for _ in range(batch_size):
                data = train_episode_structured(wm, an_b, env)
                episodes_data.append(data)
            ppo_update_structured(an_b, opt_b, episodes_data)

    facts_b = eval_structured(wm, an_b, FactsQAEnv(difficulty=2))
    math_b = eval_structured(wm, an_b, TokenMathEnv(difficulty=2))
    log(f"  Facts: {facts_b:.1f}%  Math: {math_b:.1f}%")
    delta_facts = facts_b - facts_a
    delta_math = math_b - math_a
    log(f"  Δ vs flat: Facts {delta_facts:+.1f}%  Math {delta_math:+.1f}%")
    results["B"] = {"facts": facts_b, "math": math_b,
                    "delta_facts": delta_facts, "delta_math": delta_math}

    # ── Condition C: Mixed-width training ──
    log(f"\n{'─' * 70}")
    log("  CONDITION C: Mixed-width (2-opt + 5-opt + 3-7-opt)")
    log(f"{'─' * 70}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    an_c = build_an(wm)
    opt_c = torch.optim.Adam(an_c.parameters(), lr=3e-4)

    envs_c = [
        TrueFalseEnv(difficulty=2),    # 2 options
        FactsQAEnv(difficulty=2),       # 5 options
        RankingEnv(difficulty=3),       # 3-7 options (variable per round!)
    ]

    for env in envs_c:
        for _ in range(args.episodes // batch_size):
            episodes_data = []
            for _ in range(batch_size):
                data = train_episode_structured(wm, an_c, env)
                episodes_data.append(data)
            ppo_update_structured(an_c, opt_c, episodes_data)

    tf_c = eval_structured(wm, an_c, TrueFalseEnv(difficulty=2))
    facts_c = eval_structured(wm, an_c, FactsQAEnv(difficulty=2))
    rank_c = eval_structured(wm, an_c, RankingEnv(difficulty=3))
    math_c = eval_structured(wm, an_c, TokenMathEnv(difficulty=2))
    log(f"  TrueFalse(2): {tf_c:.1f}%  Facts(5): {facts_c:.1f}%")
    log(f"  Ranking(3-7): {rank_c:.1f}%  Math(5,unseen): {math_c:.1f}%")
    results["C"] = {"true_false": tf_c, "facts": facts_c,
                    "ranking": rank_c, "math_transfer": math_c}

    # ── Condition D: Full mixed + cross-width eval ──
    log(f"\n{'─' * 70}")
    log("  CONDITION D: Full mixed + Math (4 domains)")
    log(f"{'─' * 70}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    an_d = build_an(wm)
    opt_d = torch.optim.Adam(an_d.parameters(), lr=3e-4)

    envs_d = [
        TrueFalseEnv(difficulty=2),
        FactsQAEnv(difficulty=2),
        RankingEnv(difficulty=3),
        TokenMathEnv(difficulty=2),
    ]

    for env in envs_d:
        for _ in range(args.episodes // batch_size):
            episodes_data = []
            for _ in range(batch_size):
                data = train_episode_structured(wm, an_d, env)
                episodes_data.append(data)
            ppo_update_structured(an_d, opt_d, episodes_data)

    tf_d = eval_structured(wm, an_d, TrueFalseEnv(difficulty=2))
    facts_d = eval_structured(wm, an_d, FactsQAEnv(difficulty=2))
    rank_d = eval_structured(wm, an_d, RankingEnv(difficulty=3))
    math_d = eval_structured(wm, an_d, TokenMathEnv(difficulty=2))
    log(f"  TrueFalse(2): {tf_d:.1f}%  Facts(5): {facts_d:.1f}%")
    log(f"  Ranking(3-7): {rank_d:.1f}%  Math(5): {math_d:.1f}%")
    results["D"] = {"true_false": tf_d, "facts": facts_d,
                    "ranking": rank_d, "math": math_d}

    # ── Summary ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY")
    log(f"{'═' * 70}")
    log(f"  {'Condition':<12} {'TF(2)':>8} {'Facts(5)':>10} {'Rank(3-7)':>10} {'Math(5)':>10}")
    log(f"  {'─' * 52}")
    log(f"  {'A: Flat-5':<12} {'—':>8} {results['A']['facts']:>9.1f}% {'—':>10} {results['A']['math']:>9.1f}%")
    log(f"  {'B: Struct-5':<12} {'—':>8} {results['B']['facts']:>9.1f}% {'—':>10} {results['B']['math']:>9.1f}%")
    log(f"  {'C: Mixed':<12} {results['C']['true_false']:>7.1f}% {results['C']['facts']:>9.1f}% {results['C']['ranking']:>9.1f}% {results['C']['math_transfer']:>9.1f}%")
    log(f"  {'D: Full':<12} {results['D']['true_false']:>7.1f}% {results['D']['facts']:>9.1f}% {results['D']['ranking']:>9.1f}% {results['D']['math']:>9.1f}%")

    regression = results['B']['facts'] - results['A']['facts']
    log(f"\n  Structured vs flat regression: {regression:+.1f}%")
    log(f"  Mixed-width cross-transfer (Math unseen in C): {results['C']['math_transfer']:.1f}%")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = "\n".join(transcript)
    for name in [f"variable_width_{ts}.txt", "latest_variable_width.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)
    with open(os.path.join(transcript_dir, f"variable_width_data_{ts}.json"), "w") as f:
        json.dump({"config": vars(args), "results": results}, f, indent=2)
    log(f"  Saved to experiments/transcripts/latest_variable_width.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
