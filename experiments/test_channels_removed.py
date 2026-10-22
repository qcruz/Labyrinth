"""
Phase 2 Proof of Concept — Channels Removed

Train AN with pre-computed WM channels zeroed out. The AN must learn
to use query tokens (query_direct, query_compare, query_sequence) as
its primary WM signal source.

Comparison:
  A) Full channels (13ch) + query tokens  — baseline
  B) Channels zeroed + query tokens       — proof of concept
  C) Channels zeroed, NO query tokens     — control (should be random)

Small scale: 30 eps, 3 core domains (FactsQA, TokenMath, Category).
~5 min runtime.
"""

import os
import sys
import time
import random
import types
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv


def log(msg):
    print(msg, flush=True)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    for seq in starter_library():
        wm.observe_sequence(seq)
    for seq in facts_starter_library():
        wm.observe_sequence(seq)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def patch_zero_channels(wm):
    """Zero all per-option channels. Context vector still populated."""
    original = wm.get_compact_state_structured.__func__

    def zeroed_compact_state(self, option_tokens=None, context_tokens=None):
        ctx, opts = original(self, option_tokens, context_tokens)
        opts = torch.zeros_like(opts)
        return ctx, opts

    wm.get_compact_state_structured = types.MethodType(zeroed_compact_state, wm)
    return original


def unpatch_channels(wm, original):
    wm.get_compact_state_structured = types.MethodType(original, wm)


def collect_episodes(wm, an, env, batch_size=5):
    """Collect episodes — same as train_leading_model."""
    all_steps = []
    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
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
        if not rews:
            continue
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
    return all_steps


def ppo_update(an, all_steps, optimizer, bce_weight=0.5):
    """PPO + BCE update — same as train_leading_model."""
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
                        - 0.05 * dist.entropy().mean())
            bce_loss = F.binary_cross_entropy(conf, corr_batch)
            batch_loss = ppo_loss + bce_weight * bce_loss
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)
        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def train_and_eval(wm, envs, n_eps=50, label=""):
    """Train fresh AN on envs, return per-domain accuracy."""
    an = TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=10,
        hidden_size=64, num_signals=wm.compact_num_signals(),
        context_size=wm.compact_context_size(),
        component_splits=wm.compact_component_splits())
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    n_rounds = n_eps // 5
    t_start = time.time()
    for rd in range(n_rounds):
        all_steps = []
        for name, env in envs:
            steps = collect_episodes(wm, an, env, batch_size=5)
            all_steps.extend(steps)
        ppo_update(an, all_steps, optimizer)
        if (rd + 1) % max(1, n_rounds // 3) == 0:
            log(f"    round {rd+1}/{n_rounds} ({time.time()-t_start:.0f}s)")

    # Evaluate
    an.eval()
    results = {}
    for name, env in envs:
        correct = total = 0
        for ep in range(30):
            env.reset(); wm.reset_memory(); done = False
            while not done:
                tokens = env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens, read_only=True)
                ctx_t, opt_t = wm.get_compact_state_structured(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                    action = F.softmax(logits, dim=-1).argmax().item()
                obs, reward, done, info = env.step(action)
                if "content_selected" in info:
                    total += 1
                    if info.get("correct"):
                        correct += 1
        acc = correct / max(total, 1)
        results[name] = acc

    mean_acc = sum(results.values()) / len(results)
    log(f"  {label:>35s}: mean={mean_acc:.1%}  " +
        "  ".join(f"{k}={v:.0%}" for k, v in results.items()))
    return results


def make_envs(wm, enabled_controls):
    envs = [
        ("Facts", FactsQAEnv(difficulty=1)),
        ("Math", TokenMathEnv(difficulty=1)),
        ("Category", CategoryMembershipEnv(difficulty=1)),
    ]
    for name, env in envs:
        env.set_tools(wm)
        env._enabled_controls = set(enabled_controls) if enabled_controls else None
    return envs


def main():
    log("=" * 70)
    log("  PHASE 2 PROOF OF CONCEPT — CHANNELS REMOVED")
    log("=" * 70)

    random.seed(42); torch.manual_seed(42)

    log("\nBuilding WM...")
    wm = build_wm()

    N_EPS = 30

    # ── A) Full channels, no query tokens (baseline) ──
    log(f"\n{'─' * 70}")
    log(f"  A) Full 13ch channels, standard controls ({N_EPS} eps)")
    log(f"{'─' * 70}")
    std_controls = {"optionState", "retrieve"}
    envs_a = make_envs(wm, std_controls)
    t0 = time.time()
    results_a = train_and_eval(wm, envs_a, N_EPS, "Full channels (baseline)")
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── B) Channels zeroed + query tokens ──
    log(f"\n{'─' * 70}")
    log(f"  B) Channels ZEROED + query tokens ({N_EPS} eps)")
    log(f"{'─' * 70}")
    random.seed(42); torch.manual_seed(42)
    orig = patch_zero_channels(wm)
    query_controls = {"optionState", "retrieve", "query_direct",
                      "query_compare", "query_sequence"}
    envs_b = make_envs(wm, query_controls)
    t0 = time.time()
    results_b = train_and_eval(wm, envs_b, N_EPS, "Zeroed channels + queries")
    unpatch_channels(wm, orig)
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── C) Channels zeroed, NO query tokens (control) ──
    log(f"\n{'─' * 70}")
    log(f"  C) Channels ZEROED, NO query tokens ({N_EPS} eps)")
    log(f"{'─' * 70}")
    random.seed(42); torch.manual_seed(42)
    orig = patch_zero_channels(wm)
    no_query_controls = {"optionState", "retrieve"}
    envs_c = make_envs(wm, no_query_controls)
    t0 = time.time()
    results_c = train_and_eval(wm, envs_c, N_EPS, "Zeroed channels, no queries")
    unpatch_channels(wm, orig)
    log(f"  Time: {time.time() - t0:.1f}s")

    # ── Summary ──
    log(f"\n{'=' * 70}")
    log(f"  SUMMARY")
    log(f"{'=' * 70}")
    log(f"  {'Condition':<38s} {'Facts':>6s} {'Math':>6s} {'Cat':>6s} {'Mean':>6s}")
    log(f"  {'─' * 58}")
    for label, r in [
        ("A) Full channels (baseline)", results_a),
        ("B) Zeroed channels + queries", results_b),
        ("C) Zeroed channels, no queries", results_c),
    ]:
        mean = sum(r.values()) / len(r)
        log(f"  {label:<38s} {r['Facts']:>5.0%} {r['Math']:>5.0%} "
            f"{r['Category']:>5.0%} {mean:>5.0%}")

    b_mean = sum(results_b.values()) / 3
    c_mean = sum(results_c.values()) / 3
    log(f"\n  B vs C delta (query token lift): {b_mean - c_mean:+.1%}")
    log(f"  Random baseline: ~20%")
    log(f"{'=' * 70}")


if __name__ == "__main__":
    main()
