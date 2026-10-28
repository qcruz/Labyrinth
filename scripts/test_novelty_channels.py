#!/usr/bin/env python3
"""Test novelty head trained on inverse context-option familiarity.

Novelty target per option = 1 - mean(neighbor_overlap, edge_recency,
multihop_recency, familiarity, seq_cooccurrence). These 5 channels
capture "have I seen this context+option combination before?" — their
inverse is novelty.

Trains across all domains (small scale) and compares novelty-trained
vs baseline on accuracy and novelty prediction quality.
"""

import sys, os, random, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.token_math import TokenMathEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.exploration import ExplorationEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences,
)

# Novelty-relevant channel indices in the option tensor (N, 13)
# 5=neighbor_overlap, 6=edge_recency, 7=multihop_recency, 11=familiarity, 12=seq_cooc
NOVELTY_CHANNELS = [5, 6, 7, 11, 12]


def compute_novelty_targets(option_tensor: torch.Tensor) -> torch.Tensor:
    """Compute per-option novelty from WM channel signals.

    novelty = 1 - mean(familiarity channels)
    Returns tensor of shape (N,) with values in [0, 1].
    """
    if option_tensor is None or option_tensor.dim() < 2:
        return None
    # option_tensor shape: (N, 13+) — extract familiarity channels
    n_channels = option_tensor.shape[-1]
    valid_channels = [c for c in NOVELTY_CHANNELS if c < n_channels]
    if not valid_channels:
        return None
    familiarity = option_tensor[:, valid_channels].mean(dim=-1)
    novelty = 1.0 - familiarity.clamp(0.0, 1.0)
    return novelty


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


def make_domains(wm, an):
    """Create a small set of diverse domains."""
    domains = []

    # Math (D1 + D2)
    env = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=6)
    env.set_tools(wm, an=an)
    domains.append(("MathD1", env))

    env2 = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=8)
    env2.set_tools(wm, an=an)
    domains.append(("MathD2", env2))

    # Facts
    facts_env = FactsQAEnv(difficulty=1)
    facts_env.set_tools(wm, an=an)
    domains.append(("Facts", facts_env))

    # Category
    cat_env = CategoryMembershipEnv(difficulty=1)
    cat_env.set_tools(wm, an=an)
    domains.append(("Category", cat_env))

    # Sequence
    seq_env = SequenceCompletionEnv(difficulty=1)
    seq_env.set_tools(wm, an=an)
    domains.append(("Sequence", seq_env))

    # TokenMath
    tm_env = TokenMathEnv(difficulty=1)
    tm_env.set_tools(wm, an=an)
    domains.append(("TokenMath", tm_env))

    # TextPred
    tp_env = TextPredictionEnv(difficulty=1)
    tp_env.set_tools(wm, an=an)
    domains.append(("TextPred", tp_env))

    # Exploration
    exp_env = ExplorationEnv(max_steps=20)
    exp_env.set_tools(wm, an=an)
    domains.append(("Explore", exp_env))

    return domains


def collect_episodes(wm, an, env, batch_size=3, track_novelty=True):
    """Collect episodes with optional per-step novelty targets.

    Returns (all_steps, accuracy, control_counts, novelty_data).
    novelty_data: list of (step_idx, novelty_targets_tensor) for steps with options.
    """
    all_steps = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    novelty_data = []  # (global_step_idx, novelty_targets_tensor)

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []
        ep_novelty = []  # per-step: novelty_targets or None

        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())

            # Compute novelty targets from option tensor channels
            if track_novelty and opt_t is not None:
                nov_targets = compute_novelty_targets(opt_t)
            else:
                nov_targets = None

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()

            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)

            if "control" in info:
                control_counts[info["control"]] += 1

            ep_novelty.append(nov_targets)

            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1

            # Content selection sub-step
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

        # Insert content steps
        for ins_idx, c_ctx, c_opts, c_act, c_lp, c_val, c_ci in reversed(content_steps):
            pos = ins_idx + 1
            ctxs.insert(pos, c_ctx); opts_list.insert(pos, c_opts)
            actions.insert(pos, c_act); lps.insert(pos, c_lp)
            vals.insert(pos, c_val); rews.insert(pos, rews[ins_idx])
            corrects.insert(pos, 1.0 if c_act == c_ci else 0.0)
            ep_novelty.insert(pos, None)  # no novelty target for content steps

        # GAE
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]

        base_idx = len(all_steps)
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
            if ep_novelty[t] is not None:
                novelty_data.append((base_idx + t, ep_novelty[t]))

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, control_counts, novelty_data


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               novelty_data=None, novelty_coeff=0.3):
    """PPO update with optional novelty head MSE training."""
    if not all_steps:
        return 0.0

    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    # Build novelty lookup: global_step_idx -> novelty_targets_tensor
    novelty_lookup = {}
    if novelty_data:
        for global_idx, targets in novelty_data:
            novelty_lookup[global_idx] = targets

    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    total_nov_loss = 0.0
    nov_count = 0

    for _ in range(2):
        total_loss = torch.tensor(0.0); total_steps = 0

        # Track global indices per width group
        # Build mapping: step identity -> global index
        step_global = {id(s): i for i, s in enumerate(all_steps)}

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
            novelty_pred = an.last_novelty  # [batch, num_options]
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

            # Novelty MSE: compare predicted novelty with channel-derived targets
            if novelty_data and novelty_pred.dim() > 1:
                nov_preds = []
                nov_targs = []
                for bi, step in enumerate(steps):
                    gidx = step_global.get(id(step))
                    if gidx is not None and gidx in novelty_lookup:
                        target = novelty_lookup[gidx]
                        # Target shape should match prediction width
                        if target.shape[0] == novelty_pred.shape[1]:
                            nov_preds.append(novelty_pred[bi])
                            nov_targs.append(target)

                if nov_preds:
                    pred_t = torch.stack(nov_preds)
                    targ_t = torch.stack(nov_targs)
                    nov_loss = F.mse_loss(pred_t, targ_t)
                    batch_loss = batch_loss + novelty_coeff * nov_loss
                    total_nov_loss += nov_loss.item() * len(nov_preds)
                    nov_count += len(nov_preds)

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    return total_nov_loss / max(nov_count, 1)


def fmt_controls(counts):
    total = sum(counts.values())
    if total == 0:
        return "(none)"
    parts = []
    for c in sorted(counts.keys()):
        parts.append(f"{c}={counts[c]/total*100:.0f}%")
    return " ".join(parts)


def evaluate_novelty_quality(an, wm, domains, num_episodes=2):
    """Check novelty head prediction quality: correlation with targets."""
    all_pred = []
    all_targ = []

    for name, env in domains:
        for _ in range(num_episodes):
            env.reset(); wm.reset_memory(); done = False
            steps = 0
            while not done and steps < 20:
                tokens = env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens, read_only=True)
                ctx_t, opt_t = wm.get_compact_state_structured(
                    env.get_option_tokens(), context_tokens=env.get_context_tokens())

                if opt_t is not None:
                    targets = compute_novelty_targets(opt_t)
                    with torch.no_grad():
                        _, _ = an((ctx_t, opt_t))
                        preds = an.last_novelty

                    if targets is not None and preds is not None:
                        all_pred.append(preds.detach())
                        all_targ.append(targets.detach())

                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                    action = logits.argmax().item()
                _, _, done, _ = env.step(action)
                steps += 1

    if not all_pred:
        return 0.0, 0.0, 0.0

    pred_flat = torch.cat(all_pred)
    targ_flat = torch.cat(all_targ)
    mse = F.mse_loss(pred_flat, targ_flat).item()

    # Correlation
    if pred_flat.std() > 1e-6 and targ_flat.std() > 1e-6:
        corr = torch.corrcoef(torch.stack([pred_flat, targ_flat]))[0, 1].item()
    else:
        corr = 0.0

    # Per-option spread: do different options get different novelty scores?
    spread = pred_flat.std().item()

    return mse, corr, spread


def main():
    random.seed(42); torch.manual_seed(42)
    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    NUM_EPS = 20
    BATCH = 3

    # ── Baseline: no novelty training ──
    print(f"\n{'='*60}")
    print("BASELINE (no novelty head training)")
    print(f"{'='*60}")
    random.seed(42); torch.manual_seed(42)
    an_base = build_an(wm)
    domains_base = make_domains(wm, an_base)
    opt_base = torch.optim.Adam(an_base.parameters(), lr=5e-4)

    domain_accs_base = defaultdict(list)
    t0 = time.time()

    for ep in range(NUM_EPS):
        for name, env in domains_base:
            steps, acc, counts, _ = collect_episodes(
                wm, an_base, env, batch_size=BATCH, track_novelty=False)
            ppo_update(an_base, steps, opt_base,
                       entropy_coeff=0.12 if ep < 10 else 0.06)
            domain_accs_base[name].append(acc)

        if ep % 5 == 0 or ep == NUM_EPS - 1:
            summary = "  ".join(f"{n}={domain_accs_base[n][-1]:.0%}"
                                for n, _ in domains_base)
            print(f"  ep {ep+1:3d}: {summary}")

    base_time = time.time() - t0
    print(f"  Time: {base_time:.1f}s")

    # Evaluate novelty prediction (untrained head)
    mse, corr, spread = evaluate_novelty_quality(an_base, wm, domains_base)
    print(f"  Novelty (untrained): MSE={mse:.4f}  corr={corr:.3f}  spread={spread:.4f}")

    # ── With novelty training ──
    print(f"\n{'='*60}")
    print("WITH NOVELTY HEAD TRAINING")
    print(f"{'='*60}")
    random.seed(42); torch.manual_seed(42)
    an_nov = build_an(wm)
    domains_nov = make_domains(wm, an_nov)
    opt_nov = torch.optim.Adam(an_nov.parameters(), lr=5e-4)

    domain_accs_nov = defaultdict(list)
    nov_losses = []
    t0 = time.time()

    for ep in range(NUM_EPS):
        ep_nov_loss = 0.0
        ep_nov_count = 0
        for name, env in domains_nov:
            steps, acc, counts, nov_data = collect_episodes(
                wm, an_nov, env, batch_size=BATCH, track_novelty=True)
            nl = ppo_update(an_nov, steps, opt_nov,
                            entropy_coeff=0.12 if ep < 10 else 0.06,
                            novelty_data=nov_data, novelty_coeff=0.3)
            domain_accs_nov[name].append(acc)
            if nl > 0:
                ep_nov_loss += nl
                ep_nov_count += 1

        avg_nl = ep_nov_loss / max(ep_nov_count, 1)
        nov_losses.append(avg_nl)

        if ep % 5 == 0 or ep == NUM_EPS - 1:
            summary = "  ".join(f"{n}={domain_accs_nov[n][-1]:.0%}"
                                for n, _ in domains_nov)
            print(f"  ep {ep+1:3d}: {summary}  nov_loss={avg_nl:.4f}")

    nov_time = time.time() - t0
    print(f"  Time: {nov_time:.1f}s")

    # Evaluate novelty prediction quality
    mse, corr, spread = evaluate_novelty_quality(an_nov, wm, domains_nov)
    print(f"  Novelty (trained): MSE={mse:.4f}  corr={corr:.3f}  spread={spread:.4f}")

    # ── Comparison ──
    print(f"\n{'='*60}")
    print("COMPARISON (final episode)")
    print(f"{'='*60}")
    print(f"  {'Domain':<12} {'Baseline':>10} {'Novelty':>10} {'Delta':>10}")
    print(f"  {'-'*42}")
    for name, _ in domains_base:
        b = domain_accs_base[name][-1] if domain_accs_base[name] else 0
        n = domain_accs_nov[name][-1] if domain_accs_nov[name] else 0
        delta = n - b
        print(f"  {name:<12} {b:>9.1%} {n:>9.1%} {delta:>+9.1%}")

    # Average across last 5 eps
    print(f"\n  {'Domain':<12} {'Base(avg5)':>10} {'Nov(avg5)':>10} {'Delta':>10}")
    print(f"  {'-'*42}")
    for name, _ in domains_base:
        b_avg = sum(domain_accs_base[name][-5:]) / min(5, len(domain_accs_base[name]))
        n_avg = sum(domain_accs_nov[name][-5:]) / min(5, len(domain_accs_nov[name]))
        delta = n_avg - b_avg
        print(f"  {name:<12} {b_avg:>9.1%} {n_avg:>9.1%} {delta:>+9.1%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
