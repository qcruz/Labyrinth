"""
Confidence Gating at Scale — P2 Compounding Test.

Tests whether confidence-gated write-back compounds over 1000+ episodes
on harder domains (AdvancedMath, Logic) where there's room to improve.

Uses the BCE-trained confidence head (not softmax peak) as the gating signal.

Conditions per domain:
  A) No write-back (baseline)
  B) Confidence gate = 0.7 (validated threshold)
  C) Confidence gate = 0.9 (strict — only very confident writes)

Key question: Does the virtuous cycle compound at scale?
At 200 eps, gate=0.7 gives +9.2% on extrapolation. At 1000 eps,
does the gap widen (compounding) or close (diminishing returns)?

Usage:
    python3 -u -m experiments.confidence_scale_test
    python3 -u -m experiments.confidence_scale_test --train 1000
"""

import argparse
import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.self_teaching import WriteBackWrapper


def make_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def make_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def ppo_train_with_confidence(wm, an, env, episodes, batch_size=5,
                               bce_weight=0.5, use_writeback=False,
                               checkpoint_interval=0):
    """PPO + BCE training with confidence head gating for write-back.

    Returns list of (eps_completed, accuracy) checkpoints if checkpoint_interval > 0.
    """
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    checkpoints = []
    eps_done = 0

    for _ in range(episodes // batch_size):
        all_s, all_a, all_lp, all_adv, all_ret, all_correct = \
            [], [], [], [], [], []

        for _ in range(batch_size):
            states, actions, lps, vals, rews, corrects = \
                [], [], [], [], [], []
            env.reset(); wm.reset_memory(); done = False
            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                state = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    logits, value = an(state)
                    conf = an.last_confidence
                    dist = torch.distributions.Categorical(
                        F.softmax(logits, dim=-1))
                    action = dist.sample()

                # Feed confidence head output to wrapper
                if use_writeback and hasattr(env, 'set_confidence'):
                    env.set_confidence(conf.item())

                states.append(state.clone())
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
            all_s.extend(states); all_a.extend(actions); all_lp.extend(lps)
            all_adv.extend(advs); all_ret.extend(rets)
            all_correct.extend(corrects)

        eps_done += batch_size
        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        correct_t = torch.tensor(all_correct)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            conf = an.last_confidence
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(at)
            ratio = torch.exp(nlp - olp)
            ppo_loss = (-torch.min(ratio * advt,
                                  torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                        + 0.5 * F.smooth_l1_loss(vals, rt)
                        - 0.05 * dist.entropy().mean())
            bce_loss = F.binary_cross_entropy(conf, correct_t)
            loss = ppo_loss + bce_weight * bce_loss
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        # Checkpoint accuracy at intervals
        if checkpoint_interval > 0 and eps_done % checkpoint_interval == 0:
            acc = evaluate(wm, an, env, 10)
            checkpoints.append((eps_done, acc))

    return checkpoints


def evaluate(wm, an, env, episodes=10):
    """Evaluate accuracy (greedy, no write-back)."""
    # Use base env if wrapped
    base = env.base_env if hasattr(env, 'base_env') else env
    correct = total = 0
    for _ in range(episodes):
        base.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = base.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                base.get_option_tokens(),
                context_tokens=base.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = base.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_condition(domain_name, env_fn, threshold, train_eps, eval_eps, seed):
    random.seed(seed); torch.manual_seed(seed)
    wm = make_wm()
    an = make_an(wm)
    base_env = env_fn()

    if threshold is None:
        env = base_env
        use_wb = False
        label = "no-write"
    else:
        env = WriteBackWrapper(base_env, wm, confidence_threshold=threshold)
        use_wb = True
        label = f"gate={threshold}"

    t0 = time.time()
    interval = max(100, train_eps // 10)
    curve = ppo_train_with_confidence(
        wm, an, env, train_eps, use_writeback=use_wb,
        checkpoint_interval=interval)
    elapsed = time.time() - t0

    final_acc = evaluate(wm, an, env, eval_eps)
    diag = wm.get_diagnostics()

    writes = getattr(env, 'writes_made', 0)
    skipped = getattr(env, 'writes_skipped', 0)

    return {
        "domain": domain_name,
        "label": label,
        "threshold": threshold,
        "accuracy": final_acc,
        "curve": curve,
        "writes_made": writes,
        "writes_skipped": skipped,
        "nodes": diag["total_nodes"],
        "edges": diag["total_edges"],
        "elapsed": elapsed,
    }


def main(args):
    print("=" * 65, flush=True)
    print("  CONFIDENCE GATING AT SCALE — P2", flush=True)
    print(f"  Train: {args.train} eps | Eval: {args.eval} eps | Seed: {args.seed}",
          flush=True)
    print("=" * 65, flush=True)

    domains = [
        ("FactsQA-d3", lambda: FactsQAEnv(difficulty=3)),
        ("AdvMath-d1", lambda: AdvancedMathEnv(difficulty=1)),
        ("Logic-d1", lambda: LogicPuzzleEnv(difficulty=1)),
        ("Category", lambda: CategoryMembershipEnv()),
    ]

    thresholds = [None, 0.7, 0.9]
    all_results = []

    for domain_name, env_fn in domains:
        print(f"\n{'─' * 65}", flush=True)
        print(f"  {domain_name}", flush=True)
        print(f"{'─' * 65}", flush=True)

        for thresh in thresholds:
            label = "no-write" if thresh is None else f"gate={thresh}"
            print(f"    {label}...", end="", flush=True)
            r = run_condition(domain_name, env_fn, thresh,
                              args.train, args.eval, args.seed)
            all_results.append(r)

            wb_str = ""
            if thresh is not None:
                wb_str = f" writes={r['writes_made']}/{r['writes_made']+r['writes_skipped']}"
            print(f" {r['accuracy']:.1%}{wb_str}"
                  f" ({r['elapsed']:.1f}s, {r['nodes']} nodes)", flush=True)

    # Summary table
    print(f"\n{'=' * 65}", flush=True)
    print("  RESULTS SUMMARY", flush=True)
    print(f"{'=' * 65}", flush=True)

    seen_domains = []
    for r in all_results:
        if r["domain"] not in seen_domains:
            seen_domains.append(r["domain"])

    print(f"  {'Domain':<14} {'Condition':<12} {'Accuracy':>8} {'Delta':>7} "
          f"{'Writes':>7} {'Nodes':>6}", flush=True)
    print(f"  {'─' * 58}", flush=True)

    for domain in seen_domains:
        domain_results = [r for r in all_results if r["domain"] == domain]
        baseline = next((r["accuracy"] for r in domain_results
                         if r["threshold"] is None), 0)
        for r in domain_results:
            delta = r["accuracy"] - baseline
            writes = str(r["writes_made"]) if r["threshold"] is not None else "-"
            marker = ""
            if r["threshold"] is None:
                marker = " (baseline)"
            elif delta > 0.03:
                marker = " +"
            elif delta < -0.03:
                marker = " -"
            print(f"  {r['domain']:<14} {r['label']:<12} {r['accuracy']:>7.1%} "
                  f"{delta:>+6.1%} {writes:>7} {r['nodes']:>6}{marker}", flush=True)

    # Learning curves
    print(f"\n{'─' * 65}", flush=True)
    print("  LEARNING CURVES", flush=True)
    print(f"{'─' * 65}", flush=True)
    for domain in seen_domains:
        domain_results = [r for r in all_results if r["domain"] == domain]
        has_curves = any(r["curve"] for r in domain_results)
        if not has_curves:
            continue
        print(f"\n  {domain}:", flush=True)
        # Print header
        eps_points = []
        for r in domain_results:
            if r["curve"]:
                eps_points = [e for e, _ in r["curve"]]
                break
        if eps_points:
            header = "  " + f"{'eps':>6}" + "".join(
                f"  {r['label']:>10}" for r in domain_results)
            print(header, flush=True)
            for i, eps in enumerate(eps_points):
                row = f"  {eps:>6}"
                for r in domain_results:
                    if r["curve"] and i < len(r["curve"]):
                        row += f"  {r['curve'][i][1]:>9.1%}"
                    else:
                        row += f"  {'':>9}"
                print(row, flush=True)

    print(f"\n{'=' * 65}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1000,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=30,
                        help="Eval episodes")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
