"""
Confidence-Gated Writing — P2 validation.

Tests whether gating AN->WM writes on softmax confidence approximates
oracle-correct write-back performance.

Conditions:
  - No write-back (baseline)
  - Oracle gate (write_on_correct_only=True) — upper bound
  - Write-all (threshold=0.0) — lower bound (toxic at scale)
  - Confidence thresholds: 0.3, 0.5, 0.7, 0.9

The hypothesis: high softmax confidence correlates with correctness.
If so, confidence gating approximates oracle filtering without needing
ground truth labels — enabling self-directed learning.

Usage:
    python3 -m experiments.confidence_gate_test
    python3 -m experiments.confidence_gate_test --train 500 --eval 30
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.self_teaching import WriteBackWrapper


def make_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)
    return wm


def make_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def ppo_train(wm, an, env, episodes: int, use_writeback: bool = False):
    """PPO training loop with optional confidence reporting."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    # Track confidence-correctness correlation
    conf_correct = []  # (confidence, was_correct) pairs

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                confidence = probs.max().item()

                # Report confidence to wrapper if using write-back
                if use_writeback and hasattr(env, 'set_confidence'):
                    env.set_confidence(confidence)

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

                # Track confidence-correctness
                if "correct" in info:
                    conf_correct.append((confidence, info["correct"]))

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

        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    return conf_correct


def evaluate(wm, an, env, episodes: int = 10) -> float:
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_condition(domain: str, threshold: float, train_eps: int,
                  eval_eps: int, seed: int) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)

    wm = make_wm()

    if domain == "facts":
        base_env = FactsQAEnv(difficulty=1)
    elif domain == "sequence":
        base_env = SequenceCompletionEnv(difficulty=1)

    an = make_an(wm)

    if threshold == -1.0:
        # No write-back baseline
        env = base_env
        use_writeback = False
    elif threshold == -2.0:
        # Oracle gate: only write correct answers
        env = WriteBackWrapper(base_env, wm, write_on_correct_only=True)
        use_writeback = True
    else:
        # Confidence-gated write-back
        env = WriteBackWrapper(base_env, wm, confidence_threshold=threshold)
        use_writeback = True

    conf_data = ppo_train(wm, an, env, train_eps, use_writeback=use_writeback)

    # Evaluate on base env (no write-back during eval)
    acc = evaluate(wm, an, base_env, eval_eps)

    diag = wm.get_diagnostics()
    result = {
        "domain": domain,
        "threshold": threshold,
        "accuracy": acc,
        "nodes": diag["total_nodes"],
        "edges": diag["total_edges"],
    }
    if use_writeback:
        result["writes_made"] = env.writes_made
        result["writes_skipped"] = env.writes_skipped

    # Confidence-correctness correlation
    if conf_data:
        correct_confs = [c for c, ok in conf_data if ok]
        wrong_confs = [c for c, ok in conf_data if not ok]
        result["avg_conf_correct"] = (sum(correct_confs) / len(correct_confs)
                                       if correct_confs else 0)
        result["avg_conf_wrong"] = (sum(wrong_confs) / len(wrong_confs)
                                     if wrong_confs else 0)
        result["total_correct"] = len(correct_confs)
        result["total_wrong"] = len(wrong_confs)

    return result


def main(args):
    print("=" * 65)
    print("  CONFIDENCE-GATED WRITING — P2 VALIDATION (Transformer AN)")
    print("=" * 65)

    domains = ["facts", "sequence"]
    # -1 = no write-back, -2 = oracle, then confidence thresholds
    thresholds = [-1.0, -2.0, 0.0, 0.3, 0.5, 0.7, 0.9]

    results = []
    for domain in domains:
        for thresh in thresholds:
            if thresh == -1.0:
                label = f"{domain}/no-write"
            elif thresh == -2.0:
                label = f"{domain}/oracle"
            else:
                label = f"{domain}/gate={thresh:.1f}"
            print(f"\n  {label}...")
            r = run_condition(domain, thresh, args.train, args.eval, args.seed)
            results.append(r)

            writes_str = ""
            if thresh not in (-1.0,):
                w = r.get('writes_made', 0)
                s = r.get('writes_skipped', 0)
                writes_str = f", writes={w}/{w+s}"

            conf_str = ""
            if "avg_conf_correct" in r:
                conf_str = (f", conf: correct={r['avg_conf_correct']:.3f} "
                           f"wrong={r['avg_conf_wrong']:.3f}")

            print(f"    {r['accuracy']:.1%} "
                  f"(WM: {r['nodes']} nodes, {r['edges']} edges"
                  f"{writes_str}{conf_str})")

    # Summary table
    print(f"\n{'=' * 65}")
    print("  RESULTS")
    print(f"{'=' * 65}")

    for domain in domains:
        domain_results = [r for r in results if r["domain"] == domain]
        baseline_acc = next(
            (r["accuracy"] for r in domain_results if r["threshold"] == -1.0), 0)
        oracle_acc = next(
            (r["accuracy"] for r in domain_results if r["threshold"] == -2.0), 0)

        print(f"\n  {domain.upper()}")
        print(f"  {'Condition':<16} {'Accuracy':>8} {'Delta':>7} "
              f"{'Writes':>7} {'Skip':>6} {'ConfC':>6} {'ConfW':>6}")
        print(f"  {'─' * 62}")

        for r in domain_results:
            if r["threshold"] == -1.0:
                cond = "no-write"
            elif r["threshold"] == -2.0:
                cond = "oracle"
            else:
                cond = f"gate={r['threshold']:.1f}"

            delta = r["accuracy"] - baseline_acc
            writes = str(r.get("writes_made", "-"))
            skipped = str(r.get("writes_skipped", "-"))
            conf_c = f"{r['avg_conf_correct']:.3f}" if "avg_conf_correct" in r else "-"
            conf_w = f"{r['avg_conf_wrong']:.3f}" if "avg_conf_wrong" in r else "-"

            marker = ""
            if r["threshold"] == -1.0:
                marker = "  (baseline)"
            elif r["threshold"] == -2.0:
                marker = "  (upper bound)"
            elif abs(r["accuracy"] - oracle_acc) < 0.03:
                marker = "  *** matches oracle"
            elif r["accuracy"] > baseline_acc + 0.03:
                marker = "  + improved"
            elif r["accuracy"] < baseline_acc - 0.03:
                marker = "  - regressed"

            print(f"  {cond:<16} {r['accuracy']:>7.1%} {delta:>+6.1%} "
                  f"{writes:>7} {skipped:>6} {conf_c:>6} {conf_w:>6}{marker}")

    # Confidence-correctness analysis
    print(f"\n{'=' * 65}")
    print("  CONFIDENCE-CORRECTNESS CORRELATION")
    print(f"{'=' * 65}")
    for domain in domains:
        baseline = next(
            (r for r in results
             if r["domain"] == domain and r["threshold"] == -1.0), None)
        if baseline and "avg_conf_correct" in baseline:
            gap = baseline["avg_conf_correct"] - baseline["avg_conf_wrong"]
            total = baseline["total_correct"] + baseline["total_wrong"]
            train_acc = baseline["total_correct"] / max(total, 1)
            print(f"\n  {domain}: conf_correct={baseline['avg_conf_correct']:.3f}, "
                  f"conf_wrong={baseline['avg_conf_wrong']:.3f}, "
                  f"gap={gap:+.3f}")
            print(f"    Training accuracy: {train_acc:.1%} "
                  f"({baseline['total_correct']}/{total})")
            if gap > 0.1:
                print(f"    -> Strong correlation: confidence IS a good proxy")
            elif gap > 0.03:
                print(f"    -> Moderate correlation: confidence helps but noisy")
            else:
                print(f"    -> Weak correlation: confidence is NOT a reliable proxy")

    print(f"\n{'=' * 65}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
