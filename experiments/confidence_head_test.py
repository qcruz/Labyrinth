"""
Confidence Head Calibration Test — P5 Architecture.

Tests whether the AN's confidence head learns calibrated P(correct) estimates
when trained with BCE loss against ground truth correctness.

Protocol:
  1. Train AN on FactsQA with PPO only (no BCE) — measure confidence calibration
  2. Train AN on FactsQA with PPO + BCE confidence loss — measure calibration
  3. Train on mixed domains (Facts + Math + Category) — cross-domain calibration
  4. Evaluate: confidence-correctness correlation, ECE, reliability diagram data

Calibration metrics:
  - Correlation: Pearson r between confidence and actual correctness
  - ECE: Expected Calibration Error (binned)
  - Confidence gap: avg confidence on correct - avg confidence on wrong

Usage:
    python3 -u -m experiments.confidence_head_test
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library


def build_wm(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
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


def train_with_confidence(wm, an, envs, episodes, bce_weight=0.0):
    """Train with PPO + optional BCE confidence loss."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5

    for env in envs:
        for _ in range(episodes // batch_size):
            # Collect episodes
            all_ctx, all_opt, all_a, all_lp, all_adv, all_ret, all_correct = \
                [], [], [], [], [], [], []

            for _ in range(batch_size):
                env.reset()
                wm.reset_memory()
                ctx_list, opt_list, actions, lps, vals, rews, corrects = \
                    [], [], [], [], [], [], []
                done = False

                while not done:
                    tokens = env.get_problem_tokens()
                    wm.observe_tokens(tokens, read_only=True)
                    ctx_t, opt_t = wm.get_compact_state_structured(
                        env.get_option_tokens(),
                        context_tokens=env.get_context_tokens())

                    with torch.no_grad():
                        logits, value = an((ctx_t, opt_t))
                        probs = F.softmax(logits, dim=-1)
                        dist = torch.distributions.Categorical(probs)
                        action = dist.sample()

                    ctx_list.append(ctx_t.clone())
                    opt_list.append(opt_t.clone())
                    actions.append(action.item())
                    lps.append(dist.log_prob(action).item())
                    vals.append(value.item())

                    obs, reward, done, info = env.step(action.item())
                    rews.append(reward)
                    corrects.append(1.0 if info.get("correct", False) else 0.0)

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

                all_ctx.extend(ctx_list)
                all_opt.extend(opt_list)
                all_a.extend(actions)
                all_lp.extend(lps)
                all_adv.extend(advs)
                all_ret.extend(rets)
                all_correct.extend(corrects)

            if not all_ctx:
                continue

            ctx_b = torch.stack(all_ctx)
            opt_b = torch.stack(all_opt)
            act_b = torch.tensor(all_a, dtype=torch.long)
            olp_b = torch.tensor(all_lp)
            adv_b = torch.tensor(all_adv)
            ret_b = torch.tensor(all_ret)
            correct_b = torch.tensor(all_correct)
            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            for _ in range(4):
                logits, v = an((ctx_b, opt_b))
                conf = an.last_confidence

                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                nlp = dist.log_prob(act_b)
                ent = dist.entropy().mean()
                ratio = torch.exp(nlp - olp_b)

                ppo_loss = (-torch.min(ratio * adv_b,
                                      torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                            + 0.5 * F.smooth_l1_loss(v, ret_b)
                            - 0.05 * ent)

                if bce_weight > 0:
                    bce_loss = F.binary_cross_entropy(conf, correct_b)
                    loss = ppo_loss + bce_weight * bce_loss
                else:
                    loss = ppo_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()


def evaluate_calibration(wm, an, env, episodes=100):
    """Evaluate confidence calibration on an environment."""
    confidences = []
    correctness = []

    for _ in range(episodes):
        env.reset()
        wm.reset_memory()
        done = False

        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())

            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                conf = an.last_confidence.item()
                action = logits.argmax().item()

            obs, reward, done, info = env.step(action)
            confidences.append(conf)
            correctness.append(1.0 if info.get("correct", False) else 0.0)

    # Compute metrics
    conf_t = torch.tensor(confidences)
    corr_t = torch.tensor(correctness)

    # Accuracy
    accuracy = corr_t.mean().item()

    # Mean confidence
    mean_conf = conf_t.mean().item()

    # Confidence on correct vs wrong
    correct_mask = corr_t > 0.5
    wrong_mask = ~correct_mask
    conf_when_correct = conf_t[correct_mask].mean().item() if correct_mask.any() else 0
    conf_when_wrong = conf_t[wrong_mask].mean().item() if wrong_mask.any() else 0
    gap = conf_when_correct - conf_when_wrong

    # Pearson correlation
    if conf_t.std() > 1e-6 and corr_t.std() > 1e-6:
        correlation = torch.corrcoef(torch.stack([conf_t, corr_t]))[0, 1].item()
    else:
        correlation = 0.0

    # ECE (5 bins)
    ece = 0.0
    n_bins = 5
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = (conf_t >= lo) & (conf_t < hi)
        if mask.sum() > 0:
            bin_conf = conf_t[mask].mean().item()
            bin_acc = corr_t[mask].mean().item()
            ece += mask.float().mean().item() * abs(bin_acc - bin_conf)

    return {
        "accuracy": accuracy,
        "mean_confidence": mean_conf,
        "conf_correct": conf_when_correct,
        "conf_wrong": conf_when_wrong,
        "gap": gap,
        "correlation": correlation,
        "ece": ece,
    }


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  CONFIDENCE HEAD CALIBRATION TEST — P5 Architecture")
    log(f"  {args.train} train eps, seed={args.seed}")
    log("=" * 70)

    wm = build_wm(args.seed)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    results = {}
    eval_envs = {
        "facts": FactsQAEnv(difficulty=2),
        "math": TokenMathEnv(difficulty=2),
        "category": CategoryMembershipEnv(difficulty=2),
    }

    # ── Condition A: PPO only (no BCE) ──
    log(f"\n{'─' * 70}")
    log("  CONDITION A: PPO only (no confidence training)")
    log(f"{'─' * 70}")

    random.seed(args.seed); torch.manual_seed(args.seed)
    an_a = build_an(wm)
    train_envs_a = [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2)]
    train_with_confidence(wm, an_a, train_envs_a, args.train, bce_weight=0.0)

    results["A"] = {}
    for name, env in eval_envs.items():
        cal = evaluate_calibration(wm, an_a, env, episodes=50)
        log(f"  {name:<10} acc={cal['accuracy']:.1%}  conf={cal['mean_confidence']:.3f}"
            f"  gap={cal['gap']:+.3f}  r={cal['correlation']:+.3f}  ECE={cal['ece']:.3f}")
        results["A"][name] = cal

    # ── Condition B: PPO + BCE (0.5 weight) ──
    log(f"\n{'─' * 70}")
    log("  CONDITION B: PPO + BCE confidence (weight=0.5)")
    log(f"{'─' * 70}")

    random.seed(args.seed); torch.manual_seed(args.seed)
    an_b = build_an(wm)
    train_envs_b = [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2)]
    train_with_confidence(wm, an_b, train_envs_b, args.train, bce_weight=0.5)

    results["B"] = {}
    for name, env in eval_envs.items():
        cal = evaluate_calibration(wm, an_b, env, episodes=50)
        log(f"  {name:<10} acc={cal['accuracy']:.1%}  conf={cal['mean_confidence']:.3f}"
            f"  gap={cal['gap']:+.3f}  r={cal['correlation']:+.3f}  ECE={cal['ece']:.3f}")
        results["B"][name] = cal

    # ── Condition C: PPO + BCE (1.0 weight) ──
    log(f"\n{'─' * 70}")
    log("  CONDITION C: PPO + BCE confidence (weight=1.0)")
    log(f"{'─' * 70}")

    random.seed(args.seed); torch.manual_seed(args.seed)
    an_c = build_an(wm)
    train_envs_c = [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2)]
    train_with_confidence(wm, an_c, train_envs_c, args.train, bce_weight=1.0)

    results["C"] = {}
    for name, env in eval_envs.items():
        cal = evaluate_calibration(wm, an_c, env, episodes=50)
        log(f"  {name:<10} acc={cal['accuracy']:.1%}  conf={cal['mean_confidence']:.3f}"
            f"  gap={cal['gap']:+.3f}  r={cal['correlation']:+.3f}  ECE={cal['ece']:.3f}")
        results["C"][name] = cal

    # ── Condition D: Mixed domains + BCE ──
    log(f"\n{'─' * 70}")
    log("  CONDITION D: Mixed domains + BCE (weight=0.5)")
    log(f"{'─' * 70}")

    random.seed(args.seed); torch.manual_seed(args.seed)
    an_d = build_an(wm)
    train_envs_d = [FactsQAEnv(difficulty=2), TokenMathEnv(difficulty=2),
                    CategoryMembershipEnv(difficulty=2)]
    train_with_confidence(wm, an_d, train_envs_d, args.train, bce_weight=0.5)

    results["D"] = {}
    for name, env in eval_envs.items():
        cal = evaluate_calibration(wm, an_d, env, episodes=50)
        log(f"  {name:<10} acc={cal['accuracy']:.1%}  conf={cal['mean_confidence']:.3f}"
            f"  gap={cal['gap']:+.3f}  r={cal['correlation']:+.3f}  ECE={cal['ece']:.3f}")
        results["D"][name] = cal

    # ── Summary ──
    log(f"\n{'═' * 70}")
    log("  SUMMARY — CONFIDENCE CALIBRATION")
    log(f"{'═' * 70}")
    log(f"  {'Cond':<6} {'BCE':>5} {'Avg Acc':>8} {'Avg Gap':>8} {'Avg r':>8} {'Avg ECE':>8}")
    log(f"  {'─' * 44}")

    for label, key, bce in [("A", "A", "0.0"), ("B", "B", "0.5"),
                             ("C", "C", "1.0"), ("D", "D", "0.5*")]:
        cals = results[key]
        avg_acc = sum(c["accuracy"] for c in cals.values()) / len(cals)
        avg_gap = sum(c["gap"] for c in cals.values()) / len(cals)
        avg_r = sum(c["correlation"] for c in cals.values()) / len(cals)
        avg_ece = sum(c["ece"] for c in cals.values()) / len(cals)
        log(f"  {label:<6} {bce:>5} {avg_acc:>7.1%} {avg_gap:>+7.3f} {avg_r:>+7.3f} {avg_ece:>7.3f}")

    log(f"\n  * D trains on 3 domains (facts + math + category)")
    log(f"\n  Key: gap = conf_correct - conf_wrong (higher = better discrimination)")
    log(f"       r = Pearson correlation (higher = better calibration)")
    log(f"       ECE = Expected Calibration Error (lower = better)")

    log(f"\n{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    text = "\n".join(transcript)
    for name in [f"confidence_head_{ts}.txt", "latest_confidence_head.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)
    log(f"  Saved to experiments/transcripts/latest_confidence_head.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
