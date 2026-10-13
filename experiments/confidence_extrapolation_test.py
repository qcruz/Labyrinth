"""
Confidence-Gated Write-Back on Logical Extrapolation — P2 Harder Domain.

Previous confidence gate test validated on facts/sequence (100% baseline — too easy).
This tests whether confidence gating creates a virtuous cycle on logical
extrapolation (76.7% baseline) where there's room for improvement AND risk
of confidently-wrong answers poisoning the WM.

Conditions:
  A) No write-back (baseline)
  B) Oracle gate (write correct only) — upper bound
  C) Write-all (threshold=0.0) — lower bound
  D) Confidence gate 0.7 — validated threshold from facts/sequence

Key question: On a harder domain, does the AN's confidence still correlate
with correctness? If so, confidence gating should approximate oracle.
If not, the agent may confidently poison its own WM.

Usage:
    python3 -m experiments.confidence_extrapolation_test
    python3 -m experiments.confidence_extrapolation_test --train 200 --topic solar_system
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.self_teaching import WriteBackWrapper


def fetch_cluster(topic: str) -> dict[str, str]:
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
    return articles


def build_wm_with_articles(articles: dict[str, str], holdout_title: str):
    """Build WM taught on all articles except the holdout."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    for title, text in articles.items():
        if title == holdout_title:
            continue
        tokens = text.lower().split()
        # Sliding windows
        for i in range(0, len(tokens) - 7, 4):
            wm.observe_sequence(tokens[i:i + 8])
    return wm


def ppo_train_with_confidence(wm, an, env, episodes, use_writeback=False):
    """PPO training loop that reports confidence to WriteBackWrapper."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    conf_correct = []

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            env.reset()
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
                if use_writeback and hasattr(env, 'set_confidence'):
                    env.set_confidence(confidence)

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                _, reward, done, info = env.step(action.item())
                rews.append(reward)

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
            lo, v = an(st)
            p = F.softmax(lo, -1)
            d = torch.distributions.Categorical(p)
            nlp = d.log_prob(at)
            ent = d.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(v, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    return conf_correct


def evaluate(wm, an, env, episodes):
    correct = total = 0
    for _ in range(episodes):
        env.reset()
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
            _, _, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_condition(topic, articles, holdout, blank_rate, threshold,
                  train_eps, eval_eps, seed):
    random.seed(seed)
    torch.manual_seed(seed)

    wm = build_wm_with_articles(articles, holdout)
    data = prepare_extrapolation_data(articles, holdout, blank_fraction=blank_rate)
    base_env = LogicalExtrapolationEnv(data["test_problems"])

    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)

    if threshold is None:
        # No write-back
        env = base_env
        use_wb = False
    elif threshold == -1.0:
        # Oracle
        env = WriteBackWrapper(base_env, wm, write_on_correct_only=True)
        use_wb = True
    else:
        # Confidence-gated
        env = WriteBackWrapper(base_env, wm, confidence_threshold=threshold)
        use_wb = True

    conf_data = ppo_train_with_confidence(wm, an, env, train_eps, use_wb)
    acc = evaluate(wm, an, base_env, eval_eps)

    diag = wm.get_diagnostics()
    result = {
        "accuracy": acc,
        "nodes": diag["total_nodes"],
        "edges": diag["total_edges"],
    }

    if use_wb:
        result["writes_made"] = env.writes_made
        result["writes_skipped"] = env.writes_skipped

    if conf_data:
        correct_confs = [c for c, ok in conf_data if ok]
        wrong_confs = [c for c, ok in conf_data if not ok]
        result["avg_conf_correct"] = (sum(correct_confs) / len(correct_confs)
                                       if correct_confs else 0)
        result["avg_conf_wrong"] = (sum(wrong_confs) / len(wrong_confs)
                                     if wrong_confs else 0)
        result["conf_gap"] = result["avg_conf_correct"] - result["avg_conf_wrong"]
        result["train_acc"] = len(correct_confs) / max(len(conf_data), 1)

    return result


def main(args):
    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  CONFIDENCE-GATED WRITE-BACK ON LOGICAL EXTRAPOLATION")
    log("  P2 — Harder Domain Validation")
    log("=" * 65)

    topics = args.topic.split(",")

    conditions = [
        ("No write-back", None),
        ("Oracle", -1.0),
        ("Write-all (0.0)", 0.0),
        ("Gate=0.5", 0.5),
        ("Gate=0.7", 0.7),
        ("Gate=0.9", 0.9),
    ]

    all_results = {}

    for topic in topics:
        log(f"\n{'─' * 65}")
        log(f"  Topic: {topic}")
        log(f"{'─' * 65}")

        log(f"  Fetching Wikipedia articles...")
        articles = fetch_cluster(topic)
        if len(articles) < 3:
            log(f"  Not enough articles ({len(articles)}), skipping")
            continue
        log(f"  Fetched {len(articles)} articles")

        holdout = list(articles.keys())[0]
        log(f"  Holdout: {holdout}")
        log(f"  Blank rate: {args.blank}")

        topic_results = {}
        for cond_name, threshold in conditions:
            log(f"\n  {cond_name}...")
            r = run_condition(topic, articles, holdout, args.blank,
                              threshold, args.train, args.eval, args.seed)

            wb_str = ""
            if "writes_made" in r:
                wb_str = f", writes={r['writes_made']}/{r['writes_made']+r['writes_skipped']}"
            conf_str = ""
            if "conf_gap" in r:
                conf_str = (f", conf: C={r['avg_conf_correct']:.3f} "
                           f"W={r['avg_conf_wrong']:.3f} gap={r['conf_gap']:+.3f}")

            log(f"    {r['accuracy']:.1%} "
                f"(WM: {r['nodes']} nodes{wb_str}{conf_str})")
            topic_results[cond_name] = r

        all_results[topic] = topic_results

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  SUMMARY")
    log(f"{'=' * 65}")

    for topic in topics:
        if topic not in all_results:
            continue
        results = all_results[topic]
        baseline = results["No write-back"]["accuracy"]
        oracle = results["Oracle"]["accuracy"]

        log(f"\n  {topic.upper()}")
        log(f"  {'Condition':<20} {'Acc':>7} {'Delta':>7} "
            f"{'Writes':>7} {'ConfGap':>8}")
        log(f"  {'─' * 55}")

        for cond_name, _ in conditions:
            r = results[cond_name]
            delta = r["accuracy"] - baseline
            writes = str(r.get("writes_made", "-"))
            gap = f"{r['conf_gap']:+.3f}" if "conf_gap" in r else "-"

            marker = ""
            if cond_name == "No write-back":
                marker = "  (baseline)"
            elif cond_name == "Oracle":
                marker = "  (upper bound)"
            elif abs(r["accuracy"] - oracle) < 0.03:
                marker = "  *** matches oracle"

            log(f"  {cond_name:<20} {r['accuracy']:>6.1%} {delta:>+6.1%} "
                f"{writes:>7} {gap:>8}{marker}")

        # Confidence-correctness analysis
        no_wb = results["No write-back"]
        if "conf_gap" in no_wb:
            log(f"\n  Confidence-correctness (no write-back):")
            log(f"    Correct: {no_wb['avg_conf_correct']:.3f}, "
                f"Wrong: {no_wb['avg_conf_wrong']:.3f}, "
                f"Gap: {no_wb['conf_gap']:+.3f}")
            log(f"    Training accuracy: {no_wb['train_acc']:.1%}")
            if no_wb['conf_gap'] > 0.1:
                log(f"    -> Strong correlation — confidence IS reliable on this domain")
            elif no_wb['conf_gap'] > 0.03:
                log(f"    -> Moderate correlation — confidence helps but noisier")
            else:
                log(f"    -> Weak correlation — confidence NOT reliable here")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_conf_extrap.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"conf_extrap_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_conf_extrap.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--topic", type=str, default="solar_system,physics")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
