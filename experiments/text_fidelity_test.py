"""
Text Fidelity Test — Measure prediction quality across conditions.

Tests the full pipeline: WM retrieval → AN option selection → TextGen
generation → control token usage → prediction scoring.

Conditions:
  - WM-known vs WM-unknown articles
  - Context length: 5, 8, 12, 15, 20
  - Prediction length: 1, 3, 5, 8, 10
  - Control token usage tracking

Data separation:
  - Training corpus → TextGen training only
  - WM-known articles → absorbed into WM, tested on
  - WM-unknown articles → never seen by WM, tested on
  - No overlap between test sets and training data

Usage:
    python3 -u experiments/text_fidelity_test.py
    python3 -u experiments/text_fidelity_test.py --train-episodes 100
    python3 -u experiments/text_fidelity_test.py --eval-only
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.training.checkpoint import load_checkpoint
from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import load_corpus
from src.environments.text_fidelity import (
    TextFidelityEnv, ALL_CONTROL_TOKENS, STOPWORDS,
)


def prepare_data():
    """Split corpus into training, WM-known test, and WM-unknown test sets.

    Returns:
        train_seqs: sequences for TextGen training
        known_articles: sequences absorbed into WM (test retrieval)
        unknown_articles: sequences never seen by WM (test generalization)
    """
    corpus = load_corpus()
    seqs = corpus.get("sequences", [])
    print(f"Total corpus: {len(seqs)} seqs, {sum(len(s) for s in seqs)} tokens")

    # Filter to sequences long enough for testing
    long_seqs = [s for s in seqs if len(s) >= 25]
    short_seqs = [s for s in seqs if len(s) < 25]
    print(f"Long seqs (>=25 tokens): {len(long_seqs)}")

    # Shuffle with fixed seed for reproducibility across runs
    rng = random.Random(12345)
    rng.shuffle(long_seqs)

    # Split long sequences: 70% train, 15% known-test, 15% unknown-test
    n = len(long_seqs)
    n_train = int(n * 0.70)
    n_known = int(n * 0.15)

    train_long = long_seqs[:n_train]
    known_articles = long_seqs[n_train:n_train + n_known]
    unknown_articles = long_seqs[n_train + n_known:]

    # Training data = short seqs + train_long (TextGen sees these)
    train_seqs = short_seqs + train_long

    print(f"Train: {len(train_seqs)} seqs (TextGen + WM)")
    print(f"Known test: {len(known_articles)} seqs (in WM, tested on)")
    print(f"Unknown test: {len(unknown_articles)} seqs (never in WM)")

    return train_seqs, known_articles, unknown_articles


def build_models(train_seqs, known_articles):
    """Load leading model, train TextGen, absorb known articles into WM."""
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]
    diag = wm.get_diagnostics()
    print(f"WM loaded: {diag['total_nodes']} nodes")

    # Train TextGen on training data only
    tg = TextGenTool()  # Transformer backend
    tg.build_vocab(train_seqs)
    # Merge WM vocab so TextGen can generate WM tokens
    for token in wm.vocab:
        if token not in tg.token_to_id:
            tg.token_to_id[token] = len(tg.token_to_id)
    tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}

    print(f"Training TextGen on {len(train_seqs)} seqs, vocab {len(tg.token_to_id)}...")
    t0 = time.time()
    tg.train(train_seqs, epochs=15, lr=1e-3, verbose=False)
    print(f"TextGen trained in {time.time() - t0:.0f}s")

    # Absorb known test articles into WM
    print(f"Absorbing {len(known_articles)} known articles into WM...")
    for seq in known_articles:
        wm.observe_sequence(seq)
    diag = wm.get_diagnostics()
    print(f"WM after absorption: {diag['total_nodes']} nodes")

    return wm, an, tg


def eval_condition(wm, an, tg, articles, condition_name,
                   context_len, predict_len, n_episodes=50):
    """Run evaluation on a specific condition, return metrics."""
    env = TextFidelityEnv(
        articles_known=articles if "known" in condition_name else None,
        articles_unknown=articles if "unknown" in condition_name else None,
        context_len=context_len,
        predict_len=predict_len,
    )
    env.set_tools(wm, tg)

    exact_matches = []
    content_matches = []
    overlaps = []
    ctrl_usage = {ct: 0 for ct in ALL_CONTROL_TOKENS}
    total_steps = 0
    buffer_lens = []

    for ep in range(n_episodes):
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
                probs = F.softmax(logits.flatten(), dim=-1)
                action = probs.argmax().item()

            obs, reward, done, info = env.step(action)

            if info.get("chosen") in ALL_CONTROL_TOKENS:
                ctrl_usage[info["chosen"]] += 1
            total_steps += 1

        if "exact_match" in info:
            exact_matches.append(info["exact_match"])
            content_matches.append(info.get("content_match", 0))
            overlaps.append(info.get("token_overlap", 0))
            buffer_lens.append(info.get("buffer_len", 0))

    avg_exact = sum(exact_matches) / len(exact_matches) if exact_matches else 0
    avg_content = sum(content_matches) / len(content_matches) if content_matches else 0
    avg_overlap = sum(overlaps) / len(overlaps) if overlaps else 0
    avg_steps = total_steps / max(n_episodes, 1)
    avg_buf = sum(buffer_lens) / len(buffer_lens) if buffer_lens else 0

    return {
        "condition": condition_name,
        "context_len": context_len,
        "predict_len": predict_len,
        "n_episodes": n_episodes,
        "exact_match": avg_exact,
        "content_match": avg_content,
        "token_overlap": avg_overlap,
        "avg_steps": avg_steps,
        "avg_buffer_len": avg_buf,
        "ctrl_usage": dict(ctrl_usage),
        "total_steps": total_steps,
    }


def run_training(wm, an, tg, known_articles, unknown_articles,
                 episodes=100, batch_size=5):
    """Train the AN on text fidelity tasks."""
    print(f"\n{'═' * 70}")
    print(f"  TRAINING ON TEXT FIDELITY — {episodes} episodes")
    print(f"{'═' * 70}\n")

    env = TextFidelityEnv(
        articles_known=known_articles,
        articles_unknown=unknown_articles,
        context_len=10,
        predict_len=5,
    )
    env.set_tools(wm, tg)

    optimizer = torch.optim.Adam(an.parameters(), lr=1e-4)
    num_rounds = episodes // batch_size

    for round_i in range(num_rounds):
        all_steps = []
        for _ in range(batch_size):
            ctxs, opts_list, actions, lps, vals, rews, corrects = \
                [], [], [], [], [], [], []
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
                    dist = torch.distributions.Categorical(
                        F.softmax(logits, dim=-1))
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
            gae, nv = 0.0, 0.0
            advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae)
                rets.insert(0, gae + vals[t])
                nv = vals[t]
            for t in range(len(rews)):
                all_steps.append((ctxs[t], opts_list[t], actions[t],
                                  lps[t], advs[t], rets[t], corrects[t]))

        # PPO update with group-by-width
        if not all_steps:
            continue
        by_width = {}
        for step in all_steps:
            n = step[1].shape[0]
            by_width.setdefault(n, []).append(step)

        all_advs = torch.tensor([s[4] for s in all_steps])
        adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

        for _ in range(4):
            total_loss = torch.tensor(0.0)
            total_n = 0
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
                dist = torch.distributions.Categorical(
                    F.softmax(logits, dim=-1))
                nlp = dist.log_prob(act_b)
                ratio = torch.exp(nlp - olp_b)

                ppo_loss = (
                    -torch.min(ratio * adv_b,
                               torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                    + 0.5 * F.smooth_l1_loss(v, ret_b)
                    - 0.05 * dist.entropy().mean())
                bce_loss = F.binary_cross_entropy(conf, corr_b)
                batch_loss = ppo_loss + 0.5 * bce_loss

                total_loss = total_loss + batch_loss * len(steps)
                total_n += len(steps)

            if total_n > 0:
                avg_loss = total_loss / total_n
                optimizer.zero_grad()
                avg_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

        if (round_i + 1) % max(1, num_rounds // 5) == 0:
            print(f"  Round {round_i + 1}/{num_rounds} "
                  f"({(round_i + 1) * batch_size} eps)")


def run_full_eval(wm, an, tg, known_articles, unknown_articles):
    """Run the full evaluation matrix."""
    print(f"\n{'═' * 70}")
    print(f"  TEXT FIDELITY EVALUATION")
    print(f"  Known articles: {len(known_articles)} | "
          f"Unknown: {len(unknown_articles)}")
    print(f"{'═' * 70}")

    # Test matrix
    configs = [
        # (context_len, predict_len)
        (5,  1), (5,  3),
        (8,  1), (8,  3), (8,  5),
        (12, 1), (12, 3), (12, 5), (12, 8),
        (15, 3), (15, 5), (15, 8), (15, 10),
        (20, 5), (20, 8), (20, 10),
    ]

    all_results = []

    for condition_name, articles in [("known", known_articles),
                                     ("unknown", unknown_articles)]:
        print(f"\n  ── {condition_name.upper()} articles ──")
        print(f"  {'Config':<25} {'Exact':>7} {'Content':>8} "
              f"{'Overlap':>8} {'Steps':>6} {'BufLen':>6}")
        print(f"  {'─' * 62}")

        for ctx_len, pred_len in configs:
            r = eval_condition(wm, an, tg, articles, condition_name,
                               ctx_len, pred_len, n_episodes=40)
            all_results.append(r)

            tag = f"ctx={ctx_len:>2} pred={pred_len:>2}"
            print(f"  {tag:<25} {r['exact_match']:>6.1%} "
                  f"{r['content_match']:>7.1%} "
                  f"{r['token_overlap']:>7.1%} "
                  f"{r['avg_steps']:>6.1f} {r['avg_buffer_len']:>6.1f}")

    # Control token summary
    print(f"\n  ── CONTROL TOKEN USAGE ──")
    total_ctrl = {ct: 0 for ct in ALL_CONTROL_TOKENS}
    total_all_steps = 0
    for r in all_results:
        for ct, count in r["ctrl_usage"].items():
            total_ctrl[ct] += count
        total_all_steps += r["total_steps"]

    for ct in ALL_CONTROL_TOKENS:
        rate = total_ctrl[ct] / max(total_all_steps, 1) * 100
        print(f"  {ct:<15} {total_ctrl[ct]:>6} uses ({rate:.1f}% of steps)")

    # Known vs Unknown comparison
    print(f"\n  ── KNOWN vs UNKNOWN COMPARISON ──")
    print(f"  {'Config':<25} {'Known':>7} {'Unknown':>8} {'Δ':>7}")
    print(f"  {'─' * 50}")
    known_results = [r for r in all_results if r["condition"] == "known"]
    unknown_results = [r for r in all_results if r["condition"] == "unknown"]

    for kr in known_results:
        key = (kr["context_len"], kr["predict_len"])
        ur = next((u for u in unknown_results
                   if (u["context_len"], u["predict_len"]) == key), None)
        if ur:
            tag = f"ctx={key[0]:>2} pred={key[1]:>2}"
            delta = kr["exact_match"] - ur["exact_match"]
            print(f"  {tag:<25} {kr['exact_match']:>6.1%} "
                  f"{ur['exact_match']:>7.1%} {delta:>+6.1%}")

    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-episodes", type=int, default=0,
                        help="Train AN on fidelity before eval (0=eval only)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, just evaluate")
    args = parser.parse_args()

    # Prepare data with strict separation
    train_seqs, known_articles, unknown_articles = prepare_data()

    # Build models
    wm, an, tg = build_models(train_seqs, known_articles)

    # Optional training
    if args.train_episodes > 0 and not args.eval_only:
        run_training(wm, an, tg, known_articles, unknown_articles,
                     episodes=args.train_episodes)

    # Full evaluation
    results = run_full_eval(wm, an, tg, known_articles, unknown_articles)

    # Save results
    out_path = os.path.join(os.path.dirname(__file__),
                             "fidelity_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
