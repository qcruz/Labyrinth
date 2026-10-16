"""
Curriculum training for TextFidelityEnv.

Starts with predict_len=1 (simplest: generate → pick token → submit)
and scales up as the AN stabilizes the workflow.

Usage:
    python3 -u experiments/fidelity_curriculum.py
"""

import os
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
    TextFidelityEnv, ALL_CONTROL_TOKENS, CTRL_SUBMIT, CTRL_GENERATE,
)


def prepare_data():
    """70/15/15 split with fixed seed."""
    import random
    corpus = load_corpus()
    seqs = corpus.get("sequences", [])
    long_seqs = [s for s in seqs if len(s) >= 25]
    short_seqs = [s for s in seqs if len(s) < 25]

    rng = random.Random(12345)
    rng.shuffle(long_seqs)

    n = len(long_seqs)
    n_train = int(n * 0.70)
    n_known = int(n * 0.15)

    train_long = long_seqs[:n_train]
    known_articles = long_seqs[n_train:n_train + n_known]
    unknown_articles = long_seqs[n_train + n_known:]
    train_seqs = short_seqs + train_long

    print(f"Train: {len(train_seqs)} seqs | Known test: {len(known_articles)} "
          f"| Unknown test: {len(unknown_articles)}")
    return train_seqs, known_articles, unknown_articles


def build_models(train_seqs, known_articles):
    """Load checkpoint, train TextGen, absorb known articles."""
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes")

    tg = TextGenTool()
    tg.build_vocab(train_seqs)
    for token in wm.vocab:
        if token not in tg.token_to_id:
            tg.token_to_id[token] = len(tg.token_to_id)
    tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}

    print(f"Training TextGen on {len(train_seqs)} seqs, vocab {len(tg.token_to_id)}...")
    t0 = time.time()
    tg.train(train_seqs, epochs=15, lr=1e-3, verbose=False)
    print(f"TextGen trained in {time.time() - t0:.0f}s")

    print(f"Absorbing {len(known_articles)} known articles into WM...")
    for seq in known_articles:
        wm.observe_sequence(seq)

    return wm, an, tg


def eval_quick(wm, an, tg, articles, condition, ctx_len, pred_len,
               n_eps=30, max_steps=30, max_content=8, show_targets=True,
               show_absorb=True):
    """Quick eval — returns (exact_match_rate, avg_steps, submit_rate, generate_rate)."""
    env = TextFidelityEnv(
        articles_known=articles if condition == "known" else None,
        articles_unknown=articles if condition == "unknown" else None,
        context_len=ctx_len, predict_len=pred_len, max_steps=max_steps,
        max_content_options=max_content, show_targets=show_targets,
        show_absorb=show_absorb,
    )
    env.set_tools(wm, tg)

    exact_matches = []
    step_counts = []
    submit_count = 0
    generate_count = 0
    total_steps = 0

    for _ in range(n_eps):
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

            if info.get("chosen") == CTRL_SUBMIT:
                submit_count += 1
            elif info.get("chosen") == CTRL_GENERATE:
                generate_count += 1
            total_steps += 1

        if "exact_match" in info:
            exact_matches.append(info["exact_match"])
            step_counts.append(info["step"])

    avg_exact = sum(exact_matches) / len(exact_matches) if exact_matches else 0
    avg_steps = sum(step_counts) / len(step_counts) if step_counts else 0
    submit_rate = submit_count / max(total_steps, 1)
    gen_rate = generate_count / max(total_steps, 1)

    return avg_exact, avg_steps, submit_rate, gen_rate


def train_batch(wm, an, tg, known_articles, unknown_articles,
                ctx_len, pred_len, batch_size=5, optimizer=None, max_steps=30,
                max_content=8, show_targets=True, show_absorb=True):
    """One PPO training batch. Returns avg reward."""
    env = TextFidelityEnv(
        articles_known=known_articles,
        articles_unknown=unknown_articles,
        context_len=ctx_len, predict_len=pred_len, max_steps=max_steps,
        max_content_options=max_content, show_targets=show_targets,
        show_absorb=show_absorb,
    )
    env.set_tools(wm, tg)

    all_steps = []
    rewards_ep = []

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
        rewards_ep.append(sum(rews))

        # GAE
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

    if not all_steps:
        return 0.0

    # Group by option width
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

    return sum(rewards_ep) / max(len(rewards_ep), 1)


def main():
    train_seqs, known_articles, unknown_articles = prepare_data()
    wm, an, tg = build_models(train_seqs, known_articles)

    optimizer = torch.optim.Adam(an.parameters(), lr=1e-4)

    # Curriculum stages: (ctx, pred, max_steps, eps, max_content, show_targets, show_absorb)
    # Stage 0-1: heavily constrained (2 content, no targets/absorb) — workflow discovery
    # Stage 2+: gradually expand options toward full action space
    stages = [
        (5,  1, 6,  300, 2, False, False),  # Stage 0: minimal — 2 content, ~4 options total
        (5,  1, 8,  200, 4, False, False),  # Stage 1: slightly more content options
        (5,  3, 12, 300, 4, False, True),   # Stage 2: predict 3, add absorb
        (8,  3, 15, 200, 6, True,  True),   # Stage 3: add targets, more content
        (10, 5, 25, 300, 8, True,  True),   # Stage 4: full options, target difficulty
    ]

    batch_size = 5

    for stage_i, (ctx_len, pred_len, max_st, n_eps, max_co, show_tgt, show_abs) in enumerate(stages):
        n_rounds = n_eps // batch_size
        print(f"\n{'═' * 70}")
        print(f"  STAGE {stage_i}: ctx={ctx_len} pred={pred_len} "
              f"max_steps={max_st} content≤{max_co} "
              f"tgt={'Y' if show_tgt else 'N'} abs={'Y' if show_abs else 'N'} "
              f"({n_eps} eps)")
        print(f"{'═' * 70}")

        env_kw = dict(max_steps=max_st, max_content=max_co,
                      show_targets=show_tgt, show_absorb=show_abs)

        # Pre-eval
        ex, steps, sub_r, gen_r = eval_quick(
            wm, an, tg, known_articles, "known", ctx_len, pred_len, **env_kw)
        print(f"  Pre-train: exact={ex:.1%} steps={steps:.1f} "
              f"submit={sub_r:.1%} generate={gen_r:.1%}")

        for r in range(n_rounds):
            avg_rew = train_batch(
                wm, an, tg, known_articles, unknown_articles,
                ctx_len, pred_len, batch_size, optimizer, **env_kw)

            # Periodic eval
            if (r + 1) % max(1, n_rounds // 4) == 0:
                ex, steps, sub_r, gen_r = eval_quick(
                    wm, an, tg, known_articles, "known", ctx_len, pred_len,
                    **env_kw)
                print(f"  Round {(r+1)*batch_size:>4}/{n_eps} eps: "
                      f"exact={ex:.1%} steps={steps:.1f} "
                      f"submit={sub_r:.1%} generate={gen_r:.1%} "
                      f"rew={avg_rew:.3f}")

        # Post-eval on both conditions
        for cond, arts in [("known", known_articles), ("unknown", unknown_articles)]:
            ex, steps, sub_r, gen_r = eval_quick(
                wm, an, tg, arts, cond, ctx_len, pred_len, **env_kw)
            print(f"  Post [{cond:>7}]: exact={ex:.1%} steps={steps:.1f} "
                  f"submit={sub_r:.1%} generate={gen_r:.1%}")

    # Final cross-condition eval
    print(f"\n{'═' * 70}")
    print(f"  FINAL EVALUATION")
    print(f"{'═' * 70}")

    configs = [(5, 1), (5, 3), (8, 1), (8, 3), (10, 5)]
    print(f"  {'Config':<20} {'Known':>7} {'Unknown':>8} {'Δ':>7} {'Steps':>6}")
    print(f"  {'─' * 52}")

    for ctx_len, pred_len in configs:
        kx, ks, _, _ = eval_quick(
            wm, an, tg, known_articles, "known", ctx_len, pred_len)
        ux, us, _, _ = eval_quick(
            wm, an, tg, unknown_articles, "unknown", ctx_len, pred_len)
        tag = f"ctx={ctx_len:>2} pred={pred_len:>2}"
        delta = kx - ux
        print(f"  {tag:<20} {kx:>6.1%} {ux:>7.1%} {delta:>+6.1%} {ks:>6.1f}")


if __name__ == "__main__":
    main()
