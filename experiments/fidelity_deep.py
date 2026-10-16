"""
Deep training on a single fidelity stage to stabilize the workflow.

Focus: predict_len=1, constrained options, 1000 episodes.
Goal: lock in generate→write→submit before scaling up.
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
    print(f"Train: {len(train_seqs)} | Known: {len(known_articles)} "
          f"| Unknown: {len(unknown_articles)}")
    return train_seqs, known_articles, unknown_articles


def build_models(train_seqs, known_articles):
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "checkpoints", "leading_model.pt")
    result = load_checkpoint(ckpt_path)
    wm, an = result["wm"], result["an"]
    print(f"WM: {wm.get_diagnostics()['total_nodes']} nodes")

    tg = TextGenTool()
    tg.build_vocab(train_seqs)
    for token in wm.vocab:
        if token not in tg.token_to_id:
            tg.token_to_id[token] = len(tg.token_to_id)
    tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}

    print(f"Training TextGen...")
    t0 = time.time()
    tg.train(train_seqs, epochs=15, lr=1e-3, verbose=False)
    print(f"TextGen trained in {time.time() - t0:.0f}s")

    print(f"Absorbing {len(known_articles)} known articles...")
    for seq in known_articles:
        wm.observe_sequence(seq)
    return wm, an, tg


def eval_episodes(wm, an, tg, articles, condition, ctx_len, pred_len,
                  max_steps, max_content, show_targets, show_absorb,
                  auto_generate=False, n_eps=30):
    env = TextFidelityEnv(
        articles_known=articles if condition == "known" else None,
        articles_unknown=articles if condition == "unknown" else None,
        context_len=ctx_len, predict_len=pred_len, max_steps=max_steps,
        max_content_options=max_content, show_targets=show_targets,
        show_absorb=show_absorb, auto_generate=auto_generate,
    )
    env.set_tools(wm, tg)

    exact_matches, step_counts = [], []
    submit_count, generate_count, write_count, total_steps = 0, 0, 0, 0
    rewards = []

    for _ in range(n_eps):
        env.reset()
        wm.reset_memory()
        done = False
        ep_reward = 0.0
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits.flatten(), dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            ep_reward += reward

            chosen = info.get("chosen", "")
            if chosen == CTRL_SUBMIT:
                submit_count += 1
            elif chosen == CTRL_GENERATE:
                generate_count += 1
            elif info.get("action") == "write":
                write_count += 1
            total_steps += 1

        if "exact_match" in info:
            exact_matches.append(info["exact_match"])
            step_counts.append(info["step"])
        rewards.append(ep_reward)

    n = max(len(exact_matches), 1)
    return {
        "exact": sum(exact_matches) / n if exact_matches else 0,
        "steps": sum(step_counts) / n if step_counts else 0,
        "submit%": submit_count / max(total_steps, 1) * 100,
        "generate%": generate_count / max(total_steps, 1) * 100,
        "write%": write_count / max(total_steps, 1) * 100,
        "reward": sum(rewards) / max(len(rewards), 1),
    }


def train_batch(wm, an, tg, known, unknown, ctx_len, pred_len,
                max_steps, max_content, show_targets, show_absorb,
                batch_size, optimizer, auto_generate=False):
    env = TextFidelityEnv(
        articles_known=known, articles_unknown=unknown,
        context_len=ctx_len, predict_len=pred_len, max_steps=max_steps,
        max_content_options=max_content, show_targets=show_targets,
        show_absorb=show_absorb, auto_generate=auto_generate,
    )
    env.set_tools(wm, tg)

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


def main():
    train_seqs, known, unknown = prepare_data()
    wm, an, tg = build_models(train_seqs, known)
    optimizer = torch.optim.Adam(an.parameters(), lr=1e-4)

    batch_size = 5

    def run_phase(name, n_eps, env_kw, lr=None):
        nonlocal optimizer
        if lr is not None:
            optimizer = torch.optim.Adam(an.parameters(), lr=lr)

        print(f"\n{'═' * 70}")
        print(f"  {name} ({n_eps} eps, lr={lr or 'same'})")
        print(f"{'═' * 70}")

        r = eval_episodes(wm, an, tg, known, "known", **env_kw)
        print(f"  Pre:   exact={r['exact']:.1%} steps={r['steps']:.1f} "
              f"sub={r['submit%']:.1f}% gen={r['generate%']:.1f}% "
              f"write={r['write%']:.1f}% rew={r['reward']:.3f}")

        for i in range(n_eps // batch_size):
            train_batch(wm, an, tg, known, unknown, batch_size=batch_size,
                        optimizer=optimizer, **env_kw)
            if (i + 1) % 20 == 0:
                r = eval_episodes(wm, an, tg, known, "known", **env_kw, n_eps=20)
                print(f"  {(i+1)*batch_size:>4} eps: exact={r['exact']:.1%} "
                      f"steps={r['steps']:.1f} sub={r['submit%']:.1f}% "
                      f"gen={r['generate%']:.1f}% write={r['write%']:.1f}% "
                      f"rew={r['reward']:.3f}")

        for cond, arts in [("known", known), ("unknown", unknown)]:
            r = eval_episodes(wm, an, tg, arts, cond, **env_kw)
            print(f"  Final [{cond:>7}]: exact={r['exact']:.1%} "
                  f"steps={r['steps']:.1f} sub={r['submit%']:.1f}% "
                  f"gen={r['generate%']:.1f}% rew={r['reward']:.3f}")

    # ── Phase 1: AUTO-GENERATE, learn SUBMIT only (pred=1) ──
    # Higher LR to override 17-domain prior
    run_phase("PHASE 1: Auto-gen + submit (pred=1)",
              600,
              dict(ctx_len=5, pred_len=1, max_steps=6, max_content=4,
                   show_targets=False, show_absorb=False, auto_generate=True),
              lr=5e-4)

    # ── Phase 2: Auto-generate, harder predictions (pred=3) ──
    run_phase("PHASE 2: Auto-gen + submit (pred=3)",
              500,
              dict(ctx_len=8, pred_len=3, max_steps=10, max_content=4,
                   show_targets=False, show_absorb=False, auto_generate=True))

    # ── Phase 3: Remove auto-generate, same options ──
    # LR stays at 5e-4 — one new control at a time
    run_phase("PHASE 3: Manual gen + submit (pred=3)",
              500,
              dict(ctx_len=8, pred_len=3, max_steps=15, max_content=4,
                   show_targets=False, show_absorb=False, auto_generate=False))

    # ── Phase 4: Scale predictions, keep same controls ──
    # Lower LR to consolidate — don't add new controls, just harder task
    run_phase("PHASE 4: Manual gen + submit (pred=5)",
              500,
              dict(ctx_len=10, pred_len=5, max_steps=20, max_content=6,
                   show_targets=False, show_absorb=False, auto_generate=False),
              lr=3e-4)

    # ── Phase 5: Add absorb (ONE new control) ──
    run_phase("PHASE 5: + absorb (pred=5)",
              300,
              dict(ctx_len=10, pred_len=5, max_steps=20, max_content=6,
                   show_targets=False, show_absorb=True, auto_generate=False))

    # ── Phase 6: Add targets ──
    run_phase("PHASE 6: + targets (pred=5)",
              300,
              dict(ctx_len=10, pred_len=5, max_steps=25, max_content=8,
                   show_targets=True, show_absorb=True, auto_generate=False))

    # Final eval
    print(f"\n{'═' * 70}")
    print(f"  FINAL EVALUATION")
    print(f"{'═' * 70}")

    for ctx, pred in [(5, 1), (5, 3), (8, 3), (10, 5), (15, 8)]:
        kw = dict(ctx_len=ctx, pred_len=pred, max_steps=25, max_content=6,
                  show_targets=True, show_absorb=True, auto_generate=False)
        rk = eval_episodes(wm, an, tg, known, "known", **kw)
        ru = eval_episodes(wm, an, tg, unknown, "unknown", **kw)
        tag = f"ctx={ctx:>2} pred={pred:>2}"
        delta = rk['exact'] - ru['exact']
        print(f"  {tag}  known={rk['exact']:.1%} unknown={ru['exact']:.1%} "
              f"Δ={delta:>+.1%}  steps={rk['steps']:.1f}/{ru['steps']:.1f} "
              f"sub={rk['submit%']:.1f}%/{ru['submit%']:.1f}%")


if __name__ == "__main__":
    main()
