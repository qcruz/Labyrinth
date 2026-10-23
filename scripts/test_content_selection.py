#!/usr/bin/env python3
"""Quick test: does content selection training improve accuracy above random?

Trains only on FactsQA for a small number of episodes, tracking content
selection accuracy to see if the AN learns to discriminate answer options.
"""

import sys, os, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.facts_qa import FactsQAEnv
from src.data_generators.facts_generator import generate_facts_teaching_set


def build_wm(seed=42):
    wm = TokenGraphWorldModel()
    data = generate_facts_teaching_set()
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


def collect_episodes(wm, an, env, batch_size=5):
    """Same as train_leading_model.py but focused on one env."""
    all_steps = []
    total_content_correct = 0
    total_content_attempts = 0

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        content_steps = []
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

            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx = info["_content_ctx"]
                c_opts = info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_dist = torch.distributions.Categorical(
                        F.softmax(c_logits, dim=-1))
                    c_action = c_logits.argmax().item()
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                step_idx = len(rews) - 1
                content_steps.append((step_idx, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))
                # Track accuracy
                total_content_attempts += 1
                if c_action == c_correct:
                    total_content_correct += 1

        if not rews:
            continue

        for insert_idx, c_ctx, c_opts, c_action, c_lp, c_val, c_correct_idx in reversed(content_steps):
            c_reward = rews[insert_idx]
            c_correct_flag = 1.0 if c_action == c_correct_idx else 0.0
            pos = insert_idx + 1
            ctxs.insert(pos, c_ctx)
            opts_list.insert(pos, c_opts)
            actions.insert(pos, c_action)
            lps.insert(pos, c_lp)
            vals.insert(pos, c_val)
            rews.insert(pos, c_reward)
            corrects.insert(pos, c_correct_flag)

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))

    content_acc = total_content_correct / max(total_content_attempts, 1)
    return all_steps, content_acc, total_content_attempts


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.05):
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
                        - entropy_coeff * dist.entropy().mean())
            bce_loss = F.binary_cross_entropy(conf, corr_batch)
            batch_loss = ppo_loss + 0.5 * bce_loss
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM + AN...")
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Single round per episode — clearer signal per episode
    env = FactsQAEnv(difficulty=1, max_rounds=3, max_steps_per_round=4)
    env.set_tools(wm, an=an)

    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    print(f"\nTraining FactsQA: 500 episodes, batch=10, max_rounds=3")
    print(f"Random baseline for 5-choice: 20%")
    print("-" * 60)

    window_correct = 0
    window_attempts = 0

    for ep in range(50):  # 50 batches of 10 = 500 episodes
        steps, content_acc, n_attempts = collect_episodes(wm, an, env, batch_size=10)

        # Running accuracy window
        window_correct += int(content_acc * n_attempts)
        window_attempts += n_attempts
        if ep % 10 == 9:
            win_acc = window_correct / max(window_attempts, 1)
            print(f"  >> Window avg (last 100 eps): {win_acc:.1%} "
                  f"({window_correct}/{window_attempts})")
            window_correct = 0
            window_attempts = 0

        ppo_update(an, steps, optimizer, entropy_coeff=0.10 if ep < 20 else 0.05)

        if ep % 5 == 0 or ep == 49:
            print(f"Batch {ep+1:3d} | content_acc={content_acc:.1%} "
                  f"({n_attempts} attempts) | steps={len(steps)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
