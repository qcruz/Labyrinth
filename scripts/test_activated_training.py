#!/usr/bin/env python3
"""Train WordRel D1 using activation-based scoring.

Loads the existing WM + fresh AN (sized for 14 channels), trains with PPO
for 25 epochs, reports accuracy. Compares to a baseline run with structured
scoring using the same fresh AN approach.

Usage:
    python3 -u scripts/test_activated_training.py
"""

import sys, os, random, time
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.word_relations import WordRelationsEnv

CKPT = "checkpoints/incremental_v18_sparse.pt"
EPOCHS = 25
EPS_PER_EPOCH = 5
DIFFICULTY = 1
MAX_ROUNDS = 20


def load_wm():
    cp = torch.load(CKPT, weights_only=False)
    wm = TokenGraphWorldModel()
    wm.load_state_dict(cp["wm_state"], strict=False)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def build_an(wm, num_signals):
    """Build fresh AN sized for the given number of signals."""
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=num_signals,
        component_splits=wm.compact_component_splits())


def collect_episodes(wm, an, env, batch_size, use_activated=False):
    """Collect episodes for PPO training."""
    all_steps = []
    submit_samples = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        env.reset(); wm.reset_memory(); done = False

        if use_activated:
            ctx_tokens = env.get_context_tokens()
            wm.activate_context(ctx_tokens)

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
                if use_activated:
                    wm.activate_context(tokens)

            if use_activated:
                ctx_t, opt_t = wm.get_compact_state_activated(
                    env.get_option_tokens())
            else:
                ctx_t, opt_t = wm.get_compact_state_structured(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())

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
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1
            if "submit_data" in info:
                sd = info["submit_data"]
                submit_samples.append((sd["ctx_t"], sd["opt_t"], sd["correct_idx"]))

            # Re-activate on new question
            if use_activated and info.get("new_question"):
                new_ctx = env.get_context_tokens()
                wm.clear_context_activation()
                wm.activate_context(new_ctx)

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

    acc = total_correct / max(total_attempts, 1)
    return all_steps, acc, control_counts, submit_samples


def ppo_update(an, all_steps, optimizer, cw_optimizer=None,
               entropy_coeff=0.08, submit_samples=None):
    """Standard PPO update with scoring head training."""
    if not all_steps:
        return
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0); total_steps = 0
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

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Scoring head CE training
    if submit_samples and hasattr(an, 'scoring_head'):
        by_width_s = {}
        for ctx_t, opt_t, cidx in submit_samples:
            if cidx < 0 or cidx >= opt_t.shape[0]:
                continue
            n = opt_t.shape[0]
            by_width_s.setdefault(n, []).append((ctx_t, opt_t, cidx))

        sh_loss = torch.tensor(0.0)
        sh_n = 0
        for width, samples in by_width_s.items():
            opt_b = torch.stack([s[1] for s in samples])
            tgt_b = torch.tensor([s[2] for s in samples], dtype=torch.long)
            n_data_ch = opt_b.shape[2] - 1
            wm_channels = opt_b[:, :, :n_data_ch]
            ch_min = wm_channels.min(dim=1, keepdim=True).values
            ch_range = wm_channels.max(dim=1, keepdim=True).values - ch_min + 1e-8
            norm_channels = (wm_channels - ch_min) / ch_range
            scores = an.scoring_head(norm_channels).squeeze(-1)
            sh_loss = sh_loss + F.cross_entropy(scores, tgt_b) * len(samples)
            sh_n += len(samples)

        if sh_n > 0:
            opt = cw_optimizer if cw_optimizer is not None else optimizer
            opt.zero_grad()
            (sh_loss / sh_n).backward()
            torch.nn.utils.clip_grad_norm_(an.scoring_head.parameters(), 0.5)
            opt.step()


def train_run(wm, use_activated, label):
    """Run full training and return results."""
    num_signals = wm.activated_num_signals() if use_activated else wm.compact_num_signals()
    an = build_an(wm, num_signals)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)

    env = WordRelationsEnv(difficulty=DIFFICULTY, max_rounds=MAX_ROUNDS)
    env.set_tools(wm, an=an, use_activated=use_activated)
    env._enabled_controls = {"optionState", "submit", "decompose", "review",
                             "evaluate", "absorb", "retrieve", "generate"}

    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"  WordRel D{DIFFICULTY}, {EPOCHS} epochs × {EPS_PER_EPOCH} eps")
    print(f"  AN signals: {num_signals}, scoring_head: {an.scoring_head[0].in_features}→32→1")
    print(f"{'='*60}")

    t0 = time.time()
    for ep in range(EPOCHS):
        steps, acc, controls, subs = collect_episodes(
            wm, an, env, EPS_PER_EPOCH, use_activated=use_activated)
        ppo_update(an, steps, optimizer, cw_optimizer, submit_samples=subs)

        ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(controls.items()))
        elapsed = time.time() - t0
        print(f"  ep {ep+1:3d}: acc={acc:.0%}  [{elapsed:.0f}s]  {ctrl_str}", flush=True)

    total_time = time.time() - t0
    print(f"  Total: {total_time:.0f}s ({total_time/EPOCHS:.1f}s/ep)")
    return an


def main():
    random.seed(42); torch.manual_seed(42)
    wm = load_wm()

    # A: Structured (baseline)
    random.seed(42); torch.manual_seed(42)
    an_struct = train_run(wm, use_activated=False, label="A: Structured scoring (current)")

    # B: Activation-based
    random.seed(42); torch.manual_seed(42)
    an_act = train_run(wm, use_activated=True, label="B: Activation-based scoring")

    print(f"\n{'='*60}")
    print("Done. Compare accuracy trends and speed above.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
