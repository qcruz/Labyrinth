#!/usr/bin/env python3
"""Training diagnostic: decompose → optionState → submit with confidence tracking.

Tracks per-step:
  - AN confidence head output for each candidate option
  - Whether the answer was in the candidate list
  - Whether the AN picked correctly when the answer was present
  - Confidence calibration: high conf on correct picks, low conf on wrong/impossible

Goal: observe whether the AN learns to discriminate answer quality AND
recognize when it doesn't know the answer.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.control_env import ALL_CONTROL_TOKENS
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences,
)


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


def collect_episodes(wm, an, env, batch_size=10):
    """Collect episodes with detailed confidence tracking."""
    all_steps = []
    # Confidence diagnostics
    diag = {
        "total_submits": 0,
        "answer_present": 0,
        "correct_when_present": 0,
        "impossible_submits": 0,
        "conf_correct": [],      # confidence when AN picked correctly
        "conf_wrong": [],        # confidence when AN picked wrong (answer was present)
        "conf_impossible": [],   # confidence when answer wasn't in candidates
        "num_candidates": [],    # how many candidates per submit
        "decompose_count": 0,
    }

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

            if info.get("control") == "decompose":
                diag["decompose_count"] += 1

            # Track confidence on content selection
            if info.get("content_selected") is not None:
                diag["total_submits"] += 1
                conf = info.get("confidence", 0.5)
                n_cands = len(info.get("content_options", []))
                diag["num_candidates"].append(n_cands)

                if info.get("impossible_selection"):
                    diag["impossible_submits"] += 1
                    diag["conf_impossible"].append(conf)
                elif info.get("correct"):
                    diag["answer_present"] += 1
                    diag["correct_when_present"] += 1
                    diag["conf_correct"].append(conf)
                else:
                    diag["answer_present"] += 1
                    diag["conf_wrong"].append(conf)

            # Content selection training step
            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx = info["_content_ctx"]
                c_opts = info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_action = c_logits.argmax().item()
                    c_dist = torch.distributions.Categorical(
                        F.softmax(c_logits, dim=-1))
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                step_idx = len(rews) - 1
                content_steps.append((step_idx, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))

        if not rews:
            continue

        # Insert content selection steps for training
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

    return all_steps, diag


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


def print_diag(label, diag):
    """Print confidence diagnostics for one epoch."""
    total = diag["total_submits"]
    present = diag["answer_present"]
    correct = diag["correct_when_present"]
    impossible = diag["impossible_submits"]

    acc_when_present = correct / max(present, 1)

    avg_conf_correct = (sum(diag["conf_correct"]) / len(diag["conf_correct"])
                        if diag["conf_correct"] else 0.0)
    avg_conf_wrong = (sum(diag["conf_wrong"]) / len(diag["conf_wrong"])
                      if diag["conf_wrong"] else 0.0)
    avg_conf_impossible = (sum(diag["conf_impossible"]) / len(diag["conf_impossible"])
                           if diag["conf_impossible"] else 0.0)

    avg_cands = (sum(diag["num_candidates"]) / len(diag["num_candidates"])
                 if diag["num_candidates"] else 0)

    decomp_rate = diag["decompose_count"] / max(total, 1)

    print(f"  {label}: submits={total} | present={present}({present*100//max(total,1)}%) "
          f"impossible={impossible}({impossible*100//max(total,1)}%) | "
          f"acc_when_present={acc_when_present:.1%} | "
          f"avg_cands={avg_cands:.1f} | decomp/sub={decomp_rate:.1f}")
    print(f"    conf: correct={avg_conf_correct:.3f}  wrong={avg_conf_wrong:.3f}  "
          f"impossible={avg_conf_impossible:.3f}  "
          f"(gap={avg_conf_correct - avg_conf_wrong:+.3f}, "
          f"imp_gap={avg_conf_correct - avg_conf_impossible:+.3f})")


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    # D1 env (legacy optionState — predefined options)
    env_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                  enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    # D2 env with decompose (context filter optionState)
    env_d2 = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=10,
                                  enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # ── Phase 1: D1 only (build signal reading) ──
    print("\n=== Phase 1: D1 Training (30 eps) ===")
    for ep in range(30):
        steps, d1_diag = collect_episodes(wm, an, env_d1, batch_size=10)
        ent = 0.15 if ep < 15 else 0.08
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        if ep % 10 == 0 or ep == 29:
            print_diag(f"D1 ep {ep+1:3d}", d1_diag)

    # ── Phase 2: Interleaved D1+D2 ──
    print("\n=== Phase 2: Interleaved D1+D2 (100 eps) ===")
    for ep in range(100):
        steps_d1, d1_diag = collect_episodes(wm, an, env_d1, batch_size=5)
        steps_d2, d2_diag = collect_episodes(wm, an, env_d2, batch_size=5)

        all_steps = steps_d1 + steps_d2
        ent = 0.12 if ep < 30 else 0.06
        ppo_update(an, all_steps, optimizer, entropy_coeff=ent)

        if ep % 10 == 0 or ep == 99:
            print_diag(f"D1 ep {ep+1:3d}", d1_diag)
            print_diag(f"D2 ep {ep+1:3d}", d2_diag)

    # ── Phase 3: Final eval ──
    print("\n=== Phase 3: Final Evaluation (no training) ===")
    _, d1_final = collect_episodes(wm, an, env_d1, batch_size=20)
    _, d2_final = collect_episodes(wm, an, env_d2, batch_size=20)
    print_diag("D1 final", d1_final)
    print_diag("D2 final", d2_final)

    print("\nDone.")


if __name__ == "__main__":
    main()
