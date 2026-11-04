#!/usr/bin/env python3
"""Training diagnostic: equivalence recognition with true/false questions.

Tests whether the AN learns to recognize equivalent mathematical expressions.
Mixes computation questions (find the answer) with true/false questions
(is this equation correct?).

Key metrics:
  - True/false accuracy: can the AN discriminate TRUE from FALSE?
  - Confidence calibration: higher conf on correct TRUE/FALSE picks?
  - Cross-operation recognition: does accuracy improve on "a*b = c+d?" format?
  - Comparison: true/false vs computation accuracy over training

Goal: greater than random (50%) on true/false = AN is learning to read
equivalence signals from WM context.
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
    generate_property_sequences, generate_true_false_sequences,
)


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    data += generate_true_false_sequences(count=500, max_val=20)
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)

    # Verify TRUE/FALSE tokens are in WM
    for tok in ["TRUE", "FALSE"]:
        if tok in wm.vocab:
            tid = wm.vocab[tok]
            n_neighbors = len(wm._neighbors.get(tid, set()))
            print(f"  WM token '{tok}': id={tid}, neighbors={n_neighbors}")
        else:
            print(f"  WARNING: '{tok}' not in WM vocab!")

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def collect_episodes(wm, an, env, batch_size=10):
    """Collect episodes with true/false vs computation tracking."""
    all_steps = []
    diag = {
        "total_submits": 0,
        "tf_total": 0, "tf_correct": 0,
        "tf_true_total": 0, "tf_true_correct": 0,
        "tf_false_total": 0, "tf_false_correct": 0,
        "tf_cross_op_total": 0, "tf_cross_op_correct": 0,
        "compute_total": 0, "compute_correct": 0,
        "conf_tf_correct": [], "conf_tf_wrong": [],
        "conf_compute_correct": [], "conf_compute_wrong": [],
        "answer_present": 0,
        "impossible_submits": 0,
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

            # Track per-question-type diagnostics
            if info.get("content_selected") is not None:
                diag["total_submits"] += 1
                conf = info.get("confidence", 0.5)
                is_tf = info.get("is_true_false", False)
                correct = info.get("correct", False)

                if info.get("impossible_selection"):
                    diag["impossible_submits"] += 1
                    diag["answer_present"] += 1  # count for rate
                elif is_tf:
                    diag["tf_total"] += 1
                    diag["answer_present"] += 1
                    if correct:
                        diag["tf_correct"] += 1
                        diag["conf_tf_correct"].append(conf)
                    else:
                        diag["conf_tf_wrong"].append(conf)

                    # Track TRUE vs FALSE ground truth
                    expected = info.get("expected", "")
                    if expected == "TRUE":
                        diag["tf_true_total"] += 1
                        if correct:
                            diag["tf_true_correct"] += 1
                    elif expected == "FALSE":
                        diag["tf_false_total"] += 1
                        if correct:
                            diag["tf_false_correct"] += 1

                    # Cross-op: context has two operators
                    ctx = info.get("content_options", [])
                    context = env.context_tokens if hasattr(env, 'context_tokens') else []
                    ops_in_ctx = sum(1 for t in context if t in ("+", "-", "*", "/"))
                    if ops_in_ctx >= 2:
                        diag["tf_cross_op_total"] += 1
                        if correct:
                            diag["tf_cross_op_correct"] += 1
                else:
                    diag["compute_total"] += 1
                    diag["answer_present"] += 1
                    if correct:
                        diag["compute_correct"] += 1
                        diag["conf_compute_correct"].append(conf)
                    else:
                        diag["conf_compute_wrong"].append(conf)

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
            conf = an.last_confidence  # [batch, num_options]
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_batch)
            ratio = torch.exp(nlp - olp_batch)

            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_batch)
                        - entropy_coeff * dist.entropy().mean())

            # Per-option confidence BCE: mean confidence vs correctness flag
            mean_conf = conf.mean(dim=-1) if conf.dim() > 1 else conf
            bce_loss = F.binary_cross_entropy(mean_conf, corr_batch)

            batch_loss = ppo_loss + 0.5 * bce_loss
            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def print_diag(label, diag):
    total = diag["total_submits"]
    tf = diag["tf_total"]
    tf_acc = diag["tf_correct"] / max(tf, 1)
    comp = diag["compute_total"]
    comp_acc = diag["compute_correct"] / max(comp, 1)

    tf_true_acc = diag["tf_true_correct"] / max(diag["tf_true_total"], 1)
    tf_false_acc = diag["tf_false_correct"] / max(diag["tf_false_total"], 1)
    tf_cross_acc = diag["tf_cross_op_correct"] / max(diag["tf_cross_op_total"], 1)

    conf_tf_c = (sum(diag["conf_tf_correct"]) / len(diag["conf_tf_correct"])
                 if diag["conf_tf_correct"] else 0.0)
    conf_tf_w = (sum(diag["conf_tf_wrong"]) / len(diag["conf_tf_wrong"])
                 if diag["conf_tf_wrong"] else 0.0)
    conf_comp_c = (sum(diag["conf_compute_correct"]) / len(diag["conf_compute_correct"])
                   if diag["conf_compute_correct"] else 0.0)
    conf_comp_w = (sum(diag["conf_compute_wrong"]) / len(diag["conf_compute_wrong"])
                   if diag["conf_compute_wrong"] else 0.0)

    impossible = diag["impossible_submits"]

    print(f"  {label}: submits={total} | T/F={tf}({tf_acc:.1%}) compute={comp}({comp_acc:.1%}) impossible={impossible}")
    if tf > 0:
        print(f"    T/F breakdown: TRUE={diag['tf_true_total']}({tf_true_acc:.1%}) "
              f"FALSE={diag['tf_false_total']}({tf_false_acc:.1%}) "
              f"cross-op={diag['tf_cross_op_total']}({tf_cross_acc:.1%})")
        print(f"    T/F conf: correct={conf_tf_c:.3f} wrong={conf_tf_w:.3f} "
              f"(gap={conf_tf_c - conf_tf_w:+.3f})")
    if comp > 0:
        print(f"    compute conf: correct={conf_comp_c:.3f} wrong={conf_comp_w:.3f} "
              f"(gap={conf_comp_c - conf_comp_w:+.3f})")


def main():
    random.seed(42); torch.manual_seed(42)

    print("Building WM with TRUE/FALSE teaching data...")
    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    # D1: direct compute + true/false (no decompose needed)
    env_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=20, max_steps_per_round=4,
                                  enabled_controls=["optionState", "submit"])
    env_d1.set_tools(wm, an=an)

    # D2: one-hop + true/false cross-op (with decompose)
    env_d2 = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=10,
                                  enabled_controls=["decompose", "optionState", "submit"])
    env_d2.set_tools(wm, an=an)

    # ── Phase 1: D1 only (200 eps) — stabilize compute + T/F ──
    print("\n=== Phase 1: D1 Only Training (200 eps) ===")
    for ep in range(200):
        steps, d1_diag = collect_episodes(wm, an, env_d1, batch_size=10)
        ent = 0.15 if ep < 30 else (0.08 if ep < 100 else 0.04)
        ppo_update(an, steps, optimizer, entropy_coeff=ent)
        if ep % 25 == 0 or ep == 199:
            print_diag(f"D1 ep {ep+1:3d}", d1_diag)

    # ── Phase 2: Final eval (D1 and D2 zero-shot) ──
    print("\n=== Phase 2: Final Evaluation (no training) ===")
    _, d1_final = collect_episodes(wm, an, env_d1, batch_size=20)
    _, d2_final = collect_episodes(wm, an, env_d2, batch_size=20)
    print_diag("D1 final", d1_final)
    print_diag("D2 final", d2_final)

    # Key question: is T/F accuracy > 50% (random)?
    tf_acc = d2_final["tf_correct"] / max(d2_final["tf_total"], 1)
    print(f"\n*** D2 True/False accuracy: {tf_acc:.1%} "
          f"({'ABOVE' if tf_acc > 0.55 else 'AT'} random) ***")

    print("\nDone.")


if __name__ == "__main__":
    main()
