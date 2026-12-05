#!/usr/bin/env python3
"""Focused training: 5 core domains, progressive control introduction.

Goal: get optionState→submit workflow stable first, then layer in
retrieve, queries, enrichment tokens. Observe novelty head, confidence,
and control usage at each phase.
"""

import sys, os, random, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.token_math import TokenMathEnv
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
        input_size=0, num_actions=5,
        hidden_size=96, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.activated_num_signals())


def make_domains(wm, an, enabled_controls, difficulties=(1,)):
    """5 core domains with specified controls and difficulty mix."""
    domains = []
    for diff in difficulties:
        suffix = f"D{diff}"
        for name, cls in [
            ("FactsQA", FactsQAEnv),
            ("Category", CategoryMembershipEnv),
            ("Sequence", SequenceCompletionEnv),
            ("Equiv", EquivalenceProofEnv),
            ("TokenMath", TokenMathEnv),
        ]:
            env = cls(difficulty=diff)
            env.set_tools(wm, an=an)
            env._enabled_controls = set(enabled_controls)
            domains.append((f"{name}{suffix}", env))
    return domains



def collect_episodes(wm, an, env, batch_size=5):
    """Collect episodes with novelty targets and submit training data."""
    all_steps = []
    submit_samples = []  # (ctx_t, opt_t, correct_idx) for channel weight training
    binary_conf_samples = []  # (ctx_t, opt_t, correct_bool) for text-output confidence training
    total_correct = 0
    total_attempts = 0
    ppl_sum = 0.0  # sum of |confidence - actual| for perplexity tracking
    ppl_count = 0
    control_counts = Counter()
    combo_counts = Counter()
    # Head alignment tracking at submit time
    head_conf_correct = []   # confidence when correct
    head_conf_wrong = []     # confidence when wrong
    head_nov_correct = []    # novelty when correct
    head_nov_wrong = []      # novelty when wrong
    head_rew_correct = []    # reward pred when correct
    head_rew_wrong = []      # reward pred when wrong
    qtype_agg = {}  # {q_type: [attempts, correct]} aggregated across episodes

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, nov_targets, rew_preds = \
            [], [], [], [], [], [], [], [], []
        current_combo = []  # track control sequence per submit cycle
        env.reset(); wm.reset_memory(); done = False

        ctx_tokens = env.get_initial_context()
        wm.activate_context(ctx_tokens)
        skip_decay = True  # don't decay the first step after activation

        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)

            # Per-step activation decay — fades stale signal gradually
            if not skip_decay:
                wm.step_decay_activation()
            skip_decay = False

            ctx_t, opt_t = wm.get_compact_state_activated(
                env.get_option_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            nov_targets.append(None)  # control-token novelty targets are meaningless; train on content at submit
            rp = getattr(an, 'last_reward_pred', None)
            if rp is not None and rp.dim() > 0:
                rew_preds.append(rp[action.item()].item())
            else:
                rew_preds.append(rp.item() if rp is not None else 0.0)
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            # Mark submit steps with actual correctness; non-submit steps get -1 sentinel
            if info.get("content_selected") is not None:
                corrects.append(1.0 if info.get("correct", False) else 0.0)
            else:
                corrects.append(-1.0)  # sentinel: not a submit step

            if "control" in info:
                ctrl = info["control"]
                control_counts[ctrl] += 1
                current_combo.append(ctrl)
                if ctrl == "«submit»":
                    combo_counts["→".join(current_combo)] += 1
                    current_combo = []
            if info.get("content_selected") is not None:
                total_attempts += 1
                actual = 1.0 if info.get("correct") else 0.0
                if info.get("correct"):
                    total_correct += 1
                # Aggregate per-question-type stats
                qt = info.get("q_type")
                if qt:
                    if qt not in qtype_agg:
                        qtype_agg[qt] = [0, 0]
                    qtype_agg[qt][0] += 1
                    if info.get("correct"):
                        qtype_agg[qt][1] += 1
                # Track perplexity: confidence calibration error
                conf = an.last_confidence
                _sd = info.get("submit_data")
                if conf is not None and _sd is not None and _sd.get("correct_idx", -1) >= 0:
                    # MC mode: per-option |conf_i - target_i| (target=1 correct, 0 wrong)
                    _cidx = _sd["correct_idx"]
                    if conf.dim() >= 1 and _cidx < conf.shape[-1]:
                        _targets = torch.zeros_like(conf)
                        _targets[_cidx] = 1.0
                        ppl_sum += (conf - _targets).abs().mean().item()
                        ppl_count += 1
                        c = conf[_cidx].item()
                    else:
                        c = conf.mean().item() if conf.dim() > 0 else conf.item()
                elif conf is not None:
                    # Text-output mode: |mean_confidence - actual_correctness|
                    c = conf.mean().item() if conf.dim() > 0 else conf.item()
                    ppl_sum += abs(c - actual)
                    ppl_count += 1
                else:
                    c = 0.5
                # Head alignment at submit: track all heads for correct vs wrong
                _c = c
                # Novelty prediction on content options at submit time
                if _sd is None:
                    _sd = info.get("submit_data")
                _n = 0.5
                if _sd is not None and _sd.get("opt_t") is not None:
                    with torch.no_grad():
                        _, _ = an((_sd["ctx_t"].unsqueeze(0), _sd["opt_t"].unsqueeze(0)))
                        _np = an.last_novelty
                    if _np is not None:
                        _np = _np.squeeze(0)
                        _n = _np.mean().item()  # mean over content options
                _rp = rew_preds[-1] if rew_preds else 0.0
                if info.get("correct"):
                    head_conf_correct.append(_c)
                    head_nov_correct.append(_n)
                    head_rew_correct.append(_rp)
                else:
                    head_conf_wrong.append(_c)
                    head_nov_wrong.append(_n)
                    head_rew_wrong.append(_rp)
            # Collect submit training data for channel weight head
            if "submit_data" in info:
                sd = info["submit_data"]
                submit_samples.append((sd["ctx_t"], sd["opt_t"], sd["correct_idx"],
                                       sd.get("novelty_targets")))
            elif info.get("content_selected") is not None:
                # Text-output mode: collect binary confidence sample
                binary_conf_samples.append((ctxs[-1].clone(), opts_list[-1].clone() if opts_list[-1] is not None else None,
                                            1.0 if info.get("correct") else 0.0))

            # Re-activate on new question (context changes per round)
            if info.get("new_question"):
                new_ctx = env.get_initial_context()
                wm.clear_context_activation()
                wm.activate_context(new_ctx)
                skip_decay = True

        if not rews:
            continue

        # Save original rewards for value head (before redistribution)
        orig_rews = list(rews)

        # ── Per-round reward redistribution (policy only) ──
        # Each round ends at a submit step (corrects[t] >= 0).
        # Sum all rewards in the round, divide equally across its steps.
        # This gives exploration controls (retrieve, decompose, etc.) direct
        # credit for the round's outcome instead of relying on GAE propagation.
        round_start = 0
        for t in range(len(rews)):
            if corrects[t] >= 0:  # submit step = round boundary
                round_len = t - round_start + 1
                round_total = sum(rews[round_start:t + 1])
                per_step = round_total / round_len
                for s in range(round_start, t + 1):
                    rews[s] = per_step
                round_start = t + 1
        # Any trailing steps after last submit (timeout) keep their original rewards

        # GAE for policy (redistributed rewards)
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]

        # GAE for value head (original rewards — preserves temporal structure)
        gae_v, nv_v = 0.0, 0.0; val_rets = []
        for t in reversed(range(len(orig_rews))):
            delta = orig_rews[t] + 0.99 * nv_v - vals[t]
            gae_v = delta + 0.99 * 0.95 * gae_v
            val_rets.insert(0, gae_v + vals[t]); nv_v = vals[t]

        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t],
                              nov_targets[t], rew_preds[t], rews[t],
                              val_rets[t]))

    acc = total_correct / max(total_attempts, 1)
    ppl = ppl_sum / max(ppl_count, 1)

    # Reward prediction diagnostics — submit steps only (corr sentinel >= 0)
    submit_steps = [s for s in all_steps if len(s) > 9 and s[6] >= 0]
    if submit_steps:
        rew_pred_errors = [abs(s[8] - s[9]) for s in submit_steps]
        rew_pred_mae = sum(rew_pred_errors) / len(rew_pred_errors)
        preds = [s[8] for s in submit_steps]
        actuals = [s[9] for s in submit_steps]
        mean_p = sum(preds) / len(preds)
        mean_a = sum(actuals) / len(actuals)
        cov = sum((p - mean_p) * (a - mean_a) for p, a in zip(preds, actuals))
        var_p = sum((p - mean_p) ** 2 for p in preds)
        var_a = sum((a - mean_a) ** 2 for a in actuals)
        denom = (var_p * var_a) ** 0.5
        rew_pred_corr = cov / denom if denom > 1e-8 else 0.0
    else:
        rew_pred_mae = 0.0
        rew_pred_corr = 0.0

    # Value head explained variance: 1 - Var(returns - V(s)) / Var(returns)
    # V(s) = return - advantage (since return = advantage + V(s) in GAE)
    if all_steps:
        vals_all = [s[5] - s[4] for s in all_steps]
        rets_all = [s[5] for s in all_steps]
        mean_r = sum(rets_all) / len(rets_all)
        var_ret = sum((r - mean_r) ** 2 for r in rets_all) / len(rets_all)
        residuals = [r - v for r, v in zip(rets_all, vals_all)]
        mean_res = sum(residuals) / len(residuals)
        var_res = sum((r - mean_res) ** 2 for r in residuals) / len(residuals)
        value_expl_var = 1.0 - var_res / var_ret if var_ret > 1e-8 else 0.0
    else:
        value_expl_var = 0.0

    # Head alignment: mean per-head value for correct vs wrong at submit
    def _mean(lst): return sum(lst) / len(lst) if lst else 0.0
    head_alignment = {
        "conf_correct": _mean(head_conf_correct),
        "conf_wrong": _mean(head_conf_wrong),
        "nov_correct": _mean(head_nov_correct),
        "nov_wrong": _mean(head_nov_wrong),
        "value_explained_var": value_expl_var,
        "rew_correct": _mean(head_rew_correct),
        "rew_wrong": _mean(head_rew_wrong),
        "n_correct": len(head_conf_correct),
        "n_wrong": len(head_conf_wrong),
    }
    return all_steps, acc, control_counts, combo_counts, submit_samples, ppl, rew_pred_mae, rew_pred_corr, head_alignment, qtype_agg, binary_conf_samples


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               submit_samples=None, scoring_an=None, scoring_optimizer=None,
               binary_conf_samples=None):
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
            val_ret_b = torch.tensor([s[10] for s in steps])  # value targets from original rewards
            corr_b = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            novelty_pred = an.last_novelty
            reward_pred = getattr(an, 'last_reward_pred', None)
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)

            ppo_loss = (-torch.min(ratio * adv_b,
                        torch.clamp(ratio, 0.8, 1.2) * adv_b).mean()
                        + 0.5 * F.smooth_l1_loss(v, val_ret_b)
                        - entropy_coeff * dist.entropy().mean())
            batch_loss = ppo_loss

            # Confidence trained separately on submit_samples with per-option targets
            # (correct option -> 1.0, wrong options -> 0.0)

            # Reward prediction loss — submit steps only.
            # Non-submit step rewards are small step costs with no content signal.
            submit_mask = corr_b >= 0
            if reward_pred is not None and reward_pred.dim() > 1 and submit_mask.any():
                actual_rew_b = torch.tensor([s[9] for s in steps])
                rp_for_action = reward_pred.gather(1, act_b.unsqueeze(1)).squeeze(1)
                rew_loss = F.mse_loss(rp_for_action[submit_mask], actual_rew_b[submit_mask])
                batch_loss = batch_loss + 0.3 * rew_loss

            # Novelty head is now trained separately on content options at submit time
            # (see submit_samples novelty training block below PPO update)

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

    # Content scoring training: supervised cross-entropy on submit data.
    # Uses a separate scoring transformer — dedicated to content discrimination
    # without competing with PPO control-token training.
    # Multiple passes (CE_PASSES) per batch — each domain only appears every
    # ~7 epochs, so a single CE step is far too slow for convergence.
    CE_PASSES = 5
    scorer = scoring_an or an
    scorer_opt = scoring_optimizer or optimizer
    if submit_samples:
        by_width_s = {}
        for sample in submit_samples:
            ctx_t, opt_t, cidx = sample[0], sample[1], sample[2]
            if cidx < 0 or cidx >= opt_t.shape[0]:
                continue
            n = opt_t.shape[0]
            by_width_s.setdefault(n, []).append((ctx_t, opt_t, cidx))

        # Pre-stack tensors once (reused across passes)
        width_batches = {}
        for width, samples in by_width_s.items():
            width_batches[width] = (
                torch.stack([s[0] for s in samples]),
                torch.stack([s[1] for s in samples]),
                torch.tensor([s[2] for s in samples], dtype=torch.long),
            )

        for _ce_pass in range(CE_PASSES):
            cs_loss = torch.tensor(0.0)
            cs_n = 0
            for width, (ctx_b, opt_b, tgt_b) in width_batches.items():
                logits, _ = scorer.forward((ctx_b, opt_b))
                cs_loss = cs_loss + F.cross_entropy(logits, tgt_b) * len(tgt_b)
                cs_n += len(tgt_b)

            if cs_n > 0:
                avg_cs_loss = cs_loss / cs_n
                scorer_opt.zero_grad()
                avg_cs_loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 0.5)
                scorer_opt.step()

        # Confidence head: per-option BCE on submit samples.
        # Correct option -> 1.0, wrong options -> 0.0.
        # Uses policy AN (confidence head lives there).
        if width_batches:
            conf_loss_total = torch.tensor(0.0)
            conf_n = 0
            for width, (ctx_b, opt_b, tgt_b) in width_batches.items():
                _, _ = an.forward((ctx_b, opt_b))
                conf = an.last_confidence  # [batch, n_opts]
                if conf is not None and conf.dim() == 2:
                    conf_targets = torch.zeros_like(conf)
                    conf_targets.scatter_(1, tgt_b.unsqueeze(1), 1.0)
                    conf_loss_total = conf_loss_total + F.binary_cross_entropy(conf, conf_targets) * len(tgt_b)
                    conf_n += len(tgt_b)
            if conf_n > 0:
                avg_conf_loss = 0.5 * conf_loss_total / conf_n
                optimizer.zero_grad()
                avg_conf_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

    # Binary confidence training for text-output mode (no MC options).
    # Train confidence head: mean confidence -> target (1.0 correct, 0.0 wrong).
    if binary_conf_samples:
        # Group by opt width for batching
        by_width_bc = {}
        for ctx_t, opt_t, target in binary_conf_samples:
            if opt_t is None:
                continue
            n = opt_t.shape[0]
            by_width_bc.setdefault(n, []).append((ctx_t, opt_t, target))

        for _ce_pass in range(CE_PASSES):
            bc_loss_total = torch.tensor(0.0)
            bc_n = 0
            for width, samples in by_width_bc.items():
                ctx_b = torch.stack([s[0] for s in samples])
                opt_b = torch.stack([s[1] for s in samples])
                tgt_b = torch.tensor([s[2] for s in samples])
                _, _ = an.forward((ctx_b, opt_b))
                conf = an.last_confidence
                if conf is not None:
                    # Mean confidence across options -> binary target
                    if conf.dim() == 2:
                        mean_conf = conf.mean(dim=1)
                    elif conf.dim() == 1:
                        mean_conf = conf
                    else:
                        continue
                    bc_loss_total = bc_loss_total + F.binary_cross_entropy(mean_conf, tgt_b) * len(tgt_b)
                    bc_n += len(tgt_b)
            if bc_n > 0:
                avg_bc_loss = 0.5 * bc_loss_total / bc_n
                optimizer.zero_grad()
                avg_bc_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

    # Novelty head training on content options at submit time
    # Uses the policy AN (not scorer) since novelty head is on the policy network
    if submit_samples:
        nov_batches = {}
        for sample in submit_samples:
            ctx_t, opt_t = sample[0], sample[1]
            nov_tgt = sample[3] if len(sample) > 3 else None
            if nov_tgt is not None:
                n = opt_t.shape[0]
                if nov_tgt.shape[0] == n:
                    nov_batches.setdefault(n, []).append((ctx_t, opt_t, nov_tgt))
        if nov_batches:
            # Pre-stack
            stacked = {}
            for width, samples in nov_batches.items():
                stacked[width] = (
                    torch.stack([s[0] for s in samples]),
                    torch.stack([s[1] for s in samples]),
                    torch.stack([s[2] for s in samples]),
                )
            nov_loss_total = torch.tensor(0.0)
            nov_n = 0
            for width, (ctx_b, opt_b, tgt_b) in stacked.items():
                _, _ = an.forward((ctx_b, opt_b))
                nov_pred = an.last_novelty
                if nov_pred is not None and nov_pred.shape == tgt_b.shape:
                    nov_loss_total = nov_loss_total + F.mse_loss(nov_pred, tgt_b) * len(tgt_b)
                    nov_n += len(tgt_b)
            if nov_n > 0:
                avg_nov_loss = 0.3 * nov_loss_total / nov_n
                optimizer.zero_grad()
                avg_nov_loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()


def fmt_controls(counts):
    total = sum(counts.values())
    if total == 0:
        return "(none)"
    return "  ".join(f"{c}={counts[c]/total*100:.0f}%"
                     for c in sorted(counts.keys()))


def evaluate(wm, an, domains, num_eps=3, verbose=True):
    """Greedy evaluation using activation-based WM state."""
    results = {}
    for name, env in domains:
        if verbose:
            print(f"    eval {name}...", end=" ", flush=True)
        total_correct = 0
        total_attempts = 0
        control_counts = Counter()
        nov_mse = 0.0
        nov_n = 0

        for _ in range(num_eps):
            env.reset(); wm.reset_memory(); done = False
            ctx_tokens = env.get_initial_context()
            wm.activate_context(ctx_tokens)
            while not done:
                tokens = env.get_problem_tokens()
                if tokens:
                    wm.observe_tokens(tokens, read_only=True)
                wm.step_decay_activation()
                ctx_t, opt_t = wm.get_compact_state_activated(
                    env.get_option_tokens())
                with torch.no_grad():
                    logits, _ = an((ctx_t, opt_t))
                action = logits.argmax().item()
                obs, reward, done, info = env.step(action)
                if "control" in info:
                    control_counts[info["control"]] += 1
                if info.get("content_selected") is not None:
                    total_attempts += 1
                    if info.get("correct"):
                        total_correct += 1
                    # Track novelty MSE on content options at submit time
                    sd = info.get("submit_data")
                    if sd and sd.get("novelty_targets") is not None:
                        s_ctx, s_opt = sd["ctx_t"], sd["opt_t"]
                        with torch.no_grad():
                            _, _ = an((s_ctx.unsqueeze(0), s_opt.unsqueeze(0)))
                            pred = an.last_novelty
                        if pred is not None:
                            pred = pred.squeeze(0)
                            tgt = sd["novelty_targets"]
                            if pred.shape == tgt.shape:
                                nov_mse += F.mse_loss(pred, tgt).item()
                                nov_n += 1
                if info.get("new_question"):
                    new_ctx = env.get_initial_context()
                    wm.clear_context_activation()
                    wm.activate_context(new_ctx)

        acc = total_correct / max(total_attempts, 1)
        mse = nov_mse / max(nov_n, 1)
        results[name] = (acc, control_counts, mse)
        if verbose:
            print(f"{acc:.0%}", flush=True)
    return results


def print_eval(results, label=""):
    if label:
        print(f"\n  --- {label} ---")
    print(f"  {'Domain':<16} {'Acc':>6} {'NovMSE':>8}  Controls")
    print(f"  {'-'*65}")
    for name, (acc, counts, mse) in results.items():
        print(f"  {name:<16} {acc:>5.1%} {mse:>8.4f}  {fmt_controls(counts)}")


def main():
    random.seed(42); torch.manual_seed(42)
    print("Building WM...")
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"  {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)

    # Phase 1: optionState + submit ONLY, D1 only (force workflow discovery)
    print(f"\n{'='*60}")
    print("PHASE 1: optionState + submit only, D1 (25 eps)")
    print(f"{'='*60}")
    controls_p1 = ["«optionState»", "«submit»"]
    domains = make_domains(wm, an, controls_p1, difficulties=(1,))
    t0 = time.time()

    for ep in range(25):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts, _, subs, *_ = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15, submit_samples=subs)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    print(f"  Phase 1 time: {time.time()-t0:.0f}s")
    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 1 eval")

    # Phase 2: + retrieve, D1+D2 (retrieve should help on D2)
    print(f"\n{'='*60}")
    print("PHASE 2: + retrieve, D1+D2 (25 eps)")
    print(f"{'='*60}")
    controls_p2 = ["«optionState»", "«submit»", "«retrieve»"]
    domains = make_domains(wm, an, controls_p2, difficulties=(1, 2))
    t0 = time.time()

    for ep in range(25):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts, _, subs, *_ = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.10, submit_samples=subs)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    print(f"  Phase 2 time: {time.time()-t0:.0f}s")
    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 2 eval")

    # Phase 3: + decompose, review, D1+D2+D3 (enrichment for hard problems)
    print(f"\n{'='*60}")
    print("PHASE 3: + decompose, review, D1+D2+D3 (25 eps)")
    print(f"{'='*60}")
    controls_p3 = ["«optionState»", "«submit»", "«retrieve»", "«decompose»", "«review»"]
    domains = make_domains(wm, an, controls_p3, difficulties=(1, 2, 3))
    t0 = time.time()

    for ep in range(25):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts, _, subs, *_ = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.08, submit_samples=subs)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    print(f"  Phase 3 time: {time.time()-t0:.0f}s")
    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 3 eval")

    # Phase 4: + queries, D1+D2+D3 (full control set)
    print(f"\n{'='*60}")
    print("PHASE 4: + queries, D1+D2+D3 (25 eps)")
    print(f"{'='*60}")
    controls_p4 = ["«optionState»", "«submit»", "«retrieve»", "«decompose»", "«review»",
                    "«query_direct»", "«query_compare»", "«query_sequence»"]
    domains = make_domains(wm, an, controls_p4, difficulties=(1, 2, 3))
    t0 = time.time()

    for ep in range(25):
        ep_accs = []
        for name, env in domains:
            steps, acc, counts, _, subs, *_ = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.06, submit_samples=subs)
            ep_accs.append(f"{name}={acc:.0%}")
        print(f"  ep {ep+1:3d}: {' '.join(ep_accs)}  [{time.time()-t0:.0f}s]", flush=True)

    print(f"  Phase 4 time: {time.time()-t0:.0f}s")
    results = evaluate(wm, an, domains, num_eps=3)
    print_eval(results, "Phase 4 eval (final)")

    print("\nDone.")


if __name__ == "__main__":
    main()
