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
from src.environments.control_env import compute_intrinsic_reward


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



def collect_episodes(wm, an, env, batch_size=5, intrinsic_blend=0.0):
    """Collect episodes with per-step familiarity/transition tracking.

    Args:
        intrinsic_blend: 0.0 = pure environment reward, 1.0 = pure intrinsic reward.
            Training starts at 0.0 and increases as heads become accurate.
    """
    all_steps = []
    submit_samples = []  # (ctx_t, opt_t, correct_idx) for channel weight training
    # Per-step head training samples: (ctx_t, opt_t, familiarity_target, conf_target)
    head_train_samples = []
    total_correct = 0
    total_attempts = 0
    control_counts = Counter()
    combo_counts = Counter()
    # Head tracking (every step, all environments)
    all_conf_preds = []       # confidence predictions (transition confidence)
    all_conf_targets = []     # activation confidence targets (edge connectivity)
    all_nov_preds = []        # novelty predictions (state familiarity)
    all_nov_targets = []      # familiarity targets from WM
    head_rew_correct = []     # reward pred when correct
    head_rew_wrong = []       # reward pred when wrong
    qtype_agg = {}  # {q_type: [attempts, correct]} aggregated across episodes
    # Behavioral metrics
    all_round_steps = []      # steps per round (before submit)
    all_buffer_hits = []      # 1 if buffer had content at submit, else 0
    all_round_diversity = []  # unique controls per round
    # Confidence verification tracking
    conf_correct_count = 0    # times confidence correctly predicted direction
    conf_total_count = 0      # total transition steps evaluated
    # Value prediction tracking
    all_value_preds = []      # value estimates at each step
    all_value_actuals = []    # actual returns (computed after episode)
    # Intrinsic reward tracking
    all_intrinsic_rewards = []

    # Set WM growth rate on AN for value head input
    growth_rate = wm.compute_growth_rate() if hasattr(wm, 'compute_growth_rate') else 0.5
    an._wm_growth_rate = growth_rate

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, rew_preds = \
            [], [], [], [], [], [], [], []
        # Per-step familiarity for transition targets
        step_familiarities = []
        step_fingerprints = []  # 8-dim activation summary before each step
        step_conf_preds = []
        step_nov_preds = []
        step_ctx_opts = []  # (ctx_t, opt_t) for head training
        current_combo = []  # track control sequence per submit cycle
        _round_step_count = 0
        _round_controls = set()
        env.reset(); wm.reset_memory(); done = False

        ctx_tokens = env.get_initial_context()
        wm.activate_context(ctx_tokens)
        skip_decay = True  # don't decay the first step after activation

        # Record initial familiarity and fingerprint
        step_familiarities.append(wm.compute_familiarity())
        step_fingerprints.append(wm.compute_activation_fingerprint())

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

            # Capture scalar head predictions (every step)
            _conf_pred = an.last_confidence.item() if an.last_confidence is not None else 0.5
            _nov_pred = an.last_novelty.item() if an.last_novelty is not None else 0.5
            step_conf_preds.append(_conf_pred)
            step_nov_preds.append(_nov_pred)
            step_ctx_opts.append((ctx_t.clone(), opt_t.clone() if opt_t is not None else None))

            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            rp = getattr(an, 'last_reward_pred', None)
            if rp is not None and rp.dim() > 0:
                rew_preds.append(rp[action.item()].item())
            else:
                rew_preds.append(rp.item() if rp is not None else 0.0)
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)

            # Record familiarity and fingerprint AFTER action
            step_familiarities.append(wm.compute_familiarity())
            step_fingerprints.append(wm.compute_activation_fingerprint())

            # Mark submit steps with actual correctness; non-submit steps get -1 sentinel
            if info.get("content_selected") is not None:
                corrects.append(1.0 if info.get("correct", False) else 0.0)
            else:
                corrects.append(-1.0)  # sentinel: not a submit step

            if "control" in info:
                ctrl = info["control"]
                control_counts[ctrl] += 1
                current_combo.append(ctrl)
                _round_step_count += 1
                _round_controls.add(ctrl)
                if ctrl == "«submit»":
                    combo_counts["→".join(current_combo)] += 1
                    current_combo = []
            if info.get("content_selected") is not None:
                total_attempts += 1
                if info.get("correct"):
                    total_correct += 1
                # Behavioral metrics at submit
                all_round_steps.append(_round_step_count)
                out_toks = info.get("output_tokens", [])
                all_buffer_hits.append(1 if out_toks else 0)
                all_round_diversity.append(len(_round_controls))
                _round_step_count = 0
                _round_controls = set()
                # Aggregate per-question-type stats
                qt = info.get("q_type")
                if qt:
                    if qt not in qtype_agg:
                        qtype_agg[qt] = [0, 0]
                    qtype_agg[qt][0] += 1
                    if info.get("correct"):
                        qtype_agg[qt][1] += 1
                # Reward prediction (works for all modes — predicts control reward)
                _rp = rew_preds[-1] if rew_preds else 0.0
                if info.get("correct"):
                    head_rew_correct.append(_rp)
                else:
                    head_rew_wrong.append(_rp)
            # Collect submit training data for channel weight head
            if "submit_data" in info:
                sd = info["submit_data"]
                submit_samples.append((sd["ctx_t"], sd["opt_t"], sd["correct_idx"],
                                       sd.get("novelty_targets")))

            # Re-activate on new question (context changes per round)
            if info.get("new_question"):
                new_ctx = env.get_initial_context()
                wm.clear_context_activation()
                wm.activate_context(new_ctx)
                skip_decay = True
                # Update familiarity and fingerprint after re-activation
                step_familiarities[-1] = wm.compute_familiarity()
                step_fingerprints[-1] = wm.compute_activation_fingerprint()

        if not rews:
            continue

        # Compute per-step head targets from familiarity + fingerprint trajectories
        # step_familiarities has len(rews)+1 entries: [before_step0, after_step0, ...]
        # step_fingerprints has len(rews)+1 entries: 8-dim activation summary before/after
        import math as _math
        CONF_SCALE = 10.0   # sigmoid steepness for familiarity delta
        NOV_SCALE = 8.0     # sigmoid steepness for change magnitude
        NOV_SHIFT = 2.0     # shift so small changes → low novelty

        for t in range(len(rews)):
            fam_before = step_familiarities[t]
            fam_after = step_familiarities[t + 1]

            # Confidence target: predict direction of familiarity change
            # >0.5 = moved to more familiar, <0.5 = moved to less familiar
            fam_delta = fam_after - fam_before
            conf_target = 1.0 / (1.0 + _math.exp(-fam_delta * CONF_SCALE))

            # Novelty target: predict magnitude of activation landscape change
            # High = big state change, Low = state stayed similar
            fp_before = step_fingerprints[t]
            fp_after = step_fingerprints[t + 1]
            raw_magnitude = sum(abs(a - b) for a, b in zip(fp_before, fp_after)) / 8.0
            nov_target = 1.0 / (1.0 + _math.exp(-(raw_magnitude * NOV_SCALE - NOV_SHIFT)))

            all_nov_preds.append(step_nov_preds[t])
            all_nov_targets.append(nov_target)
            all_conf_preds.append(step_conf_preds[t])
            all_conf_targets.append(conf_target)

            # Confidence verification: did head correctly predict transition direction?
            # pred > 0.5 means "predicted more familiar"; target > 0.5 means "actually more familiar"
            conf_total_count += 1
            pred_direction = step_conf_preds[t] > 0.5
            actual_direction = conf_target > 0.5
            if pred_direction == actual_direction:
                conf_correct_count += 1

            # Compute intrinsic reward for this step
            ir = compute_intrinsic_reward(
                step_conf_preds[t], fam_before, fam_after, growth_rate)
            all_intrinsic_rewards.append(ir)

            # Blend intrinsic reward with environment reward
            if intrinsic_blend > 0.0:
                rews[t] = (1.0 - intrinsic_blend) * rews[t] + intrinsic_blend * ir

            # Collect training sample for head updates
            ctx_t, opt_t = step_ctx_opts[t]
            head_train_samples.append((ctx_t, opt_t, nov_target, conf_target))

        # Record WM growth snapshot at episode boundary
        if hasattr(wm, 'record_growth_snapshot'):
            wm.record_growth_snapshot()

        # Save original rewards for value head (before redistribution)
        # Add WM growth as a per-step reward bonus for value head targets
        orig_rews = [r + 0.1 * growth_rate for r in rews]

        # ── Per-round reward redistribution (policy only) ──
        round_start = 0
        for t in range(len(rews)):
            if corrects[t] >= 0:  # submit step = round boundary
                round_len = t - round_start + 1
                round_total = sum(rews[round_start:t + 1])
                per_step = round_total / round_len
                for s in range(round_start, t + 1):
                    rews[s] = per_step
                round_start = t + 1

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
                              None, rew_preds[t], rews[t],
                              val_rets[t]))
            # Track value predictions vs actual returns
            all_value_preds.append(vals[t])
            all_value_actuals.append(val_rets[t])

    acc = total_correct / max(total_attempts, 1)

    # Perplexity = confidence calibration error (all environments, every step)
    # |confidence_pred - transition_actual| averaged across all steps
    if all_conf_targets:
        ppl = sum(abs(p - t) for p, t in zip(all_conf_preds, all_conf_targets)) / len(all_conf_targets)
    else:
        ppl = None

    # Behavioral metrics
    behavior = {
        "steps_per_round": sum(all_round_steps) / len(all_round_steps) if all_round_steps else 1.0,
        "buffer_hit_rate": sum(all_buffer_hits) / len(all_buffer_hits) if all_buffer_hits else 0.0,
        "control_diversity": sum(all_round_diversity) / len(all_round_diversity) if all_round_diversity else 1.0,
    }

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

    # Value head explained variance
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

    # Head alignment: confidence and novelty across all steps (not just submit)
    def _mean(lst): return sum(lst) / len(lst) if lst else 0.0
    # Split by submit correctness for conf/nov reporting
    head_conf_at_correct = []  # confidence pred at correct submit steps
    head_conf_at_wrong = []
    head_nov_at_correct = []   # novelty pred at correct submit steps
    head_nov_at_wrong = []
    # Walk through steps and find submit moments
    _step_idx = 0
    for s in all_steps:
        if s[6] >= 0:  # submit step (corrects >= 0)
            if _step_idx < len(all_conf_preds):
                if s[6] > 0.5:  # correct
                    head_conf_at_correct.append(all_conf_preds[_step_idx])
                    head_nov_at_correct.append(all_nov_preds[_step_idx])
                else:  # wrong
                    head_conf_at_wrong.append(all_conf_preds[_step_idx])
                    head_nov_at_wrong.append(all_nov_preds[_step_idx])
        _step_idx += 1

    # Value MAE: how well value head predicts actual returns
    value_mae = _mean([abs(p - a) for p, a in zip(all_value_preds, all_value_actuals)]) if all_value_actuals else 0.0

    # Confidence verification accuracy
    conf_verification_acc = conf_correct_count / max(conf_total_count, 1)

    head_alignment = {
        "conf_correct": _mean(head_conf_at_correct),
        "conf_wrong": _mean(head_conf_at_wrong),
        "nov_correct": _mean(head_nov_at_correct),
        "nov_wrong": _mean(head_nov_at_wrong),
        "value_explained_var": value_expl_var,
        "value_mae": value_mae,
        "rew_correct": _mean(head_rew_correct),
        "rew_wrong": _mean(head_rew_wrong),
        "n_correct": len(head_conf_at_correct),
        "n_wrong": len(head_conf_at_wrong),
        "mean_familiarity": _mean(all_nov_targets),
        "mean_act_conf": _mean(all_conf_targets),
        "nov_mae": _mean([abs(p - t) for p, t in zip(all_nov_preds, all_nov_targets)]) if all_nov_targets else 0.0,
        "conf_verification_acc": conf_verification_acc,
        "wm_growth_rate": growth_rate,
        "mean_intrinsic_reward": _mean(all_intrinsic_rewards),
        "intrinsic_blend": intrinsic_blend,
    }
    return all_steps, acc, control_counts, combo_counts, submit_samples, ppl, rew_pred_mae, rew_pred_corr, head_alignment, qtype_agg, head_train_samples, behavior


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               submit_samples=None, scoring_an=None, scoring_optimizer=None,
               head_train_samples=None):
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

    # Confidence + Novelty head training (universal, every step, all environments)
    # Confidence: MSE on familiarity direction (predict whether familiarity increases/decreases)
    # Novelty: MSE on state change magnitude (predict how much activation landscape changes)
    if head_train_samples:
        # Group by option width for batching
        by_width_h = {}
        for ctx_t, opt_t, nov_tgt, conf_tgt in head_train_samples:
            if opt_t is None:
                continue
            n = opt_t.shape[0]
            by_width_h.setdefault(n, []).append((ctx_t, opt_t, nov_tgt, conf_tgt))

        HEAD_PASSES = 3
        for _pass in range(HEAD_PASSES):
            conf_loss_total = torch.tensor(0.0)
            nov_loss_total = torch.tensor(0.0)
            head_n = 0
            for width, samples in by_width_h.items():
                ctx_b = torch.stack([s[0] for s in samples])
                opt_b = torch.stack([s[1] for s in samples])
                nov_tgt_b = torch.tensor([s[2] for s in samples])
                conf_tgt_b = torch.tensor([s[3] for s in samples])

                _, _ = an.forward((ctx_b, opt_b))
                # Confidence: predict familiarity direction (MSE, 0-1 sigmoid target)
                conf_pred = an.last_confidence  # [batch]
                if conf_pred is not None and conf_pred.shape == conf_tgt_b.shape:
                    conf_loss_total = conf_loss_total + F.mse_loss(
                        conf_pred, conf_tgt_b) * len(conf_tgt_b)
                # Novelty: predict state change magnitude (MSE, 0-1 sigmoid target)
                nov_pred = an.last_novelty  # [batch]
                if nov_pred is not None and nov_pred.shape == nov_tgt_b.shape:
                    nov_loss_total = nov_loss_total + F.mse_loss(
                        nov_pred, nov_tgt_b) * len(nov_tgt_b)
                head_n += len(samples)

            if head_n > 0:
                avg_head_loss = (0.5 * conf_loss_total + 0.3 * nov_loss_total) / head_n
                optimizer.zero_grad()
                avg_head_loss.backward()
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
