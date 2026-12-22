#!/usr/bin/env python3
"""Focused training: 5 core domains, progressive control introduction.

Goal: get optionState→submit workflow stable first, then layer in
retrieve, queries, enrichment tokens. Observe novelty head, confidence,
and control usage at each phase.
"""

import sys, os, random, time, math
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.world_model.byte_test import learn_input, correlations, pearson, current_tests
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
from src.environments.control_env import compute_intrinsic_reward, novelty_skill
from scripts.policy_health import policy_metrics
from scripts.value_rate import rate_batch


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def batch_contexts(rows):
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)


def build_an(wm, *, width=96, layers=2):
    return TransformerActionNetwork(
        input_size=0, num_actions=5,
        hidden_size=width, num_layers=layers, num_heads=4,
        sparse_reward=getattr(wm, "sparse_reward", False),
        graph_encoder=getattr(wm, "input_mode", None) == "encoded_v1",
        context_size=wm.compact_context_size(),
        num_signals=wm.activated_num_signals(),
        control_ids=getattr(wm, "_control_token_ids", {}).values() or None)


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



def _question_returns(rewards, corrects):
    """Undiscounted remaining reward within each independent question.

    Delaying a wrong answer must never reduce its penalty. A forced submit
    includes the last action cost in the same transition as its outcome.
    """
    returns = [0.0] * len(rewards)
    remaining = 0.0
    for t in reversed(range(len(rewards))):
        if corrects[t] >= 0:
            remaining = 0.0
        remaining += rewards[t]
        returns[t] = remaining
    return returns


def alignment_by_outcome(confidence, targets, steps, forced):
    """Keep action costs separate from scored outcomes, including capped rounds."""
    groups = {name: [] for name in ("ordinary", "submitted", "forced", "voluntary")}
    for c, step, capped in zip(confidence, steps, forced, strict=True):
        row = (c, step[8], step[9], step[6])
        if step[6] < 0:
            groups["ordinary"].append(row)
        else:
            groups["submitted"].append(row)
            groups["forced" if capped else "voluntary"].append(row)
    result = {"confidence_target": pearson(confidence, targets)}
    for name, rows in groups.items():
        if not rows:
            continue
        c, predicted, observed, correct = zip(*rows)
        result[name] = dict(samples=len(rows),
                            confidence_reward=pearson(c, predicted),
                            confidence_observed_reward=pearson(c, observed),
                            reward_observed=pearson(predicted, observed),
                            confidence_correct=pearson(c, correct),
                            reward_correct=pearson(predicted, correct))
    return result


def collect_episodes(wm, an, env, batch_size=5, intrinsic_blend=0.0):
    """Collect episodes with per-step familiarity/transition tracking.

    Args:
        intrinsic_blend: 0.0 = pure environment reward, 1.0 = pure intrinsic reward.
            Training starts at 0.0 and increases as heads become accurate.
    """
    tests = current_tests()
    all_steps = []
    submit_samples = []  # (ctx_t, opt_t, correct_idx) for channel weight training
    # Per-step head training samples: (ctx_t, opt_t, novelty_target, conf_target)
    head_train_samples = []
    total_correct = 0
    total_attempts = 0
    total_first_correct = 0  # questions answered correctly for the first time
    control_counts = Counter()
    combo_counts = Counter()
    # Head tracking (every step, all environments)
    novelty_skill_shadows = []
    context_forecasts = []
    forced_flags = []
    all_conf_preds = []       # confidence predictions (transition confidence)
    all_conf_targets = []     # scaled familiarity changes
    all_nov_preds = []        # predicted activation changes
    all_nov_targets = []      # activation change targets
    head_rew_correct = []     # reward pred when correct
    head_rew_wrong = []       # reward pred when wrong
    qtype_agg = {}  # {q_type: [attempts, correct]} aggregated across episodes
    # Behavioral metrics
    entropies, peaks, outputs = [], [], Counter()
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
    observed_familiarities = []
    empty_submits = forced_submits = exact_matches = 0
    output_chars = extra_chars = correct_output_chars = 0

    # Growth is used by the intrinsic reward diagnostic.
    growth_rate = wm.compute_growth_rate() if hasattr(wm, 'compute_growth_rate') else 0.5

    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, rew_preds = \
            [], [], [], [], [], [], [], []
        # Per-step familiarity for transition targets
        transitions = []
        step_conf_preds = []
        step_nov_preds = []
        value_inputs = []
        step_ctx_opts = []  # (ctx_t, opt_t) for head training
        recording = getattr(env, "replay_state", None) is not None
        if recording:
            env.replay_trace = []
        current_combo = []  # track control sequence per submit cycle
        _round_step_count = 0
        _round_controls = set()
        wm.reset_memory()
        env.reset()
        if hasattr(env, "raw_prefix"):
            learn_input(wm, env.raw_prefix, sampled=True)
        else:
            learn_input(wm, env.get_initial_context(), sampled=getattr(env, "activates_prompt", False))
        done = False
        if not getattr(env, "activates_prompt", False):
            wm.activate_context(env.get_initial_context())
        if hasattr(env, "activate_frame"):
            env.activate_frame(learn=True)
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
            if getattr(wm, "input_mode", None) in ("direct_v1", "encoded_v1") and hasattr(wm, "pack_counts"):
                wm.pack_counts.update(wm.last_pack_stats)
                wm.pack_counts.update(steps=1)
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
                count = logits.numel()
                entropies.append(dist.entropy().item() / math.log(count) if count > 1 else 0.)
                peaks.append(dist.probs.max().item())

            context_forecasts.append((an.last_confidence.item(), an.last_novelty.item()))
            an.select_transition(action.item())
            _conf_pred = an.last_confidence.item() if an.last_confidence is not None else 0.5
            _nov_pred = an.last_novelty.item() if an.last_novelty is not None else 0.5
            step_conf_preds.append(_conf_pred)
            step_nov_preds.append(_nov_pred)
            step_ctx_opts.append((ctx_t, opt_t[action.item()].clone()))

            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            value_inputs.append((an.last_value_input.clone(), vals[-1]))
            rp = getattr(an, 'last_reward_pred', None)
            if rp is not None and rp.dim() > 0:
                rew_preds.append(rp[action.item()].item())
            else:
                rew_preds.append(rp.item() if rp is not None else 0.0)
            before = (wm.compute_familiarity(), wm.compute_activation_fingerprint())
            if hasattr(env, "view_epoch"):
                from scripts.world_view import sample
                sample(wm, env, env.options[action.item()], rew_preds[-1], vals[-1])
            question = getattr(env, "_current_question", None)
            if recording:
                import heapq
                active = heapq.nlargest(8, wm._ctx_activation.items(), key=lambda pair: pair[1])
                activation = [(wm.reverse_vocab.get(i,""),float(v)) for i,v in active]
            obs, reward, done, info = env.step(action.item())
            if recording:
                from scripts.internal_replay import capture
                capture(wm,env,question,info,info.get("control"),reward,rew_preds[-1],
                        vals[-1],_conf_pred,_nov_pred,activation,ctx_t,opt_t,action.item())
            if "outcome" in info and getattr(env, "start_examples", None) is not None:
                from scripts.start_examples import collect
                collect(env, wm.input_mode, question, current_combo + [info["control"]],
                        info, ctxs, opts_list, actions)
            if "outcome" in info and getattr(env, "on_answer", None):
                env.on_answer(question, current_combo + [info.get("control")], info)
            forced_flags.append(bool(info.get("forced_submit")))
            rews.append(reward)

            after = info.get("transition_end")
            if after is None:
                after = (wm.compute_familiarity(), wm.compute_activation_fingerprint())
            transitions.append((before, after))
            observed_familiarities.append(after[0])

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
                if info.get("first_correct"):
                    total_first_correct += 1
                # Behavioral metrics at submit
                all_round_steps.append(_round_step_count)
                out_toks = info.get("output_tokens", [])
                all_buffer_hits.append(1 if out_toks else 0)
                output_chars += info.get("output_chars", 0)
                extra_chars += info.get("extra_chars", 0)
                if info.get("correct"):
                    correct_output_chars += info.get("output_chars", 0)
                exact_matches += int(info.get("exact_match", False))
                text = " ".join(" ".join(out_toks).casefold().split())
                if text:
                    outputs[text] += 1
                empty_submits += int(not text)
                forced_submits += int(bool(info.get("forced_submit")))
                if info.get("forced_submit"):
                    combo_counts["→".join(current_combo + ["forced submit"])] += 1
                    current_combo = []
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
                if not done:
                    learn_input(wm, env.get_initial_context(), sampled=getattr(env, "activates_prompt", False))
                if not getattr(env, "activates_prompt", False):
                    wm.clear_context_activation()
                    wm.activate_context(env.get_initial_context())
                if not done and hasattr(env, "activate_frame"):
                    env.activate_frame(learn=True)
                skip_decay = True
        if not rews:
            continue

        # The short-term target is the observed result of this action. Capture
        # it before policy blending, redistribution or return calculation.
        step_rewards = rews.copy()

        # Measure actions separately from decay and the next question's prompt.
        import math as _math
        CONF_SCALE = 10.0   # sigmoid steepness for familiarity delta
        NOV_SCALE = 8.0     # sigmoid steepness for change magnitude
        NOV_SHIFT = 2.0     # shift so small changes → low novelty

        offset = len(context_forecasts) - len(rews)
        for t in range(len(rews)):
            (fam_before, fp_before), (fam_after, fp_after) = transitions[t]

            # Confidence target: predict direction of familiarity change
            # >0.5 = moved to more familiar, <0.5 = moved to less familiar
            fam_delta = fam_after - fam_before
            conf_target = 1.0 / (1.0 + _math.exp(-fam_delta * CONF_SCALE))

            # Novelty target: predict magnitude of activation landscape change
            # High = big state change, Low = state stayed similar
            raw_magnitude = sum(abs(a - b) for a, b in zip(fp_before, fp_after)) / 8.0
            nov_target = 1.0 / (1.0 + _math.exp(-(raw_magnitude * NOV_SCALE - NOV_SHIFT)))

            if tests is not None:
                nov_target = tests.novelty(fam_before, "live")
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
            skill = novelty_skill(step_nov_preds[t], context_forecasts[offset + t][1], nov_target)
            novelty_skill_shadows.append(skill)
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

        if getattr(env, "independent_rounds", False):
            # Keep policy credit local. The incremental trainer supplies delayed
            # reward-rate labels separately from these question returns.
            rets = val_rets = _question_returns(rews, corrects)
            advs = [target - value for target, value in zip(rets, vals)]
        else:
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
                              value_inputs[t], rew_preds[t], step_rewards[t],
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
        **policy_metrics(entropies, peaks, outputs, total_attempts),
        "steps_per_round": sum(all_round_steps) / len(all_round_steps) if all_round_steps else 1.0,
        "buffer_hit_rate": sum(all_buffer_hits) / len(all_buffer_hits) if all_buffer_hits else 0.0,
        "control_diversity": sum(all_round_diversity) / len(all_round_diversity) if all_round_diversity else 1.0,
    }

    # Retain the submission slice for the existing dashboard. Also measure
    # ordinary actions separately so frequent small costs cannot mask errors.
    nonterminal_errors = [abs(s[8] - s[9]) for s in all_steps if s[6] < 0]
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
        vals_all = all_value_preds
        rets_all = all_value_actuals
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
        "conf_correct": _mean(head_conf_at_correct) if head_conf_at_correct else None,
        "conf_wrong": _mean(head_conf_at_wrong) if head_conf_at_wrong else None,
        "nov_correct": _mean(head_nov_at_correct) if head_nov_at_correct else None,
        "nov_wrong": _mean(head_nov_at_wrong) if head_nov_at_wrong else None,
        "value_explained_var": value_expl_var,
        "value_mae": value_mae,
        "rew_correct": _mean(head_rew_correct) if head_rew_correct else None,
        "rew_wrong": _mean(head_rew_wrong) if head_rew_wrong else None,
        "n_correct": len(head_conf_at_correct),
        "n_wrong": len(head_conf_at_wrong),
        "n_first_correct": total_first_correct,
        "mean_familiarity": _mean(observed_familiarities),
        "nov_target_mean": _mean(all_nov_targets),
        "conf_baseline": max(sum(t > 0.5 for t in all_conf_targets),
                             sum(t <= 0.5 for t in all_conf_targets)) / max(1, conf_total_count),
        "conf_up_rate": _mean([float(p > 0.5) for p in all_conf_preds]),
        "conf_actual_up_rate": _mean([float(t > 0.5) for t in all_conf_targets]),
        "empty_submits": empty_submits,
        "exact_matches": exact_matches,
        "output_chars": output_chars,
        "extra_chars": extra_chars,
        "correct_output_chars": correct_output_chars,
        "forced_submits": forced_submits,
        "n_transitions": conf_total_count,
        "step_reward_mae": _mean([abs(s[8] - s[9]) for s in all_steps]),
        "nonterminal_reward_mae": _mean(nonterminal_errors) if nonterminal_errors else None,
        "reward_corr_defined": bool(submit_steps and denom > 1e-8),
        "mean_act_conf": _mean(all_conf_targets),
        "conf_mse": _mean([(p-t)**2 for p, t in zip(all_conf_preds, all_conf_targets)]),
        "nov_mse": _mean([(p-t)**2 for p, t in zip(all_nov_preds, all_nov_targets)]),
        "conf_context_mse": _mean([(c-t)**2 for (c, _), t in zip(context_forecasts, all_conf_targets)]),
        "nov_context_mse": _mean([(n-t)**2 for (_, n), t in zip(context_forecasts, all_nov_targets)]),
        "nov_mae": _mean([abs(p - t) for p, t in zip(all_nov_preds, all_nov_targets)]) if all_nov_targets else 0.0,
        "conf_verification_acc": conf_verification_acc,
        "wm_growth_rate": growth_rate,
        "mean_intrinsic_reward": _mean(all_intrinsic_rewards),
        "novelty_skill_shadow": _mean(novelty_skill_shadows),
        "intrinsic_blend": intrinsic_blend,
    }
    head_alignment["alignment_by_outcome"] = alignment_by_outcome(
        all_conf_preds, all_conf_targets, all_steps, forced_flags)
    head_alignment["head_correlations"] = correlations(
        all_conf_preds, all_nov_preds, all_value_preds,
        [s[8] for s in all_steps], [s[9] for s in all_steps])
    return all_steps, acc, control_counts, combo_counts, submit_samples, ppl, rew_pred_mae, rew_pred_corr, head_alignment, qtype_agg, head_train_samples, behavior


def ppo_update(an, all_steps, optimizer, entropy_coeff=0.08,
               submit_samples=None, scoring_an=None, scoring_optimizer=None,
               head_optimizer=None, head_train_samples=None, value_batch=None, normalize_advantages=True):
    if not all_steps:
        return
    predictive = getattr(an, "predictive", False)
    if not predictive and value_batch is None:
        # Standalone focused training keeps the same stream on its model.
        if not hasattr(an, "_rate_state"):
            an._rate_state = {}
        value_batch = rate_batch(all_steps, an._rate_state, {})
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]
        by_width.setdefault(n, []).append(step)

    # A replacement at a sandbox limit is an observed transition but was
    # never sampled by the policy. Exclude it from PPO and normalization.
    def voluntary(step):
        return len(step) < 12 or step[11]
    all_advs = torch.tensor([s[4] for s in all_steps if voluntary(s)] or [0.])
    adv_mean, adv_std = all_advs.mean(), all_advs.std(correction=int(len(all_advs) > 1)) + 1e-8
    if not normalize_advantages:
        adv_mean, adv_std = 0., 1.

    for _ in range(4):
        total_loss = torch.tensor(0.0); total_steps = 0
        for width, steps in by_width.items():
            ctx_b = batch_contexts([s[0] for s in steps])
            opt_b = torch.stack([s[1] for s in steps])
            act_b = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_b = torch.tensor([s[3] for s in steps])
            adv_b = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_b = torch.tensor([s[5] for s in steps])

            logits, v = an((ctx_b, opt_b))
            conf = an.last_confidence
            novelty_pred = an.last_novelty
            reward_pred = getattr(an, 'last_reward_pred', None)
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_b)
            ratio = torch.exp(nlp - olp_b)

            voluntary_mask = torch.tensor([voluntary(s) for s in steps], dtype=torch.bool)
            objective = torch.min(ratio * adv_b, torch.clamp(ratio, 0.8, 1.2) * adv_b)
            # Leave policy gradients unset on forced-only batches so Adam
            # cannot advance the policy from momentum on those batches.
            batch_loss = logits.new_zeros(())
            if voluntary_mask.any():
                batch_loss = -(objective + entropy_coeff * dist.entropy())[voluntary_mask].sum()/len(steps)

            # All executed actions have a measured immediate outcome. A forced
            # submission is one transition with the action cost and outcome.
            if not predictive and reward_pred is not None and reward_pred.dim() == 2:
                observed = reward_pred.new_tensor([s[9] for s in steps])
                chosen = reward_pred.gather(1, act_b.unsqueeze(1)).squeeze(1)
                batch_loss = batch_loss + 0.3 * F.mse_loss(chosen, observed)

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            if value_batch and not predictive:
                features, targets = value_batch
                pred = an.value_head(features.to(v)).squeeze(-1)
                # Squared loss estimates mean reward, including rare successes.
                avg_loss = avg_loss + 0.5 * F.mse_loss(pred, targets.to(v))
            optimizer.zero_grad(set_to_none=True)
            if not avg_loss.requires_grad:
                continue
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 0.5)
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
                batch_contexts([s[0] for s in samples]),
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
    if head_train_samples and predictive:
        # Only novelty has an observable target on every action. Confidence,
        # reward and value receive labels exclusively on sampled observations.
        ctx = batch_contexts([s[0] for s in head_train_samples]).detach()
        target = ctx.new_tensor([s[2] for s in head_train_samples])
        opt = head_optimizer or optimizer
        opt.zero_grad(set_to_none=True)
        if an.graph_encoder is not None:
            optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(an.novelty_head(an.encode_context(ctx)).flatten(), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(an.novelty_head.parameters(), .5)
        if an.graph_encoder is not None:
            torch.nn.utils.clip_grad_norm_(an.graph_encoder.parameters(), .5)
            if opt is not optimizer:
                optimizer.step()
        opt.step()
    elif head_train_samples:
        train_transition_heads(an, head_train_samples, head_optimizer or optimizer)


def train_transition_heads(an, samples, optimizer):
    """Train on observed actions only, without policy gradients."""
    context = batch_contexts([row[0] for row in samples]).detach()
    novelty = context.new_tensor([row[2] for row in samples])
    confidence = context.new_tensor([row[3] for row in samples])
    params = list(an.confidence_head.parameters()) + list(an.novelty_head.parameters())
    selected = None
    if an.transition_offset is not None and samples[0][1] is not None:
        selected = torch.stack([row[1] for row in samples]).detach()
        params.append(an.transition_offset)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        _, prediction = an.transition_predictions(an.encode_context(context), selected)
        conf_loss = F.mse_loss(prediction[:, 0], confidence)
        nov_loss = F.mse_loss(prediction[:, 1], novelty)
        (0.5 * conf_loss + 0.3 * nov_loss).backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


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
            wm.reset_memory()
            env.reset()
            done = False
            if not getattr(env, "activates_prompt", False):
                wm.activate_context(env.get_initial_context())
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
                an.select_transition(action)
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
                    if not getattr(env, "activates_prompt", False):
                        wm.clear_context_activation()
                        wm.activate_context(env.get_initial_context())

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
