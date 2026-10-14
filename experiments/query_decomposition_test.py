"""
Query Decomposition Test — P1 Learned Query Decomposition.

Tests whether exposing pivot candidates in the compact state helps the AN
on multi-hop / transitive reasoning tasks WITHOUT requiring mixed training.

The WM already has find_pivot_candidates() and multi-hop machinery. This test
adds a "pivot affinity" signal: for each option, how strongly do multi-hop
paths through WM-discovered pivots connect context → option?

Three conditions:
  A) Standard state (baseline) — current get_compact_state_tensor()
  B) Pivot-augmented state — standard + pivot affinity channel
  C) Multi-hop state — get_multi_hop_compact_state_tensor()

All trained on DIRECT facts only — the test is whether pivot signal
enables transitive inference without compositional training.

Usage:
    python3 -u -m experiments.query_decomposition_test
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from experiments.creativity_benchmark import (
    build_transitive_chains, make_wm, eval_questions,
)


def compute_pivot_affinity(
    wm: TokenGraphWorldModel,
    context_tokens: list[str],
    option_tokens: list[list[str]],
    k_pivots: int = 3,
) -> list[float]:
    """Compute multi-hop affinity via WM-discovered pivots.

    For each option, returns: sum over top pivots of
        edge_strength(context → pivot) × edge_strength(pivot → option)

    This tells the AN which options are reachable through intermediate tokens.
    """
    # Find pivot candidates from context
    pivots = wm.find_pivot_candidates(context_tokens, k=k_pivots)
    if not pivots:
        return [0.0] * len(option_tokens)

    num_options = len(option_tokens)
    scores = [0.0] * num_options

    for pivot_token, pivot_confidence in pivots:
        if pivot_token not in wm.vocab:
            continue
        pivot_id = wm.vocab[pivot_token]

        for i, opt_toks in enumerate(option_tokens):
            if not opt_toks or opt_toks[0] not in wm.vocab:
                continue
            opt_id = wm.vocab[opt_toks[0]]

            # Edge strength: pivot → option (IDF-normalized)
            raw_w = wm._get_raw_edge_weight(pivot_id, opt_id)
            if raw_w > 0:
                w = wm._idf_weight(pivot_id, opt_id, raw_w)
                scores[i] += pivot_confidence * w

    # Normalize
    max_s = max(scores) if scores else 0.0
    if max_s > 0:
        scores = [s / max_s for s in scores]

    return scores


def get_pivot_augmented_state(
    wm: TokenGraphWorldModel,
    option_tokens: list[list[str]],
    context_tokens: list[str],
) -> torch.Tensor:
    """Standard compact state with pivot affinity inserted before coverage."""
    base = wm.get_compact_state_tensor(option_tokens, context_tokens=context_tokens)
    pivot_aff = compute_pivot_affinity(wm, context_tokens, option_tokens)
    pivot_t = torch.tensor(pivot_aff, dtype=torch.float32)
    # Insert pivot channel BEFORE the last element (coverage)
    # base layout: [...signal_channels..., coverage(1)]
    return torch.cat([base[:-1], pivot_t, base[-1:]])


def pivot_augmented_output_size(wm: TokenGraphWorldModel, num_options: int = 5) -> int:
    return wm.compact_output_size(num_options) + num_options


def pivot_augmented_splits(wm: TokenGraphWorldModel, num_options: int = 5) -> list[int]:
    base_splits = wm.compact_component_splits(num_options)
    # Insert pivot channel before the last element (coverage)
    return base_splits[:-1] + [num_options] + base_splits[-1:]


def make_an_for_state(wm, state_type: str, num_actions: int = 5):
    """Create an AN matching the given state type."""
    if state_type == "standard":
        input_size = wm.compact_output_size(num_actions)
        splits = wm.compact_component_splits(num_actions)
    elif state_type == "pivot":
        input_size = pivot_augmented_output_size(wm, num_actions)
        splits = pivot_augmented_splits(wm, num_actions)
    else:
        raise ValueError(f"Unknown state_type: {state_type}")

    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def get_state(wm, option_tokens, context_tokens, state_type: str):
    """Get WM state tensor for the given type."""
    if state_type == "standard":
        return wm.get_compact_state_tensor(option_tokens, context_tokens=context_tokens)
    elif state_type == "pivot":
        return get_pivot_augmented_state(wm, option_tokens, context_tokens)
    else:
        raise ValueError(f"Unknown state_type: {state_type}")


def eval_questions_with_state(wm, an, questions, state_type: str):
    """Evaluate AN using a specific state type."""
    correct = 0
    total = 0

    for context_tokens, correct_answer, distractors in questions:
        correct_idx = random.randint(0, 4)
        pool = list(distractors)
        random.shuffle(pool)
        options = []
        for i in range(5):
            if i == correct_idx:
                options.append(correct_answer)
            elif pool:
                options.append(pool.pop())
            else:
                options.append(f"unknown_{i}")

        option_tokens = [[opt] for opt in options]

        wm.reset_memory()
        tokens = context_tokens + ["?"]
        wm.observe_tokens(tokens, read_only=True)

        state = get_state(wm, option_tokens, context_tokens, state_type)

        with torch.no_grad():
            logits, _ = an(state)
            action = logits.argmax().item()

        if action == correct_idx:
            correct += 1
        total += 1

    return correct / max(total, 1)


def ppo_train_with_state(wm, an, questions, episodes, state_type: str):
    """Train AN on questions using a specific state type."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size
    rounds_per_ep = 50

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            states, actions, lps, vals, rews = [], [], [], [], []

            for _ in range(rounds_per_ep):
                context_tokens, correct_answer, distractors = random.choice(questions)

                correct_idx = random.randint(0, 4)
                pool = list(distractors)
                random.shuffle(pool)
                options = []
                for i in range(5):
                    if i == correct_idx:
                        options.append(correct_answer)
                    elif pool:
                        options.append(pool.pop())
                    else:
                        options.append(f"unknown_{i}")

                option_tokens = [[opt] for opt in options]
                wm.reset_memory()
                tokens = context_tokens + ["?"]
                wm.observe_tokens(tokens, read_only=True)

                state = get_state(wm, option_tokens, context_tokens, state_type)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())

                is_correct = (action.item() == correct_idx)
                reward = 2.0 if is_correct else -1.0
                rews.append(reward)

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
            all_s.extend(states)
            all_a.extend(actions)
            all_lp.extend(lps)
            all_adv.extend(advs)
            all_ret.extend(rets)

        if not all_s:
            continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            nlp = dist.log_prob(at)
            ent = dist.entropy().mean()
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * ent)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  QUERY DECOMPOSITION TEST — P1")
    log("  Does pivot signal enable transitive inference?")
    log("=" * 65)

    # Build chains
    taught_seqs, test_questions, direct_questions = build_transitive_chains()
    log(f"\n  Taught sequences:     {len(taught_seqs)}")
    log(f"  Transitive questions: {len(test_questions)}")
    log(f"  Direct questions:     {len(direct_questions)}")

    # Create WM
    wm = make_wm(taught_seqs, repetitions=args.reps)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Probe: can the WM find the right pivots? ──
    log(f"\n{'─' * 65}")
    log("  PIVOT PROBE: Does the WM find useful intermediates?")
    log(f"{'─' * 65}")

    probe_cases = [
        (["Paris", "capital_continent"], "France", "Europe"),
        (["Tokyo", "capital_continent"], "Japan", "Asia"),
        (["O", "symbol_state"], "oxygen", "gas"),
        (["cat", "member_super"], "mammal", "animal"),
    ]
    for ctx, expected_pivot, expected_answer in probe_cases:
        pivots = wm.find_pivot_candidates(ctx, k=3)
        pivot_names = [p[0] for p in pivots]
        found = expected_pivot in pivot_names
        log(f"  {' '.join(ctx):30s} pivots: {pivot_names[:3]}"
            f"  {'found ' + expected_pivot if found else 'MISSING ' + expected_pivot}")

        # Also check pivot affinity for the correct answer
        options = [[expected_answer], ["wrong1"], ["wrong2"], ["wrong3"], ["wrong4"]]
        wm.reset_memory()
        wm.observe_tokens(ctx + ["?"], read_only=True)
        aff = compute_pivot_affinity(wm, ctx, options)
        log(f"    Pivot affinity for '{expected_answer}': {aff[0]:.3f}"
            f"  (others: {[f'{a:.3f}' for a in aff[1:]]})")

    # ── Condition 0: Raw pivot signal (no AN, just argmax of pivot affinity) ──
    log(f"\n{'─' * 65}")
    log("  CONDITION 0: RAW PIVOT SIGNAL (no AN)")
    log(f"{'─' * 65}")

    pivot_correct = 0
    pivot_total = 0
    for context_tokens, correct_answer, distractors in test_questions:
        correct_idx = random.randint(0, 4)
        pool = list(distractors)
        random.shuffle(pool)
        options = []
        for i in range(5):
            if i == correct_idx:
                options.append(correct_answer)
            elif pool:
                options.append(pool.pop())
            else:
                options.append(f"unknown_{i}")
        option_tokens = [[opt] for opt in options]
        wm.reset_memory()
        wm.observe_tokens(context_tokens + ["?"], read_only=True)
        aff = compute_pivot_affinity(wm, context_tokens, option_tokens)
        chosen = max(range(5), key=lambda i: aff[i])
        if chosen == correct_idx:
            pivot_correct += 1
        pivot_total += 1

    raw_pivot_acc = pivot_correct / max(pivot_total, 1)
    log(f"  Raw pivot affinity accuracy on transitive: {raw_pivot_acc:.1%}")
    log(f"  (This is the CEILING for what pivot signal can provide)")

    # ── Run AN conditions ──
    conditions = ["standard", "pivot"]
    results = {}

    for state_type in conditions:
        log(f"\n{'─' * 65}")
        log(f"  CONDITION: {state_type.upper()}")
        log(f"{'─' * 65}")

        random.seed(args.seed)
        torch.manual_seed(args.seed)

        an = make_an_for_state(wm, state_type)

        # Untrained baseline
        direct_pre = eval_questions_with_state(wm, an, direct_questions, state_type)
        trans_pre = eval_questions_with_state(wm, an, test_questions, state_type)
        log(f"  Untrained — Direct: {direct_pre:.1%}, Transitive: {trans_pre:.1%}")

        # Train on DIRECT facts only
        log(f"  Training on direct facts ({args.train} eps)...")
        ppo_train_with_state(wm, an, direct_questions, args.train, state_type)

        direct_post = eval_questions_with_state(wm, an, direct_questions, state_type)
        trans_post = eval_questions_with_state(wm, an, test_questions, state_type)
        log(f"  Trained   — Direct: {direct_post:.1%}, Transitive: {trans_post:.1%}")

        results[state_type] = {
            "direct_pre": direct_pre, "trans_pre": trans_pre,
            "direct_post": direct_post, "trans_post": trans_post,
        }

    # ── Curriculum conditions: varying amounts of transitive signal ──
    for frac_label, frac in [("5%", 0.05), ("10%", 0.10), ("25%", 0.25), ("100%", 1.0)]:
        log(f"\n{'─' * 65}")
        log(f"  CONDITION: PIVOT + {frac_label} TRANSITIVE CURRICULUM")
        log(f"{'─' * 65}")

        random.seed(args.seed)
        torch.manual_seed(args.seed)

        an_cur = make_an_for_state(wm, "pivot")

        # Build curriculum: mostly direct + some transitive
        n_trans = max(1, int(len(test_questions) * frac))
        trans_subset = random.sample(test_questions, min(n_trans, len(test_questions)))
        curriculum = direct_questions + trans_subset
        ppo_train_with_state(wm, an_cur, curriculum, args.train, "pivot")

        direct_cur = eval_questions_with_state(wm, an_cur, direct_questions, "pivot")
        trans_cur = eval_questions_with_state(wm, an_cur, test_questions, "pivot")
        log(f"  Curriculum — Direct: {direct_cur:.1%}, Transitive: {trans_cur:.1%}")

        results[f"curriculum_{frac_label}"] = {
            "direct_post": direct_cur, "trans_post": trans_cur,
        }

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  QUERY DECOMPOSITION SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Condition':<28} {'Direct':>8} {'Trans':>8} {'Trans Δ':>8}")
    log(f"  {'─' * 56}")

    log(f"  {'Raw pivot (no AN)':<28} {'—':>8} {raw_pivot_acc:>7.1%}")

    base_trans = results["standard"]["trans_post"]
    for label, key in [
        ("Standard (baseline)", "standard"),
        ("Pivot-augmented", "pivot"),
        ("Curriculum 5%", "curriculum_5%"),
        ("Curriculum 10%", "curriculum_10%"),
        ("Curriculum 25%", "curriculum_25%"),
        ("Curriculum 100%", "curriculum_100%"),
    ]:
        r = results[key]
        delta = r["trans_post"] - base_trans if key != "standard" else 0.0
        log(f"  {label:<28} {r['direct_post']:>7.1%} {r['trans_post']:>7.1%} {delta:>+7.1%}")

    log(f"  {'Random baseline':<28} {'20.0%':>8} {'20.0%':>8}")

    # Key metric: does pivot signal improve transitive without mixed training?
    pivot_gain = results["pivot"]["trans_post"] - results["standard"]["trans_post"]

    log(f"\n  Raw pivot ceiling:  {raw_pivot_acc:.1%}")
    log(f"  Pivot signal effect: {pivot_gain:+.1%}")

    if raw_pivot_acc > 0.5:
        log(f"  WM pivot discovery is STRONG — information is there")
    if pivot_gain > 0.05:
        log(f"  Pivot signal HELPS — AN learns to use multi-hop information")
    elif pivot_gain > -0.05:
        log(f"  Pivot signal neutral — AN ignores pivot channel with direct-only training")
    else:
        log(f"  Pivot signal HURTS — additional signal confuses the AN")

    if raw_pivot_acc > 0.5 and pivot_gain < 0.05:
        log(f"\n  Diagnosis: WM has the information but AN lacks training signal to use it.")
        log(f"  The pivot channel is ignored because direct-fact training never rewards multi-hop.")
        log(f"  Need: compositional training signal or curriculum that rewards pivot use.")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_decomposition.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"decomposition_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_decomposition.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=30)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
