"""
AN–WM Co-Evolution — Failure-driven world model expansion.

The AN's failures reveal what the WM doesn't know. This module:
1. Collects detailed failure data during evaluation
2. Analyzes failures to identify knowledge gaps
3. Generates targeted teaching sequences to fill those gaps
4. Feeds them back to the WM, then continues AN training

The loop: train AN → collect failures → analyze → generate data → expand WM → retrain
"""

from collections import Counter
from dataclasses import dataclass, field
import random
import torch
import torch.nn.functional as F


@dataclass
class FailureRecord:
    context_tokens: list[str]
    correct_token: str
    chosen_token: str
    options: list[str]
    relevance_scores: list[float]
    correct_score: float
    chosen_score: float


@dataclass
class KnowledgeGap:
    gap_type: str  # "no_signal", "weak_signal", "misleading"
    context_tokens: list[str]
    target_token: str
    count: int = 1


def collect_failures(wm, an, env, episodes: int = 10) -> list[FailureRecord]:
    """Run evaluation and collect detailed data on every failure."""
    failures = []

    for _ in range(episodes):
        env.reset()
        wm.reset_memory()
        done = False

        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)

            # Get AN decision
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()

            # Get WM relevance scores for analysis
            flat_options = [opt[0] for opt in option_tokens]
            scores = wm.query_token_relevance(flat_options, context)

            correct_idx = env.correct_idx

            if action != correct_idx:
                failures.append(FailureRecord(
                    context_tokens=list(context),
                    correct_token=env.correct_token,
                    chosen_token=flat_options[action],
                    options=flat_options,
                    relevance_scores=scores,
                    correct_score=scores[correct_idx],
                    chosen_score=scores[action],
                ))

            _, _, done, _ = env.step(action)

    return failures


def analyze_gaps(failures: list[FailureRecord]) -> list[KnowledgeGap]:
    """Analyze failures to identify knowledge gap patterns."""
    gaps = []

    # Group failures by type
    no_signal = []      # correct answer scores 0
    weak_signal = []    # correct answer scores > 0 but low
    misleading = []     # wrong answer scores higher than correct

    for f in failures:
        if f.correct_score == 0:
            no_signal.append(f)
        elif f.chosen_score > f.correct_score:
            misleading.append(f)
        else:
            weak_signal.append(f)

    # Aggregate no-signal gaps by (context pattern, target)
    no_signal_counter: Counter = Counter()
    no_signal_contexts: dict[str, list[str]] = {}
    for f in no_signal:
        key = f.correct_token
        no_signal_counter[key] += 1
        if key not in no_signal_contexts:
            no_signal_contexts[key] = f.context_tokens

    for token, count in no_signal_counter.most_common():
        gaps.append(KnowledgeGap(
            gap_type="no_signal",
            context_tokens=no_signal_contexts[token],
            target_token=token,
            count=count,
        ))

    # Aggregate weak-signal gaps
    weak_counter: Counter = Counter()
    weak_contexts: dict[str, list[str]] = {}
    for f in weak_signal:
        key = f.correct_token
        weak_counter[key] += 1
        if key not in weak_contexts:
            weak_contexts[key] = f.context_tokens

    for token, count in weak_counter.most_common():
        gaps.append(KnowledgeGap(
            gap_type="weak_signal",
            context_tokens=weak_contexts[token],
            target_token=token,
            count=count,
        ))

    # Aggregate misleading gaps
    misleading_counter: Counter = Counter()
    misleading_contexts: dict[str, list[str]] = {}
    for f in misleading:
        key = f.correct_token
        misleading_counter[key] += 1
        if key not in misleading_contexts:
            misleading_contexts[key] = f.context_tokens

    for token, count in misleading_counter.most_common():
        gaps.append(KnowledgeGap(
            gap_type="misleading",
            context_tokens=misleading_contexts[token],
            target_token=token,
            count=count,
        ))

    return gaps


def generate_targeted_sequences(gaps: list[KnowledgeGap],
                                corpus: list[list[str]] | None = None,
                                seqs_per_gap: int = 5) -> list[list[str]]:
    """
    Generate teaching sequences targeted at knowledge gaps.

    For each gap, creates sequences that place the target token in
    positional context with the failing context tokens, building
    the co-occurrence paths the WM is missing.
    """
    sequences = []
    corpus_set = set()
    if corpus:
        for seq in corpus:
            corpus_set.update(seq)

    for gap in gaps:
        target = gap.target_token
        context = gap.context_tokens
        reps = max(1, min(seqs_per_gap, gap.count))

        if gap.gap_type == "no_signal":
            # WM has no path from context to target.
            # Create sequences that directly link them.
            for _ in range(reps):
                # context + target (direct teaching)
                sequences.append(context + [target])
                # Also teach with some variation: subsample context
                if len(context) >= 2:
                    sub = random.sample(context, max(1, len(context) - 1))
                    sequences.append(sub + [target])

        elif gap.gap_type == "weak_signal":
            # WM has a weak path. Reinforce with repetition + variation.
            for _ in range(reps):
                sequences.append(context + [target])

        elif gap.gap_type == "misleading":
            # WM points to wrong answer. Reinforce correct association.
            # More aggressive: repeat the correct pattern multiple times.
            for _ in range(reps * 2):
                sequences.append(context + [target])
                if len(context) >= 2:
                    sub = random.sample(context, max(1, len(context) - 1))
                    sequences.append(sub + [target])

    return sequences


def co_evolution_loop(wm, an, env, optimizer, corpus=None,
                      rounds: int = 5, train_episodes: int = 200,
                      eval_episodes: int = 10, seqs_per_gap: int = 5,
                      verbose: bool = True) -> dict:
    """
    Run the full AN–WM co-evolution loop.

    Each round:
    1. Train AN on the current WM
    2. Evaluate and collect failures
    3. Analyze gaps
    4. Generate targeted sequences
    5. Feed to WM
    6. Repeat

    Returns dict with per-round metrics.
    """
    batch_size = 5
    history = {
        "accuracy": [],
        "failures": [],
        "gaps_found": [],
        "sequences_generated": [],
    }

    for round_i in range(rounds):
        # ── Train AN ──
        updates = train_episodes // batch_size
        for update_i in range(updates):
            all_states, all_actions, all_log_probs = [], [], []
            all_advantages, all_returns = [], []

            for _ in range(batch_size):
                obs = env.reset()
                wm.reset_memory()
                states, actions, log_probs_old, values, rewards = [], [], [], [], []
                done = False

                while not done:
                    tokens = env.get_problem_tokens()
                    wm.observe_tokens(tokens)
                    option_tokens = env.get_option_tokens()
                    context = env.get_context_tokens()
                    state = wm.get_compact_state_tensor(
                        option_tokens, context_tokens=context)

                    with torch.no_grad():
                        logits, value = an(state)
                        probs = F.softmax(logits, dim=-1)
                        dist = torch.distributions.Categorical(probs)
                        action = dist.sample()
                        log_prob = dist.log_prob(action)

                    states.append(state.clone())
                    actions.append(action.item())
                    log_probs_old.append(log_prob.item())
                    values.append(value.item())
                    obs, reward, done, info = env.step(action.item())
                    rewards.append(reward)

                # GAE
                advantages, returns = [], []
                gae, next_val = 0.0, 0.0
                for t in reversed(range(len(rewards))):
                    delta = rewards[t] + 0.99 * next_val - values[t]
                    gae = delta + 0.99 * 0.95 * gae
                    advantages.insert(0, gae)
                    returns.insert(0, gae + values[t])
                    next_val = values[t]

                all_states.extend(states)
                all_actions.extend(actions)
                all_log_probs.extend(log_probs_old)
                all_advantages.extend(advantages)
                all_returns.extend(returns)

            # PPO update
            states_t = torch.stack(all_states)
            actions_t = torch.tensor(all_actions, dtype=torch.long)
            old_lp_t = torch.tensor(all_log_probs)
            adv_t = torch.tensor(all_advantages)
            ret_t = torch.tensor(all_returns)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            for _ in range(4):
                logits, vals = an(states_t)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_lp = dist.log_prob(actions_t)
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_lp - old_lp_t)
                s1 = ratio * adv_t
                s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
                loss = (-torch.min(s1, s2).mean()
                        + 0.5 * F.smooth_l1_loss(vals, ret_t)
                        - 0.05 * entropy)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
                optimizer.step()

        # ── Evaluate and collect failures ──
        failures = collect_failures(wm, an, env, eval_episodes)
        total_problems = eval_episodes * env.max_rounds
        accuracy = 1.0 - len(failures) / max(total_problems, 1)

        # ── Analyze gaps ──
        gaps = analyze_gaps(failures)

        # ── Generate targeted sequences ──
        new_seqs = generate_targeted_sequences(
            gaps, corpus=corpus, seqs_per_gap=seqs_per_gap)

        # ── Feed to WM ──
        if new_seqs:
            wm.pre_teach(new_seqs, verbose=False)

        history["accuracy"].append(accuracy)
        history["failures"].append(len(failures))
        history["gaps_found"].append(len(gaps))
        history["sequences_generated"].append(len(new_seqs))

        if verbose:
            no_sig = sum(1 for g in gaps if g.gap_type == "no_signal")
            weak = sum(1 for g in gaps if g.gap_type == "weak_signal")
            mislead = sum(1 for g in gaps if g.gap_type == "misleading")
            print(f"  Round {round_i+1}/{rounds}: "
                  f"acc={accuracy:.1%}, "
                  f"failures={len(failures)}, "
                  f"gaps(no/weak/mis)={no_sig}/{weak}/{mislead}, "
                  f"new_seqs={len(new_seqs)}")

    return history
