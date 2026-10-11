"""
Focus Learning Test — Does selective reinforcement improve benchmark scores?

Protocol:
  1. Build WM with minimal knowledge, train task AN on FactsQA
  2. Train a separate focus AN (2 actions: skip/focus) on text segments
  3. Reward for focus AN = benchmark accuracy delta after each reading round
  4. Multiple rounds: read text → benchmark → reward focus choices → repeat
  5. Track: does the focus AN learn selectivity? Do scores improve?

The focus AN uses the same WM state tensor as the task AN — it can see
the same triangulation signals. It learns to recognize which text segments
contain patterns that will help the task AN perform better.

Usage:
    python3 -m experiments.focus_test
    python3 -m experiments.focus_test --transformer
    python3 -m experiments.focus_test --transformer --llama
"""

import argparse
import copy
import random
import subprocess
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv
from src.environments.focus import FocusEnv


def tokenize_text(text: str) -> list[list[str]]:
    """Split raw text into token segments."""
    segments = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line[:20]:
            line = line.split(":", 1)[1].strip()
        tokens = []
        for word in line.lower().split():
            clean = word.strip(".,!?;:'\"()[]")
            if clean:
                if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
                    tokens.append(clean[:-1])
                else:
                    tokens.append(clean)
        if len(tokens) >= 3:
            segments.append(tokens)
    return segments


# ── Text sources ──

GOOD_TEXT = """
The capital of France is Paris. Paris is located in Europe.
Germany has its capital in Berlin. Berlin is a major European city.
Japan is a country in Asia. The capital of Japan is Tokyo.
Brazil is located in South America. The capital of Brazil is Brasilia.
A dog is a mammal. Mammals are warm-blooded animals.
A cat is also a mammal. Cats and dogs are common pets.
An eagle is a bird. Birds have feathers and can fly.
A snake is a reptile. Reptiles are cold-blooded animals.
Hydrogen has the symbol H. Hydrogen is a gas.
Oxygen has the symbol O. Oxygen is also a gas.
Iron has the symbol Fe. Iron is a solid metal.
Gold has the symbol Au. Gold is a solid precious metal.
Monday comes before Tuesday. Wednesday follows Tuesday.
Thursday comes after Wednesday. Friday follows Thursday.
"""

BAD_TEXT = """
jump blue fast purple sing red green yellow.
the the the is is is of of of.
capital capital capital France France France.
random words without meaning or structure here today.
purple monkey dishwasher blue fast jump sing.
yesterday tomorrow maybe never always sometimes perhaps.
aaaa bbbb cccc dddd eeee ffff gggg.
run fly swim walk talk eat sleep drink.
one two three blue red fast slow big.
noise more noise and even more noise here.
"""


def evaluate_facts(wm, an, episodes=10):
    """Evaluate task AN on FactsQA."""
    env = FactsQAEnv(difficulty=1)
    total_correct = 0
    total_problems = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=context)
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total_problems += 1
            if info.get("correct"):
                total_correct += 1
    return total_correct / max(total_problems, 1)


def train_task_an(wm, episodes, use_transformer):
    """Train a fresh task AN on FactsQA."""
    env = FactsQAEnv(difficulty=1)
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=5,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=5,
                           hidden_size=128, component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    _ppo_train(wm, an, optimizer, env, episodes)
    return an


def create_focus_an(wm, use_transformer):
    """Create a focus AN (2 actions: skip/focus)."""
    # Focus AN sees same state as task AN (5-option state)
    # but outputs 2 actions
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=2,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=2,
                           hidden_size=128, component_splits=splits)
    return an


def _ppo_train(wm, an, optimizer, env, episodes):
    """Standard PPO training loop."""
    batch_size = 5
    updates = episodes // batch_size

    for _ in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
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

        if not all_states:
            continue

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


def focus_reading_round(wm, focus_an, segments, benchmark_reward: float):
    """One round of focus reading with PPO update.

    The focus AN reads segments, choosing focus/skip. After the round,
    we assign the benchmark_reward to all focus actions (the reward
    for having made those choices is the benchmark delta).

    Returns: states, actions, focus_count, skip_count
    """
    env = FocusEnv(segments, wm, focus_repeats=3, focus_cost=0.0)
    obs = env.reset()
    wm.reset_memory()

    states = []
    actions = []
    log_probs = []
    values = []

    done = False
    while not done:
        tokens = env.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)

        # Build state with 5-option format (pad the single segment)
        option_tokens = env.get_option_tokens()
        context = env.get_context_tokens()
        state = wm.get_compact_state_tensor(
            option_tokens, context_tokens=context)

        with torch.no_grad():
            logits, value = focus_an(state)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        states.append(state.clone())
        actions.append(action.item())
        log_probs.append(log_prob.item())
        values.append(value.item())

        obs, reward, done, info = env.step(action.item())

    stats = env.get_stats()

    # Assign benchmark reward to all steps
    # Focus actions get the reward (they caused the WM change)
    # Skip actions get 0 (no effect)
    rewards = []
    for a in actions:
        if a == 1:  # focus
            rewards.append(benchmark_reward)
        else:  # skip
            rewards.append(0.0)

    return states, actions, log_probs, values, rewards, stats


def ppo_update_focus(focus_an, optimizer, states, actions, log_probs, values, rewards):
    """PPO update for the focus AN using collected episode data."""
    if not states:
        return

    # Compute advantages
    advantages, returns = [], []
    gae, next_val = 0.0, 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + 0.99 * next_val - values[t]
        gae = delta + 0.99 * 0.95 * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[t])
        next_val = values[t]

    states_t = torch.stack(states)
    actions_t = torch.tensor(actions, dtype=torch.long)
    old_lp_t = torch.tensor(log_probs)
    adv_t = torch.tensor(advantages)
    ret_t = torch.tensor(returns)

    if adv_t.std() > 1e-8:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    for _ in range(4):
        logits, vals = focus_an(states_t)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        new_lp = dist.log_prob(actions_t)
        entropy = dist.entropy().mean()
        ratio = torch.exp(new_lp - old_lp_t)
        s1 = ratio * adv_t
        s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
        loss = (-torch.min(s1, s2).mean()
                + 0.5 * F.smooth_l1_loss(vals, ret_t)
                - 0.1 * entropy)  # higher entropy bonus for exploration
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(focus_an.parameters(), 0.5)
        optimizer.step()


def generate_llama_text(num_prompts: int = 5) -> list[list[str]]:
    """Generate text from local Llama via ollama."""
    prompts = [
        "Tell me about France and its capital city.",
        "What are mammals? Give some examples.",
        "Describe the element hydrogen.",
        "What day comes after Wednesday?",
        "Tell me about Japan.",
        "What is a reptile?",
        "Describe the element gold.",
        "What is the capital of Germany?",
    ]
    segments = []
    for prompt in prompts[:num_prompts]:
        try:
            result = subprocess.run(
                ["ollama", "run", "llama3.1", prompt],
                capture_output=True, text=True, timeout=60,
                env={**os.environ, "TERM": "dumb"})
            if result.returncode == 0 and result.stdout.strip():
                # Strip ANSI escape codes
                import re
                clean = re.sub(r'\x1b\[[0-9;?]*[a-zA-Z]', '', result.stdout)
                clean = re.sub(r'\x1b\][^\x07]*\x07', '', clean)
                segments.extend(tokenize_text(clean))
        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue
    return segments


def run_test(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 65)
    print(f"  FOCUS LEARNING TEST — {an_type} AN")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Phase 1: Build WM + train task AN ──
    print("\n  Phase 1: Building WM and training task AN...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    teaching = facts_starter_library("minimal")
    wm.pre_teach(teaching, verbose=False)
    diag0 = wm.get_diagnostics()
    print(f"    WM: {diag0['total_nodes']} nodes, {diag0['total_edges']} edges")

    task_an = train_task_an(wm, args.train, args.transformer)
    baseline = evaluate_facts(wm, task_an, args.eval)
    print(f"    Baseline FactsQA: {baseline:.1%}")

    # ── Phase 2: Create focus AN and prepare text ──
    print("\n  Phase 2: Preparing focus AN and text segments...")
    focus_an = create_focus_an(wm, args.transformer)
    focus_opt = torch.optim.Adam(focus_an.parameters(), lr=3e-4)

    # Prepare text segments
    if args.llama:
        print("    Generating text from Llama...")
        llama_segs = generate_llama_text(args.llama_prompts)
        print(f"    Got {len(llama_segs)} segments from Llama")
        all_segments = tokenize_text(GOOD_TEXT) + tokenize_text(BAD_TEXT) + llama_segs
    else:
        all_segments = tokenize_text(GOOD_TEXT) + tokenize_text(BAD_TEXT)

    # Label segments for analysis
    good_set = set(tuple(s) for s in tokenize_text(GOOD_TEXT))
    bad_set = set(tuple(s) for s in tokenize_text(BAD_TEXT))

    print(f"    Total segments: {len(all_segments)} "
          f"(good={len(good_set)}, bad={len(bad_set)}"
          f"{f', llama={len(llama_segs)}' if args.llama else ''})")

    # ── Phase 3: Focus training rounds ──
    print(f"\n  Phase 3: Focus training ({args.rounds} rounds)...")
    print(f"    {'Round':>5} {'FactsQA':>8} {'Delta':>7} {'Focused':>8} "
          f"{'Skipped':>8} {'Good%':>6}")
    print(f"    {'─' * 50}")

    prev_acc = baseline
    history = []

    for round_i in range(args.rounds):
        # Shuffle segments each round
        random.shuffle(all_segments)

        # Reading round: focus AN reads and chooses
        states, actions, lps, vals, rewards_placeholder, stats = \
            focus_reading_round(wm, focus_an, all_segments, 0.0)

        # Benchmark after reading
        current_acc = evaluate_facts(wm, task_an, args.eval)
        delta = current_acc - prev_acc

        # Assign reward: benchmark delta → all focus actions in this round
        rewards = []
        for a in actions:
            if a == 1:  # focus
                rewards.append(delta * 10.0)  # scale up for signal strength
            else:
                rewards.append(0.0)

        # Update focus AN with this reward signal
        ppo_update_focus(focus_an, focus_opt, states, actions, lps, vals, rewards)

        # Analyze selectivity
        focused_segs = [all_segments[i] for i, a in enumerate(actions) if a == 1]
        good_f = sum(1 for s in focused_segs if tuple(s) in good_set)
        total_f = max(len(focused_segs), 1)
        good_pct = good_f / total_f

        print(f"    {round_i+1:>5} {current_acc:>7.1%} {delta:>+6.1%} "
              f"{stats['focused']:>8} {stats['skipped']:>8} {good_pct:>5.0%}")

        history.append({
            "round": round_i + 1,
            "accuracy": current_acc,
            "delta": delta,
            "focused": stats["focused"],
            "skipped": stats["skipped"],
            "good_pct": good_pct,
        })

        prev_acc = current_acc

    # ── Phase 4: Final evaluation ──
    print(f"\n  Phase 4: Final evaluation...")
    final_acc = evaluate_facts(wm, task_an, args.eval)
    diag_final = wm.get_diagnostics()

    # Retrain task AN on the enriched WM
    task_an2 = train_task_an(wm, args.train, args.transformer)
    retrained_acc = evaluate_facts(wm, task_an2, args.eval)

    print(f"    Final FactsQA (original AN): {final_acc:.1%}")
    print(f"    Final FactsQA (retrained AN): {retrained_acc:.1%}")
    print(f"    WM: {diag_final['total_nodes']} nodes, {diag_final['total_edges']} edges "
          f"(+{diag_final['total_nodes'] - diag0['total_nodes']} nodes)")

    # ── Summary ──
    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    total_delta = final_acc - baseline
    retrain_delta = retrained_acc - baseline

    # Focus selectivity trend
    early_good = sum(h["good_pct"] for h in history[:3]) / min(3, len(history))
    late_good = sum(h["good_pct"] for h in history[-3:]) / min(3, len(history))
    early_focus = sum(h["focused"] for h in history[:3]) / min(3, len(history))
    late_focus = sum(h["focused"] for h in history[-3:]) / min(3, len(history))

    print(f"\n  Baseline FactsQA:           {baseline:.1%}")
    print(f"  Final FactsQA (no retrain): {final_acc:.1%} ({total_delta:+.1%})")
    print(f"  Final FactsQA (retrained):  {retrained_acc:.1%} ({retrain_delta:+.1%})")
    print(f"\n  Focus selectivity (early):  {early_good:.0%} good, {early_focus:.0f} focused")
    print(f"  Focus selectivity (late):   {late_good:.0%} good, {late_focus:.0f} focused")

    if late_good > early_good + 0.05:
        print(f"\n  LEARNING: Focus AN improved selectivity over rounds")
    elif total_delta > 0.02:
        print(f"\n  BENEFIT: Scores improved but selectivity didn't change")
    else:
        print(f"\n  BASELINE: No clear improvement — needs more rounds/data")

    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Focus Learning Test")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes for task AN")
    parser.add_argument("--eval", type=int, default=10,
                        help="Eval episodes per benchmark")
    parser.add_argument("--rounds", type=int, default=10,
                        help="Number of focus training rounds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transformer", action="store_true")
    parser.add_argument("--llama", action="store_true",
                        help="Include Llama text generation")
    parser.add_argument("--llama-prompts", type=int, default=5)
    args = parser.parse_args()
    run_test(args)
