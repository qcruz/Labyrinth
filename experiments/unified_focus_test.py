"""
Unified Focus Test — One AN learns task + reading simultaneously.

The ReadingWrapper interleaves text segments into FactsQA training.
The AN has 6 actions: 0-4 = answer, 5 = focus. It must learn both
to answer questions correctly AND to selectively reinforce useful text.

Protocol:
  1. Build WM with minimal facts
  2. Train unified AN on ReadingWrapper(FactsQA + text segments)
  3. Compare: unified AN vs task-only AN vs all-absorb baseline
  4. Track focus selectivity and score correlation

Usage:
    python3 -m experiments.unified_focus_test
    python3 -m experiments.unified_focus_test --transformer
    python3 -m experiments.unified_focus_test --transformer --llama
"""

import argparse
import random
import re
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
from src.environments.reading_wrapper import ReadingWrapper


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


GOOD_TEXT = """
The capital of France is Paris. Paris is located in Europe.
Germany has its capital in Berlin. Berlin is a major European city.
Japan is a country in Asia. The capital of Japan is Tokyo.
Brazil is located in South America. The capital of Brazil is Brasilia.
Egypt is a country in Africa. The capital of Egypt is Cairo.
India is a country in Asia. The capital of India is Delhi.
A dog is a mammal. Mammals are warm-blooded animals.
A cat is also a mammal. Cats and dogs are common pets.
An eagle is a bird. Birds have feathers and can fly.
A snake is a reptile. Reptiles are cold-blooded animals.
Hydrogen has the symbol H and is a gas element.
Oxygen has the symbol O and is also a gas.
Iron has the symbol Fe and is a solid metal.
Gold has the symbol Au and is a precious solid metal.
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
run fly swim walk talk eat sleep drink.
one two three blue red fast slow big.
noise more noise and even more noise here.
purple flying carpet underwater basket weaving class.
"""


def create_an(wm, num_actions, use_transformer):
    """Create an AN with given action count."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    if use_transformer:
        return TransformerActionNetwork(
            input_size=input_size, num_actions=num_actions,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        return ActionNetwork(input_size=input_size, num_actions=num_actions,
                             hidden_size=128, component_splits=splits)


def ppo_train(wm, an, env, episodes):
    """PPO training loop."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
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

            if not rewards:
                continue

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

    return an


def evaluate_task(wm, an, episodes=10):
    """Evaluate task accuracy (FactsQA), handling both 5 and 6 action ANs."""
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

            with torch.no_grad():
                logits, value = an(state)
                # Only consider task actions (0-4), not focus action
                task_logits = logits[:5]
                action = task_logits.argmax().item()

            obs, reward, done, info = env.step(action)
            total_problems += 1
            if info.get("correct"):
                total_correct += 1
    return total_correct / max(total_problems, 1)


def generate_llama_segments(num_prompts=5):
    """Generate text from local Llama."""
    prompts = [
        "Tell me about France and its capital city. Keep it brief.",
        "What are mammals? Give examples. Keep it brief.",
        "Describe the element hydrogen briefly.",
        "What day comes after Wednesday?",
        "Tell me about Japan briefly.",
        "What is a reptile? Keep it brief.",
        "Describe gold as a chemical element briefly.",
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
                clean = re.sub(r'\x1b\[[0-9;?]*[a-zA-Z]', '', result.stdout)
                clean = re.sub(r'\x1b\][^\x07]*\x07', '', clean)
                segments.extend(tokenize_text(clean))
        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue
    return segments


def run_test(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 65)
    print(f"  UNIFIED FOCUS TEST — {an_type} AN")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Prepare text segments ──
    good_segs = tokenize_text(GOOD_TEXT)
    bad_segs = tokenize_text(BAD_TEXT)
    llama_segs = []

    if args.llama:
        print("\n  Generating Llama text...")
        llama_segs = generate_llama_segments(args.llama_prompts)
        print(f"    Got {len(llama_segs)} segments from Llama")

    all_segs = good_segs + bad_segs + llama_segs
    print(f"\n  Text pool: {len(good_segs)} good, {len(bad_segs)} bad"
          f"{f', {len(llama_segs)} llama' if llama_segs else ''}"
          f" = {len(all_segs)} total")

    good_set = set(tuple(s) for s in good_segs)
    bad_set = set(tuple(s) for s in bad_segs)

    # ── Condition A: Task-only baseline (no reading) ──
    print(f"\n  Condition A: Task-only baseline ({args.train} eps)...")
    wm_a = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_a.pre_teach(facts_starter_library("minimal"), verbose=False)
    diag_a = wm_a.get_diagnostics()

    facts_env_a = FactsQAEnv(difficulty=1)
    an_a = create_an(wm_a, 5, args.transformer)
    ppo_train(wm_a, an_a, facts_env_a, args.train)
    acc_a = evaluate_task(wm_a, an_a, args.eval)
    print(f"    FactsQA: {acc_a:.1%}")
    print(f"    WM: {diag_a['total_nodes']} nodes")

    # ── Condition B: All-absorb baseline (absorb everything, no choice) ──
    print(f"\n  Condition B: All-absorb baseline ({args.train} eps)...")
    wm_b = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_b.pre_teach(facts_starter_library("minimal"), verbose=False)
    # Absorb all text unconditionally
    for seg in all_segs:
        for _ in range(3):
            wm_b.observe_sequence(seg)
    diag_b = wm_b.get_diagnostics()

    facts_env_b = FactsQAEnv(difficulty=1)
    an_b = create_an(wm_b, 5, args.transformer)
    ppo_train(wm_b, an_b, facts_env_b, args.train)
    acc_b = evaluate_task(wm_b, an_b, args.eval)
    print(f"    FactsQA: {acc_b:.1%}")
    print(f"    WM: {diag_b['total_nodes']} nodes")

    # ── Condition C: Unified AN with reading wrapper ──
    print(f"\n  Condition C: Unified AN with reading ({args.train} eps)...")
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(facts_starter_library("minimal"), verbose=False)

    facts_env_c = FactsQAEnv(difficulty=1)
    reading_env = ReadingWrapper(
        facts_env_c, wm_c, all_segs,
        reading_frequency=0.3,
        focus_repeats=3,
        focus_cost=0.1,
        abstain_cost=0.5)

    an_c = create_an(wm_c, 6, args.transformer)  # 5 task + 1 focus
    ppo_train(wm_c, an_c, reading_env, args.train)

    acc_c = evaluate_task(wm_c, an_c, args.eval)
    stats_c = reading_env.get_stats()
    diag_c = wm_c.get_diagnostics()

    print(f"    FactsQA: {acc_c:.1%}")
    print(f"    WM: {diag_c['total_nodes']} nodes")
    print(f"    Reading: {stats_c['focused']} focused, {stats_c['skipped']} skipped, "
          f"rate={stats_c['focus_rate']:.1%}")

    # Analyze what was focused
    focused_good = sum(1 for s in reading_env.focused_segments if tuple(s) in good_set)
    focused_bad = sum(1 for s in reading_env.focused_segments if tuple(s) in bad_set)
    focused_llama = len(reading_env.focused_segments) - focused_good - focused_bad
    total_focused = max(len(reading_env.focused_segments), 1)
    print(f"    Focused: {focused_good} good, {focused_bad} bad"
          f"{f', {focused_llama} llama' if llama_segs else ''}")
    print(f"    Good selectivity: {focused_good / total_focused:.0%}")

    # ── Summary ──
    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Condition':<35} {'FactsQA':>8} {'WM Nodes':>9} {'Focus':>6}")
    print(f"  {'─' * 60}")
    print(f"  {'A: Task-only (no text)':<35} {acc_a:>7.1%} {diag_a['total_nodes']:>9} {'N/A':>6}")
    print(f"  {'B: All-absorb (no choice)':<35} {acc_b:>7.1%} {diag_b['total_nodes']:>9} {'all':>6}")
    print(f"  {'C: Unified AN (selective focus)':<35} {acc_c:>7.1%} {diag_c['total_nodes']:>9} {stats_c['focused']:>6}")
    print(f"  {'─' * 60}")

    print(f"\n  C vs A (reading benefit):  {acc_c - acc_a:+.1%}")
    print(f"  C vs B (selectivity benefit): {acc_c - acc_b:+.1%}")

    if acc_c > acc_a and acc_c >= acc_b:
        print(f"\n  PASS: Selective focus matches or beats blind absorption")
    elif acc_c > acc_a:
        print(f"\n  PARTIAL: Focus helps over baseline but blind absorption is better")
    else:
        print(f"\n  BASELINE: Focus not yet helping — needs more training")

    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Focus Test")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transformer", action="store_true")
    parser.add_argument("--llama", action="store_true")
    parser.add_argument("--llama-prompts", type=int, default=5)
    args = parser.parse_args()
    run_test(args)
