"""
Absorption Learning Test — Does absorbing conversation patterns improve structure?

Tests the full pipeline:
  1. Build a WM with factual knowledge only (no conversational patterns)
  2. Train AN on ResponseQualityEnv → measure baseline accuracy
  3. Generate "good model output" conversation text
  4. Run ConversationAbsorber to selectively absorb high-quality segments
  5. Re-evaluate ResponseQualityEnv → measure improvement

If absorption works, the WM gains structural patterns (sentence templates,
word ordering, concept presentation) that help the AN distinguish good
responses from bad ones — even without retraining the AN.

Usage:
    python3 -m experiments.absorption_test
    python3 -m experiments.absorption_test --transformer
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.response_quality import ResponseQualityEnv
from src.environments.conversation_absorber import ConversationAbsorber


# ── Sample "good model output" for absorption ──
# These represent well-structured responses an open-source model might produce.
# The absorber should learn to recognize and absorb these patterns.

GOOD_CONVERSATIONS = """
User: What can you tell me about France?
Assistant: France is a country in Europe. Its capital is Paris. France is known for its culture and history.

User: What is carbon?
Assistant: Carbon is a solid element with the symbol C and atomic number 6. It is essential for all known life.

User: Tell me about mammals.
Assistant: A mammal is a type of animal. Mammals are warm-blooded and typically have fur or hair. Dogs and cats are common mammals.

User: What comes after Monday?
Assistant: Tuesday comes after Monday. The days of the week follow a fixed sequence from Monday through Sunday.

User: Where is Japan located?
Assistant: Japan is a country in Asia. Its capital is Tokyo. Japan is an island nation in the Pacific Ocean.

User: What is oxygen?
Assistant: Oxygen is a gas with the symbol O and atomic number 8. It is essential for respiration in most living organisms.

User: Tell me about birds.
Assistant: A bird is a type of animal. Birds are characterized by feathers, beaks, and the ability to fly. Eagles and sparrows are examples of birds.

User: What is the capital of Germany?
Assistant: The capital of Germany is Berlin. Germany is a country located in Europe.

User: Tell me about iron.
Assistant: Iron is a solid element with the symbol Fe and atomic number 26. It is widely used in construction and manufacturing.

User: What are reptiles?
Assistant: A reptile is a type of animal. Reptiles are cold-blooded vertebrates with scales. Snakes and lizards are examples of reptiles.
"""

# Mediocre/bad conversations for comparison
BAD_CONVERSATIONS = """
User: What about France?
Assistant: yeah France things stuff

User: carbon?
Assistant: carbon something element maybe gas no solid

User: mammals
Assistant: jump blue fast mammals purple sing red

User: monday what
Assistant: days Monday blue running fast

User: Japan?
Assistant: place Japan stuff Tokyo maybe not sure

User: oxygen explain
Assistant: oxygen gas things number symbol stuff

User: birds info
Assistant: birds fly things purple red blue jump

User: Germany capital
Assistant: capital things Germany stuff maybe

User: iron tell
Assistant: iron Fe stuff solid things jump blue

User: reptiles
Assistant: reptile animal things cold purple jump fast
"""


def train_an(wm, env, train_episodes=500, use_transformer=False):
    """Train a fresh AN on ResponseQualityEnv."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    if use_transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                           hidden_size=128, component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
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

    return an


def evaluate(wm, an, env, eval_episodes=20):
    """Evaluate AN accuracy on ResponseQualityEnv."""
    total_correct = 0
    total_problems = 0
    quality_picks = {0: 0, 1: 0, 2: 0, 3: 0}

    for _ in range(eval_episodes):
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
            quality_picks[info.get("chosen_quality", 0)] = \
                quality_picks.get(info.get("chosen_quality", 0), 0) + 1

    accuracy = total_correct / max(total_problems, 1)
    return accuracy, quality_picks


def run_test(args):
    an_type = "Transformer" if args.transformer else "MLP"
    print("=" * 65)
    print(f"  ABSORPTION LEARNING TEST — {an_type} AN")
    print("=" * 65)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Phase 1: Build WM with factual knowledge only ──
    print("\n  Phase 1: Building WM with factual knowledge...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    teaching_data = facts_starter_library("standard")
    wm.pre_teach(teaching_data, verbose=False)
    diag = wm.get_diagnostics()
    print(f"    WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Phase 2: Train AN on ResponseQualityEnv (baseline) ──
    print(f"\n  Phase 2: Training AN on ResponseQualityEnv ({args.train} eps)...")
    env = ResponseQualityEnv(difficulty=1)
    an = train_an(wm, env, args.train, args.transformer)

    print("\n  Phase 2: Evaluating baseline...")
    baseline_acc, baseline_picks = evaluate(wm, an, env, args.eval)
    print(f"    Baseline accuracy: {baseline_acc:.1%}")
    print(f"    Quality picks: {dict(baseline_picks)}")

    # ── Phase 3: Absorb good conversation patterns ──
    print("\n  Phase 3: Absorbing good conversation patterns...")
    absorber = ConversationAbsorber(
        wm, an, quality_threshold=0.15, absorption_rate=1.0)

    good_result = absorber.absorb_conversation(GOOD_CONVERSATIONS)
    print(f"    Good conversations: {good_result['total_segments']} segments, "
          f"{good_result['absorbed']} absorbed, {good_result['rejected']} rejected")
    if good_result['absorbed'] > 0:
        print(f"    Avg quality (absorbed): {good_result['avg_quality']:.3f}")

    diag_after = wm.get_diagnostics()
    print(f"    WM after absorption: {diag_after['total_nodes']} nodes, "
          f"{diag_after['total_edges']} edges "
          f"(+{diag_after['total_nodes'] - diag['total_nodes']} nodes, "
          f"+{diag_after['total_edges'] - diag['total_edges']} edges)")

    # ── Phase 4: Re-evaluate WITHOUT retraining AN ──
    print("\n  Phase 4: Re-evaluating after absorption (no AN retraining)...")
    post_acc, post_picks = evaluate(wm, an, env, args.eval)
    print(f"    Post-absorption accuracy: {post_acc:.1%} "
          f"(was {baseline_acc:.1%}, delta {post_acc - baseline_acc:+.1%})")
    print(f"    Quality picks: {dict(post_picks)}")

    # ── Phase 5: Retrain AN on enriched WM ──
    print(f"\n  Phase 5: Retraining AN on enriched WM ({args.train} eps)...")
    an_retrained = train_an(wm, env, args.train, args.transformer)
    retrained_acc, retrained_picks = evaluate(wm, an_retrained, env, args.eval)
    print(f"    Retrained accuracy: {retrained_acc:.1%} "
          f"(baseline was {baseline_acc:.1%}, delta {retrained_acc - baseline_acc:+.1%})")
    print(f"    Quality picks: {dict(retrained_picks)}")

    # ── Phase 6: Absorb BAD conversations and compare ──
    print("\n  Phase 6: Testing bad conversation absorption...")
    wm_bad = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_bad.pre_teach(teaching_data, verbose=False)

    # Train AN on clean WM
    an_bad = train_an(wm_bad, env, args.train, args.transformer)
    bad_baseline_acc, _ = evaluate(wm_bad, an_bad, env, args.eval)

    # Absorb bad conversations (lower threshold to force absorption)
    absorber_bad = ConversationAbsorber(
        wm_bad, an_bad, quality_threshold=0.0, absorption_rate=1.0)
    bad_result = absorber_bad.absorb_conversation(BAD_CONVERSATIONS)
    print(f"    Bad conversations: {bad_result['total_segments']} segments, "
          f"{bad_result['absorbed']} absorbed")

    bad_post_acc, _ = evaluate(wm_bad, an_bad, env, args.eval)
    print(f"    Bad absorption accuracy: {bad_post_acc:.1%} "
          f"(baseline was {bad_baseline_acc:.1%}, delta {bad_post_acc - bad_baseline_acc:+.1%})")

    # ── Summary ──
    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  {'Condition':<35} {'Accuracy':>10}")
    print(f"  {'─' * 46}")
    print(f"  {'Baseline (facts only)':<35} {baseline_acc:>9.1%}")
    print(f"  {'+ Good absorption (no retrain)':<35} {post_acc:>9.1%}")
    print(f"  {'+ Good absorption (retrained)':<35} {retrained_acc:>9.1%}")
    print(f"  {'+ Bad absorption (no retrain)':<35} {bad_post_acc:>9.1%}")
    print(f"  {'─' * 46}")

    good_delta = post_acc - baseline_acc
    bad_delta = bad_post_acc - bad_baseline_acc
    retrain_delta = retrained_acc - baseline_acc

    print(f"\n  Good absorption effect (no retrain): {good_delta:+.1%}")
    print(f"  Good absorption effect (retrained):  {retrain_delta:+.1%}")
    print(f"  Bad absorption effect (no retrain):   {bad_delta:+.1%}")

    if good_delta > 0 and bad_delta <= 0:
        print(f"\n  PASS: Good absorption helps, bad absorption doesn't")
    elif good_delta > 0:
        print(f"\n  PARTIAL: Good absorption helps but bad also does (no discrimination)")
    elif retrain_delta > 0:
        print(f"\n  PARTIAL: Absorption helps after retraining but not immediately")
    else:
        print(f"\n  BASELINE: No measurable effect yet — need more training/data")

    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Absorption Learning Test")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes per condition")
    parser.add_argument("--eval", type=int, default=20,
                        help="Eval episodes per condition")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transformer", action="store_true",
                        help="Use TransformerActionNetwork")
    args = parser.parse_args()
    run_test(args)
