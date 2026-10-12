"""
v2 Token Graph — Experimental Protocol

The 5-step validation of the Token Graph world model architecture:

1. Pre-teach world model with arithmetic examples (no action net)
2. Train action net using the pre-taught world model
3. Evaluate action net accuracy on a held-out test set
4. Expand world model with MORE examples (no action net retraining)
5. Re-evaluate action net on the SAME test set
   → If accuracy IMPROVES, the architecture is working

Usage:
    python3 -m experiments.v2_protocol
    python3 -m experiments.v2_protocol --pre_teach 2000 --train 200 --expand 5000
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.environments.token_math import TokenMathEnv, generate_arithmetic_examples
from src.data_generators import starter_library, generate_random_stream


def evaluate(wm: TokenGraphWorldModel, an: ActionNetwork, env: TokenMathEnv,
             num_episodes: int = 10, use_compact: bool = True) -> dict:
    """Run eval episodes and return accuracy metrics."""
    total_correct = 0
    total_problems = 0
    total_reward = 0.0

    for _ in range(num_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False

        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)

            if use_compact:
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
            else:
                state = wm.get_state_tensor()

            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total_reward += reward
            total_problems += 1
            if info.get("correct", False):
                total_correct += 1

    accuracy = total_correct / max(total_problems, 1)
    return {
        "accuracy": accuracy,
        "total_correct": total_correct,
        "total_problems": total_problems,
        "avg_reward": total_reward / max(total_problems, 1),
    }


def train_action_net(
    wm: TokenGraphWorldModel,
    an: ActionNetwork,
    env: TokenMathEnv,
    num_episodes: int = 100,
    batch_size: int = 5,
    ppo_epochs: int = 4,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_coeff: float = 0.05,
    print_every: int = 20,
    use_compact: bool = True,
) -> list[dict]:
    """Train action net using PPO with the token graph WM. Returns metrics history."""
    optimizer = torch.optim.Adam(an.parameters(), lr=lr)
    history = []
    episode_count = 0

    updates = num_episodes // batch_size
    for update_i in range(updates):
        # Collect batch of episodes
        all_states = []
        all_actions = []
        all_log_probs = []
        all_advantages = []
        all_returns = []
        batch_rewards = []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens)

                if use_compact:
                    option_tokens = env.get_option_tokens()
                    context = env.get_context_tokens()
                    state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
                else:
                    state = wm.get_state_tensor()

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

            batch_rewards.append(sum(rewards))

            # GAE
            advantages, returns = [], []
            gae = 0.0
            next_val = 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + gamma * next_val - values[t]
                gae = delta + gamma * gae_lambda * gae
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

        for _ in range(ppo_epochs):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * adv_t
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.smooth_l1_loss(vals, ret_t)
            loss = policy_loss + 0.5 * value_loss - entropy_coeff * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        episode_count += batch_size
        avg_reward = sum(batch_rewards) / len(batch_rewards)
        metrics = {"episode": episode_count, "avg_reward": avg_reward, "entropy": entropy.item()}
        history.append(metrics)

        if episode_count % print_every == 0:
            print(f"  Episode {episode_count:4d} | Avg Reward: {avg_reward:7.1f} | "
                  f"Entropy: {entropy.item():.3f}")

    return history


def evaluate_generalization(wm: TokenGraphWorldModel, an: ActionNetwork,
                            use_compact: bool = True,
                            num_problems: int = 200) -> dict:
    """
    Test whether the AN generalizes or just memorizes.

    Creates a controlled test set with problems the AN hasn't seen during
    training, using operand ranges that were in the WM's pre-teaching but
    not in the AN's training environment.

    Returns metrics broken down by category.
    """
    results = {}

    # Category 1: In-distribution (should do well if learning at all)
    # Same range as training: operands 0-10
    in_dist_correct = 0
    in_dist_total = 0
    for _ in range(num_problems):
        a = random.randint(0, 10)
        b = random.randint(0, 10)
        answer = a + b
        # Generate distractors
        options = [answer]
        while len(options) < 5:
            d = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            if d not in options:
                options.append(d)
        random.shuffle(options)
        correct_idx = options.index(answer)

        tokens = [str(a), "+", str(b), "=", "?"]
        wm.reset_memory()
        wm.observe_tokens(tokens, read_only=True)

        if use_compact:
            option_tokens = [[str(o)] for o in options]
            context = tokens[:3]
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
        else:
            state = wm.get_state_tensor()

        action = an.select_action(state, epsilon=0.0)
        if action == correct_idx:
            in_dist_correct += 1
        in_dist_total += 1

    results["in_distribution"] = in_dist_correct / in_dist_total

    # Category 2: Out-of-distribution operands (WM knows these from
    # pre-teaching, but AN never trained on them)
    # Operands 15-30, which are in expanded WM but not training env (0-10)
    ood_correct = 0
    ood_total = 0
    for _ in range(num_problems):
        a = random.randint(15, 30)
        b = random.randint(15, 30)
        answer = a + b
        options = [answer]
        while len(options) < 5:
            d = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            if d not in options:
                options.append(d)
        random.shuffle(options)
        correct_idx = options.index(answer)

        tokens = [str(a), "+", str(b), "=", "?"]
        wm.reset_memory()
        wm.observe_tokens(tokens, read_only=True)

        if use_compact:
            option_tokens = [[str(o)] for o in options]
            context = tokens[:3]
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
        else:
            state = wm.get_state_tensor()

        action = an.select_action(state, epsilon=0.0)
        if action == correct_idx:
            ood_correct += 1
        ood_total += 1

    results["out_of_distribution"] = ood_correct / ood_total

    # Category 3: Novel compositions — operands the WM has seen
    # individually but maybe not in this specific combination
    # Use uncommon pairs like 17+19
    novel_correct = 0
    novel_total = 0
    for _ in range(num_problems):
        a = random.choice([13, 17, 19, 23, 29])
        b = random.choice([11, 14, 16, 18, 22])
        answer = a + b
        options = [answer]
        while len(options) < 5:
            d = answer + random.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            if d not in options:
                options.append(d)
        random.shuffle(options)
        correct_idx = options.index(answer)

        tokens = [str(a), "+", str(b), "=", "?"]
        wm.reset_memory()
        wm.observe_tokens(tokens, read_only=True)

        if use_compact:
            option_tokens = [[str(o)] for o in options]
            context = tokens[:3]
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
        else:
            state = wm.get_state_tensor()

        action = an.select_action(state, epsilon=0.0)
        if action == correct_idx:
            novel_correct += 1
        novel_total += 1

    results["novel_compositions"] = novel_correct / novel_total

    return results


def run_protocol(args):
    """Execute the full 5-step experimental protocol."""
    print("=" * 70)
    print("  TOKEN GRAPH (v2) — EXPERIMENTAL PROTOCOL")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = TokenMathEnv(difficulty=args.difficulty)

    # ── Step 1: Pre-teach World Model ──
    wm = TokenGraphWorldModel(
        node_dim=32,
        max_window_nodes=args.window_nodes,
        context_window=5,
        hops=args.hops,
    )

    if args.teaching_tier:
        print(f"\n  Step 1: Pre-teaching with '{args.teaching_tier}' starter library...")
        pre_teach_data = starter_library(args.teaching_tier, domain="math")
    else:
        print(f"\n  Step 1: Pre-teaching world model with {args.pre_teach} random examples...")
        pre_teach_data = generate_arithmetic_examples(
            args.pre_teach,
            max_val=args.max_val,
            ops=[0, 1] if args.difficulty <= 2 else [0, 1, 2],
        )
    wm.pre_teach(pre_teach_data, verbose=True)

    diag = wm.get_diagnostics()
    print(f"  Graph: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"  Avg frequency: {diag['avg_frequency']:.1f}, Avg stability: {diag['avg_stability']:.3f}")

    # ── Step 2: Train Action Net ──
    print(f"\n  Step 2: Training action net for {args.train} episodes...")
    use_compact = not args.full_tensor
    if use_compact:
        input_size = wm.compact_output_size(num_options=5)
        print(f"  Using compact state tensor ({input_size} dims)")
    else:
        input_size = wm.output_size()
        print(f"  Using full state tensor ({input_size} dims)")

    component_splits = wm.compact_component_splits() if use_compact else None
    if args.transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=component_splits)
    else:
        an = ActionNetwork(
            input_size=input_size,
            num_actions=env.num_actions(),
            hidden_size=128,
            component_splits=component_splits,
        )
    train_history = train_action_net(wm, an, env, num_episodes=args.train,
                                     use_compact=use_compact)

    # ── Step 3: Evaluate (baseline) ──
    print(f"\n  Step 3: Evaluating baseline accuracy ({args.eval} episodes)...")
    baseline = evaluate(wm, an, env, num_episodes=args.eval, use_compact=use_compact)
    print(f"  BASELINE: {baseline['accuracy']:.1%} accuracy "
          f"({baseline['total_correct']}/{baseline['total_problems']} correct)")

    # Save state for comparison
    wm_state_before = wm.state_dict()
    an_state = {k: v.clone() for k, v in an.state_dict().items()}

    # ── Step 4: Expand World Model ──
    print(f"\n  Step 4: Expanding world model with {args.expand} MORE examples...")
    expand_data = generate_arithmetic_examples(
        args.expand,
        max_val=args.max_val * 2,  # wider range than pre-teaching
        ops=[0, 1] if args.difficulty <= 2 else [0, 1, 2],
    )
    wm.pre_teach(expand_data, verbose=True)

    diag_after = wm.get_diagnostics()
    print(f"  Graph grew: {diag['total_nodes']} → {diag_after['total_nodes']} nodes, "
          f"{diag['total_edges']} → {diag_after['total_edges']} edges")

    # Reload action net weights (ensure we're testing the SAME action net)
    an.load_state_dict(an_state)

    # ── Step 5: Re-evaluate (the key experiment) ──
    print(f"\n  Step 5: Re-evaluating with expanded world model ({args.eval} episodes)...")
    expanded = evaluate(wm, an, env, num_episodes=args.eval, use_compact=use_compact)
    print(f"  EXPANDED: {expanded['accuracy']:.1%} accuracy "
          f"({expanded['total_correct']}/{expanded['total_problems']} correct)")

    # ── Results ──
    delta = expanded["accuracy"] - baseline["accuracy"]
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Baseline accuracy:  {baseline['accuracy']:.1%}")
    print(f"  Expanded accuracy:  {expanded['accuracy']:.1%}")
    print(f"  Delta:              {delta:+.1%}")
    print()

    if delta > 0.02:
        print("  POSITIVE — Expanded world model improved action net performance!")
        print("  The architecture shows signs of working as intended.")
    elif delta > -0.02:
        print("  NEUTRAL — No significant change. More training or data may be needed.")
    else:
        print("  NEGATIVE — Expanded world model hurt performance.")
        print("  The action net may be sensitive to graph structure changes.")

    print("=" * 70)

    # ── Step 6: Generalization test ──
    print(f"\n  Step 6: Generalization testing...")
    gen_results = evaluate_generalization(wm, an, use_compact=use_compact)
    print(f"  {'Category':<25} {'Accuracy':>10}")
    print(f"  {'─' * 37}")
    print(f"  {'In-distribution (0-10)':<25} {gen_results['in_distribution']:>9.1%}")
    print(f"  {'Out-of-dist (15-30)':<25} {gen_results['out_of_distribution']:>9.1%}")
    print(f"  {'Novel compositions':<25} {gen_results['novel_compositions']:>9.1%}")

    is_generalizing = gen_results["out_of_distribution"] > 0.25
    is_memorizing = (gen_results["in_distribution"] > 0.4 and
                     gen_results["out_of_distribution"] < 0.22)
    if is_memorizing:
        print("\n  WARNING: Likely memorizing — high in-dist but random out-of-dist")
    elif is_generalizing:
        print("\n  GOOD: Shows generalization to unseen operand ranges")
    else:
        print("\n  INCONCLUSIVE: Need more training or data")

    # ── Optional Step 7: Interleaved training ──
    if args.interleaved > 0:
        print(f"\n  Step 7: Interleaved training ({args.interleaved} rounds)...")
        an.load_state_dict(an_state)  # reset to post-step-2 state

        for round_i in range(args.interleaved):
            # Small WM expansion
            extra = generate_arithmetic_examples(
                args.expand // args.interleaved,
                max_val=args.max_val * 2,
                ops=[0, 1] if args.difficulty <= 2 else [0, 1, 2],
            )
            wm.pre_teach(extra, verbose=False)

            # Small AN training
            train_action_net(wm, an, env, num_episodes=args.train // args.interleaved,
                             print_every=1000, use_compact=use_compact)

            acc = evaluate(wm, an, env, num_episodes=args.eval // 2, use_compact=use_compact)
            print(f"  Round {round_i + 1}: {acc['accuracy']:.1%} accuracy | "
                  f"Graph: {wm.get_diagnostics()['total_nodes']} nodes")

        final = evaluate(wm, an, env, num_episodes=args.eval, use_compact=use_compact)
        print(f"\n  INTERLEAVED FINAL: {final['accuracy']:.1%} accuracy")
        print(f"  vs Baseline: {final['accuracy'] - baseline['accuracy']:+.1%}")

        # Re-test generalization after interleaved training
        gen_after = evaluate_generalization(wm, an, use_compact=use_compact)
        print(f"\n  Generalization after interleaved training:")
        print(f"  {'Category':<25} {'Before':>10} {'After':>10} {'Delta':>10}")
        print(f"  {'─' * 57}")
        for cat in ["in_distribution", "out_of_distribution", "novel_compositions"]:
            labels = {"in_distribution": "In-dist (0-10)",
                      "out_of_distribution": "Out-of-dist (15-30)",
                      "novel_compositions": "Novel compositions"}
            before = gen_results[cat]
            after = gen_after[cat]
            print(f"  {labels[cat]:<25} {before:>9.1%} {after:>9.1%} {after - before:>+9.1%}")

    # Save checkpoint
    if args.save:
        os.makedirs("checkpoints", exist_ok=True)
        save_path = "checkpoints/v2_protocol_result.pt"
        torch.save({
            "world_model": wm.state_dict(),
            "action_net": an.state_dict(),
            "baseline_accuracy": baseline["accuracy"],
            "expanded_accuracy": expanded["accuracy"],
            "args": vars(args),
        }, save_path)
        print(f"\n  Saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v2 Token Graph Experimental Protocol")
    parser.add_argument("--pre_teach", type=int, default=2000, help="Pre-teaching examples")
    parser.add_argument("--train", type=int, default=200, help="Action net training episodes")
    parser.add_argument("--expand", type=int, default=5000, help="Expansion examples")
    parser.add_argument("--eval", type=int, default=20, help="Eval episodes per measurement")
    parser.add_argument("--difficulty", type=int, default=1, help="Math difficulty 1-3")
    parser.add_argument("--max_val", type=int, default=20, help="Max operand value for pre-teaching")
    parser.add_argument("--window_nodes", type=int, default=64, help="Max nodes in output window")
    parser.add_argument("--hops", type=int, default=2, help="Activation spread hops")
    parser.add_argument("--interleaved", type=int, default=0, help="Interleaved training rounds (0=skip)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--teaching_tier", type=str, default=None,
                        choices=["minimal", "standard", "comprehensive"],
                        help="Use starter library instead of random examples")
    parser.add_argument("--full_tensor", action="store_true", help="Use full state tensor instead of compact")
    parser.add_argument("--save", action="store_true", help="Save checkpoint after protocol")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_protocol(args)
