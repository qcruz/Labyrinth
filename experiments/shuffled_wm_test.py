"""
Shuffled WM Test — Does the AN read structure or memorize positions?

Applies controlled perturbations to a trained WM and measures accuracy
degradation. If the AN reads structural patterns (embeddings, relevance
scores), accuracy should degrade gracefully. If it memorizes node slot
positions, accuracy collapses to random (20%).

Perturbation levels:
  1. Shuffle node slot order in activated_ids (reorders which nodes fill
     which slots in the state tensor, but embeddings stay intact)
  2. Add Gaussian noise to node embeddings (corrupts learned structure)
  3. Zero out relevance scores (removes triangulation signal)
  4. Randomize embeddings entirely (destroys all learned structure)
  5. Combined: shuffle slots + embedding noise

Expected outcomes:
  - If AN uses triangulation (relevance scores): zeroing relevance → collapse
  - If AN uses embedding structure: noise/randomize → gradual/sharp drop
  - If AN memorizes slot positions: shuffling slots → collapse
  - Healthy architecture: graceful degradation, not cliff-edge collapse

Usage:
    python3 -m experiments.shuffled_wm_test
    python3 -m experiments.shuffled_wm_test --train 500 --seed 42
"""

import argparse
import copy
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork, TransformerActionNetwork
from src.environments.token_math import TokenMathEnv, generate_arithmetic_examples
from src.data_generators import starter_library


def evaluate(wm: TokenGraphWorldModel, an: ActionNetwork, env: TokenMathEnv,
             num_episodes: int = 10) -> float:
    """Run eval episodes, return accuracy."""
    correct = 0
    total = 0

    for _ in range(num_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False

        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)

            option_tokens = env.get_option_tokens()
            context = env.get_context_tokens()
            state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)

            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct", False):
                correct += 1

    return correct / max(total, 1)


def train_an(wm: TokenGraphWorldModel, an: ActionNetwork, env: TokenMathEnv,
             num_episodes: int = 200, batch_size: int = 5, lr: float = 3e-4,
             entropy_coeff: float = 0.05) -> None:
    """Train AN with PPO (compact mode)."""
    optimizer = torch.optim.Adam(an.parameters(), lr=lr)
    gamma = 0.99
    gae_lambda = 0.95
    clip_epsilon = 0.2

    updates = num_episodes // batch_size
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
                state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)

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

        for _ in range(4):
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

        ep = (update_i + 1) * batch_size
        if ep % 100 == 0:
            print(f"    Episode {ep:4d} | Entropy: {entropy.item():.3f}")


# ── Perturbation functions ──

def perturb_shuffle_slots(wm: TokenGraphWorldModel) -> TokenGraphWorldModel:
    """Shuffle the order of activated node IDs (changes slot assignment)."""
    wm_copy = copy.deepcopy(wm)
    original_activate = wm_copy.activate.__func__

    def shuffled_activate(self, token_ids):
        original_activate(self, token_ids)
        random.shuffle(self._activated_ids)

    import types
    wm_copy.activate = types.MethodType(shuffled_activate, wm_copy)
    return wm_copy


def perturb_embedding_noise(wm: TokenGraphWorldModel,
                             noise_scale: float = 0.5) -> TokenGraphWorldModel:
    """Add Gaussian noise to all node embeddings."""
    wm_copy = copy.deepcopy(wm)
    for i in range(len(wm_copy._node_embedding)):
        noise = torch.randn_like(wm_copy._node_embedding[i]) * noise_scale
        wm_copy._node_embedding[i] = wm_copy._node_embedding[i] + noise
    return wm_copy


def perturb_zero_relevance(wm: TokenGraphWorldModel) -> TokenGraphWorldModel:
    """Zero out the triangulation signal by clearing the sequence index."""
    wm_copy = copy.deepcopy(wm)
    wm_copy._token_sequences.clear()
    wm_copy._token_pos_sequences.clear()
    return wm_copy


def perturb_random_embeddings(wm: TokenGraphWorldModel) -> TokenGraphWorldModel:
    """Replace all embeddings with random vectors (destroy learned structure)."""
    wm_copy = copy.deepcopy(wm)
    for i in range(len(wm_copy._node_embedding)):
        wm_copy._node_embedding[i] = torch.randn(wm_copy.node_dim) * 0.1
    return wm_copy


def perturb_shuffle_and_noise(wm: TokenGraphWorldModel,
                               noise_scale: float = 0.3) -> TokenGraphWorldModel:
    """Combined: shuffle slots + add embedding noise."""
    wm_copy = perturb_embedding_noise(wm, noise_scale)
    original_activate = wm_copy.activate.__func__

    def shuffled_activate(self, token_ids):
        original_activate(self, token_ids)
        random.shuffle(self._activated_ids)

    import types
    wm_copy.activate = types.MethodType(shuffled_activate, wm_copy)
    return wm_copy


def run_test(args):
    print("=" * 70)
    print("  SHUFFLED WM TEST — Structure vs Position Memorization")
    print("=" * 70)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = TokenMathEnv(difficulty=1)

    # ── Setup: Pre-teach WM + Train AN ──
    print(f"\n  Setup: Pre-teaching WM with standard library + "
          f"{args.expand} arithmetic examples...")

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64,
                               context_window=5, hops=2)

    pre_teach_data = starter_library("standard", domain="math")
    wm.pre_teach(pre_teach_data, verbose=False)

    expand_data = generate_arithmetic_examples(args.expand, max_val=40)
    wm.pre_teach(expand_data, verbose=False)

    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    input_size = wm.compact_output_size(num_options=5)
    component_splits = wm.compact_component_splits()
    if args.transformer:
        an = TransformerActionNetwork(
            input_size=input_size, num_actions=env.num_actions(),
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=component_splits)
    else:
        an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                           hidden_size=128, component_splits=component_splits)

    # Interleaved training for best baseline
    print(f"\n  Training AN ({args.train} episodes, {args.rounds} interleaved rounds)...")
    eps_per_round = args.train // args.rounds
    expand_per_round = args.expand // args.rounds

    for r in range(args.rounds):
        extra = generate_arithmetic_examples(expand_per_round, max_val=40)
        wm.pre_teach(extra, verbose=False)
        train_an(wm, an, env, num_episodes=eps_per_round)

        if (r + 1) % 2 == 0 or r == args.rounds - 1:
            acc = evaluate(wm, an, env, num_episodes=args.eval // 2)
            print(f"    Round {r + 1}/{args.rounds}: {acc:.1%}")

    # ── Baseline ──
    print(f"\n  Evaluating baseline ({args.eval} episodes)...")
    baseline = evaluate(wm, an, env, num_episodes=args.eval)
    print(f"  BASELINE: {baseline:.1%}")

    # Save AN weights (same AN used for all perturbations)
    an_state = {k: v.clone() for k, v in an.state_dict().items()}

    # ── Perturbation tests ──
    perturbations = [
        ("Shuffle slots", lambda: perturb_shuffle_slots(wm)),
        ("Embedding noise (0.3)", lambda: perturb_embedding_noise(wm, 0.3)),
        ("Embedding noise (1.0)", lambda: perturb_embedding_noise(wm, 1.0)),
        ("Zero relevance", lambda: perturb_zero_relevance(wm)),
        ("Random embeddings", lambda: perturb_random_embeddings(wm)),
        ("Shuffle + noise (0.3)", lambda: perturb_shuffle_and_noise(wm, 0.3)),
    ]

    print(f"\n  {'Perturbation':<28} {'Accuracy':>10} {'Delta':>10} {'Verdict':>15}")
    print(f"  {'─' * 65}")
    print(f"  {'Baseline (no perturbation)':<28} {baseline:>9.1%} {'+0.0%':>10} {'─':>15}")

    results = {"baseline": baseline}

    for name, perturb_fn in perturbations:
        an.load_state_dict(an_state)  # reset AN to same state each time

        # Run multiple seeds for stability
        accs = []
        for trial in range(args.trials):
            random.seed(args.seed + trial + 1)
            wm_perturbed = perturb_fn()
            acc = evaluate(wm_perturbed, an, env, num_episodes=args.eval)
            accs.append(acc)

        avg_acc = sum(accs) / len(accs)
        delta = avg_acc - baseline
        results[name] = avg_acc

        # Verdict
        if avg_acc < 0.25:
            verdict = "COLLAPSED"
        elif delta < -0.30:
            verdict = "SEVERE DROP"
        elif delta < -0.15:
            verdict = "MODERATE DROP"
        elif delta < -0.05:
            verdict = "MILD DROP"
        else:
            verdict = "RESILIENT"

        print(f"  {name:<28} {avg_acc:>9.1%} {delta:>+9.1%} {verdict:>15}")

    # ── Analysis ──
    print(f"\n{'=' * 70}")
    print("  ANALYSIS")
    print("=" * 70)

    relevance_drop = baseline - results["Zero relevance"]
    embed_drop = baseline - results["Embedding noise (1.0)"]
    slot_drop = baseline - results["Shuffle slots"]

    print(f"\n  Signal importance (larger = more dependent):")
    print(f"    Relevance scores:   {relevance_drop:+.1%} when zeroed")
    print(f"    Embedding structure: {embed_drop:+.1%} when noised (1.0)")
    print(f"    Slot positions:     {slot_drop:+.1%} when shuffled")

    if slot_drop > 0.30 and relevance_drop < 0.10:
        print(f"\n  DIAGNOSIS: AN is memorizing slot positions, not reading structure.")
        print(f"  The AN learned which slot index maps to the correct answer,")
        print(f"  rather than interpreting the WM's structural signals.")
    elif relevance_drop > 0.30:
        print(f"\n  DIAGNOSIS: AN primarily relies on triangulation (relevance scores).")
        print(f"  This is the intended behavior — the AN reads the WM's knowledge")
        print(f"  signal to identify the correct answer.")
    elif embed_drop > 0.30:
        print(f"\n  DIAGNOSIS: AN primarily relies on embedding structure.")
        print(f"  It reads the learned token representations, not just relevance.")
    else:
        print(f"\n  DIAGNOSIS: AN uses a mix of signals — no single dependency.")
        if baseline < 0.30:
            print(f"  (Low baseline — AN may not have learned enough to draw conclusions.)")

    # Graceful degradation check
    noise_03 = results["Embedding noise (0.3)"]
    noise_10 = results["Embedding noise (1.0)"]
    random_emb = results["Random embeddings"]

    if noise_03 > noise_10 > random_emb:
        print(f"\n  DEGRADATION: Graceful — accuracy drops proportionally to corruption.")
        print(f"    noise=0.3: {noise_03:.1%} → noise=1.0: {noise_10:.1%} → random: {random_emb:.1%}")
    elif noise_03 < 0.25 and baseline > 0.40:
        print(f"\n  DEGRADATION: Brittle — even small noise causes collapse.")
    else:
        print(f"\n  DEGRADATION: Mixed pattern — see individual results above.")

    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shuffled WM Test")
    parser.add_argument("--train", type=int, default=2000,
                        help="Total AN training episodes")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Interleaved training rounds")
    parser.add_argument("--expand", type=int, default=5000,
                        help="Total expansion examples")
    parser.add_argument("--eval", type=int, default=20,
                        help="Eval episodes per measurement")
    parser.add_argument("--trials", type=int, default=3,
                        help="Trials per perturbation (averaged)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--transformer", action="store_true", default=True,
                        help="Use TransformerActionNetwork (default: True)")
    parser.add_argument("--mlp", action="store_true",
                        help="Use MLP ActionNetwork instead of Transformer")
    args = parser.parse_args()
    if args.mlp:
        args.transformer = False
    run_test(args)
