"""
Model Report Card — evaluate and display current performance across all sims/levels.

Usage:
    python3 report_card.py                        # eval all architectures
    python3 report_card.py --arch v0_attention     # eval v0 only
    python3 report_card.py --arch v2_token         # eval v2 token graph
    python3 report_card.py --episodes 20           # more eval episodes
    python3 report_card.py --v2-train 500          # more v2 training budget
"""

import argparse
import os
import random
import torch
import torch.nn.functional as F
from collections import defaultdict

from src.world_model import WorldModel, GraphWorldModel
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork
from src.environments.racetrack import RacetrackEnv
from src.environments.dodge import DodgeEnv
from src.environments.math_game import MathGameEnv
from src.environments.token_math import TokenMathEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.facts_qa import FactsQAEnv
from src.data_generators import starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.wiki_crawler import load_wiki_library
from src.environments.token_math import generate_arithmetic_examples

# Try importing new envs (may not exist yet)
try:
    from src.environments.sequence_memory import SequenceMemoryEnv
except ImportError:
    SequenceMemoryEnv = None
try:
    from src.environments.navigation import NavigationEnv
except ImportError:
    NavigationEnv = None
try:
    from src.environments.pattern_match import PatternMatchEnv
except ImportError:
    PatternMatchEnv = None


SIMS = {}

# Always available
SIMS["racing"] = {
    "name": "Racing",
    "levels": {
        1: ("Oval", lambda: RacetrackEnv(level=1)),
        2: ("S-Curves", lambda: RacetrackEnv(level=2)),
        3: ("Technical", lambda: RacetrackEnv(level=3)),
        4: ("Mountain", lambda: RacetrackEnv(level=4)),
    },
    "key_metric": "checkpoints",
    "metric_label": "Checkpoints",
}

SIMS["dodge"] = {
    "name": "Dodge",
    "levels": {
        1: ("Easy", lambda: DodgeEnv(difficulty=1)),
        2: ("Medium", lambda: DodgeEnv(difficulty=2)),
        3: ("Hard", lambda: DodgeEnv(difficulty=3)),
    },
    "key_metric": "score",
    "metric_label": "Dodged",
}

SIMS["math"] = {
    "name": "Math",
    "levels": {
        1: ("Basic", lambda: MathGameEnv(difficulty=1)),
        2: ("Intermediate", lambda: MathGameEnv(difficulty=2)),
        3: ("Advanced", lambda: MathGameEnv(difficulty=3)),
    },
    "key_metric": "accuracy",
    "metric_label": "Accuracy",
}

if SequenceMemoryEnv:
    SIMS["sequence"] = {
        "name": "Sequence Memory",
        "levels": {
            1: ("Short", lambda: SequenceMemoryEnv(difficulty=1)),
            2: ("Medium", lambda: SequenceMemoryEnv(difficulty=2)),
            3: ("Long", lambda: SequenceMemoryEnv(difficulty=3)),
        },
        "key_metric": "accuracy",
        "metric_label": "Recall Acc",
    }

if NavigationEnv:
    SIMS["navigation"] = {
        "name": "Navigation",
        "levels": {
            1: ("Small 6x6", lambda: NavigationEnv(difficulty=1)),
            2: ("Medium 10x10", lambda: NavigationEnv(difficulty=2)),
            3: ("Large 15x15", lambda: NavigationEnv(difficulty=3)),
        },
        "key_metric": "score",
        "metric_label": "Goals Found",
    }

if PatternMatchEnv:
    SIMS["pattern"] = {
        "name": "Pattern Match",
        "levels": {
            1: ("Easy", lambda: PatternMatchEnv(difficulty=1)),
            2: ("Medium", lambda: PatternMatchEnv(difficulty=2)),
            3: ("Hard", lambda: PatternMatchEnv(difficulty=3)),
        },
        "key_metric": "accuracy",
        "metric_label": "Accuracy",
    }


def ckpt_path(sim_key: str, level: int, arch: str = "v0_attention") -> str:
    if arch == "v0_attention":
        return f"checkpoints/{sim_key}_level{level}.pt"
    return f"checkpoints/{sim_key}_level{level}_{arch}.pt"


def make_world_model(arch: str, obs_dim: int):
    if arch == "v1_graph":
        return GraphWorldModel(num_nodes=32, node_dim=32, obs_dim=obs_dim)
    return WorldModel(num_concept_slots=16, concept_dim=32, memory_len=8, obs_dim=obs_dim)


def evaluate(sim_key: str, level: int, num_episodes: int = 10, arch: str = "v0_attention") -> dict:
    """Run eval episodes and return aggregated metrics."""
    sim = SIMS[sim_key]
    level_name, make_env = sim["levels"][level]
    env = make_env()

    wm = make_world_model(arch, env.obs_size())
    an = ActionNetwork(
        input_size=wm.output_size(),
        num_actions=env.num_actions(), hidden_size=128,
    )

    path = ckpt_path(sim_key, level, arch)
    trained_eps = 0
    if os.path.exists(path):
        try:
            ckpt = torch.load(path, weights_only=False, map_location="cpu")
            wm.load_state_dict(ckpt["world_model"])
            an.load_state_dict(ckpt["action_net"])
            trained_eps = ckpt.get("episode", 0)
        except Exception as e:
            print(f"  Warning: could not load {path}: {e}")
            return {"trained_episodes": 0, "status": "INCOMPATIBLE"}

    if trained_eps == 0:
        return {"trained_episodes": 0, "status": "UNTRAINED"}

    # Run eval episodes
    rewards = []
    steps_list = []
    key_metrics = []

    for _ in range(num_episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        ep_reward = 0
        ep_steps = 0
        info = {}

        while not done:
            wm.observe(obs)
            state = wm.get_state_tensor()
            action = an.select_action(state, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_steps += 1

        rewards.append(ep_reward)
        steps_list.append(ep_steps)
        km = sim["key_metric"]
        if km in info:
            key_metrics.append(info[km])

    # World model diagnostics
    diag = wm.get_diagnostics()

    avg_reward = sum(rewards) / len(rewards)
    best_reward = max(rewards)
    avg_steps = sum(steps_list) / len(steps_list)
    avg_key = sum(key_metrics) / len(key_metrics) if key_metrics else 0

    # Grade based on performance
    grade = grade_performance(sim_key, level, avg_reward, avg_key)

    return {
        "trained_episodes": trained_eps,
        "status": "TRAINED",
        "avg_reward": avg_reward,
        "best_reward": best_reward,
        "avg_steps": avg_steps,
        "key_metric_avg": avg_key,
        "grade": grade,
        "concept_norm": diag["concept_norm_mean"],
        "relation_density": diag["relation_density"],
        "concept_similarity": diag.get("concept_similarity", -1),
    }


def grade_performance(sim_key: str, level: int, avg_reward: float, key_metric: float) -> str:
    """Assign a letter grade based on domain-specific thresholds."""
    if sim_key == "racing":
        if avg_reward > 200:
            return "A"
        elif avg_reward > 100:
            return "B"
        elif avg_reward > 40:
            return "C"
        elif avg_reward > 10:
            return "D"
        return "F"
    elif sim_key == "dodge":
        if avg_reward > 150:
            return "A"
        elif avg_reward > 80:
            return "B"
        elif avg_reward > 40:
            return "C"
        elif avg_reward > 15:
            return "D"
        return "F"
    elif sim_key == "math":
        acc = key_metric
        if acc > 0.8:
            return "A"
        elif acc > 0.6:
            return "B"
        elif acc > 0.4:
            return "C"
        elif acc > 0.25:
            return "D"
        return "F"
    elif sim_key == "sequence":
        acc = key_metric
        if acc > 0.8:
            return "A"
        elif acc > 0.6:
            return "B"
        elif acc > 0.4:
            return "C"
        elif acc > 0.25:
            return "D"
        return "F"
    elif sim_key == "navigation":
        if key_metric > 0.8:
            return "A"
        elif key_metric > 0.5:
            return "B"
        elif key_metric > 0.2:
            return "C"
        elif key_metric > 0:
            return "D"
        return "F"
    elif sim_key == "pattern":
        acc = key_metric
        if acc > 0.8:
            return "A"
        elif acc > 0.6:
            return "B"
        elif acc > 0.4:
            return "C"
        elif acc > 0.25:
            return "D"
        return "F"
    return "?"


def print_report(results: dict, eval_episodes: int, arch: str = ""):
    """Print a formatted report card."""
    print()
    print("=" * 78)
    print("  CONTINUAL LEARNER — MODEL REPORT CARD")
    if arch:
        print(f"  Architecture: {arch}")
    print("=" * 78)
    print()

    # Count grades
    all_grades = []
    for sim_key in SIMS:
        for level in SIMS[sim_key]["levels"]:
            r = results.get((sim_key, level), {})
            if r.get("grade"):
                all_grades.append(r["grade"])

    grade_counts = {g: all_grades.count(g) for g in "ABCDF"}
    trained_count = sum(1 for g in all_grades if g)
    total_count = sum(len(s["levels"]) for s in SIMS.values())

    print(f"  Evaluated: {trained_count}/{total_count} configurations trained")
    print(f"  Eval episodes per config: {eval_episodes}")
    if all_grades:
        grade_summary = " | ".join(f"{g}:{c}" for g, c in grade_counts.items() if c > 0)
        print(f"  Grade distribution: {grade_summary}")
    print()

    for sim_key, sim in SIMS.items():
        color_start = ""
        print(f"  {'─' * 74}")
        print(f"  {sim['name'].upper()}")
        print(f"  {'─' * 74}")
        print(f"  {'Level':<20} {'Trained':>8} {'Reward':>10} {'Best':>10} "
              f"{'Steps':>7} {sim['metric_label']:>10} {'Grade':>6}")
        print(f"  {'─' * 74}")

        for level, (level_name, _) in sim["levels"].items():
            r = results.get((sim_key, level), {})
            status = r.get("status", "NO CKPT")

            if status == "UNTRAINED":
                print(f"  L{level} {level_name:<17} {'—':>8} {'—':>10} {'—':>10} "
                      f"{'—':>7} {'—':>10} {'—':>6}")
            elif status == "INCOMPATIBLE":
                print(f"  L{level} {level_name:<17} {'INCOMPAT':>8} {'—':>10} {'—':>10} "
                      f"{'—':>7} {'—':>10} {'—':>6}")
            elif status == "TRAINED":
                km = r["key_metric_avg"]
                km_str = f"{km:.0%}" if sim["key_metric"] == "accuracy" else f"{km:.1f}"
                grade = r["grade"]
                print(f"  L{level} {level_name:<17} {r['trained_episodes']:>7}ep "
                      f"{r['avg_reward']:>10.1f} {r['best_reward']:>10.1f} "
                      f"{r['avg_steps']:>7.0f} {km_str:>10} {grade:>6}")
            else:
                print(f"  L{level} {level_name:<17} {'—':>8} {'—':>10} {'—':>10} "
                      f"{'—':>7} {'—':>10} {'—':>6}")
        print()

    # World model diagnostics for trained models
    trained_results = [(k, r) for k, r in results.items() if r.get("status") == "TRAINED"]
    if trained_results:
        print(f"  {'─' * 74}")
        print("  WORLD MODEL DIAGNOSTICS")
        print(f"  {'─' * 74}")
        print(f"  {'Config':<25} {'Concept Norm':>14} {'Relation Density':>18} {'Concept Sim':>14}")
        print(f"  {'─' * 74}")
        for (sk, lv), r in trained_results:
            name = f"{SIMS[sk]['name']} L{lv}"
            sim_str = f"{r['concept_similarity']:.3f}" if r['concept_similarity'] >= 0 else "n/a"
            print(f"  {name:<25} {r['concept_norm']:>14.3f} {r['relation_density']:>18.3f} "
                  f"{sim_str:>14}")
        print()

    print("=" * 78)
    print("  Grading: A=excellent B=good C=learning D=minimal F=no progress")
    print("  Run with --episodes N for more accurate eval (default 10)")
    print("=" * 78)
    print()


# ── v2 Token Graph evaluation ──

def _v2_train_phase(wm, an, env, optimizer, num_episodes, batch_size=5):
    """Run one phase of PPO training. Used by v2_train_and_eval."""
    updates = num_episodes // batch_size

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


def v2_train_and_eval(wm, env, train_episodes=500, eval_episodes=10,
                      interleaved_data=None, interleaved_rounds=5):
    """Train AN on env using v2 WM with interleaved training, return accuracy.

    Interleaved training alternates discrete WM expansion and AN training
    rounds, matching the experimental protocol structure.
    """
    input_size = wm.compact_output_size(num_options=5)
    component_splits = wm.compact_component_splits()
    an = ActionNetwork(input_size=input_size, num_actions=env.num_actions(),
                       hidden_size=128, component_splits=component_splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    if interleaved_data and interleaved_rounds > 0:
        eps_per_round = train_episodes // interleaved_rounds
        chunk_size = len(interleaved_data) // interleaved_rounds

        for round_i in range(interleaved_rounds):
            # Expand WM first (except round 0 — already pre-taught)
            if round_i > 0:
                start = (round_i - 1) * chunk_size
                chunk = interleaved_data[start:start + chunk_size]
                if chunk:
                    wm.pre_teach(chunk, verbose=False)

            # Train AN
            _v2_train_phase(wm, an, env, optimizer, eps_per_round)

        # Final WM expansion
        start = (interleaved_rounds - 1) * chunk_size
        chunk = interleaved_data[start:start + chunk_size]
        if chunk:
            wm.pre_teach(chunk, verbose=False)
    else:
        _v2_train_phase(wm, an, env, optimizer, train_episodes)

    # Evaluate
    total_correct = 0
    total_problems = 0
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

    return total_correct / max(total_problems, 1)


def run_v2_report(train_episodes=500, eval_episodes=10):
    """Run full v2 token graph report card across all token-native domains."""
    results = {}

    # ── Math ──
    for diff, name in [(1, "Addition"), (2, "Add+Sub")]:
        print(f"  [v2] Training Math {name} (diff {diff})...")
        wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        data = starter_library("standard", domain="math")
        ops = [0] if diff <= 1 else [0, 1]
        expand = generate_arithmetic_examples(5000, max_val=40, ops=ops)
        wm.pre_teach(data, verbose=False)
        diag = wm.get_diagnostics()
        env = TokenMathEnv(difficulty=diff)
        math_eps = max(train_episodes, 2000)  # math needs more training budget
        acc = v2_train_and_eval(wm, env, math_eps, eval_episodes,
                                interleaved_data=expand)
        results[("math", diff)] = {
            "name": f"Math {name}",
            "accuracy": acc,
            "grade": grade_accuracy(acc),
            "nodes": diag["total_nodes"],
            "edges": diag["total_edges"],
        }
        print(f"      {acc:.1%} ({results[('math', diff)]['grade']})")

    # ── Facts ──
    print(f"  [v2] Training Facts QA...")
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = facts_starter_library("standard")
    expand = facts_starter_library("comprehensive")
    wm.pre_teach(data, verbose=False)
    diag = wm.get_diagnostics()
    env = FactsQAEnv(difficulty=1)
    acc = v2_train_and_eval(wm, env, train_episodes, eval_episodes,
                            interleaved_data=expand)
    results[("facts", 1)] = {
        "name": "Facts QA",
        "accuracy": acc,
        "grade": grade_accuracy(acc),
        "nodes": diag["total_nodes"],
        "edges": diag["total_edges"],
    }
    print(f"      {acc:.1%} ({results[('facts', 1)]['grade']})")

    # ── Text (corpus mode with wiki) ──
    wiki_data = load_wiki_library("seed_48")
    if wiki_data:
        print(f"  [v2] Training Text Prediction (wiki corpus)...")
        wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
        wm.pre_teach(wiki_data, verbose=False)
        diag = wm.get_diagnostics()
        env = TextPredictionEnv(corpus=wiki_data)
        acc = v2_train_and_eval(wm, env, train_episodes, eval_episodes,
                                interleaved_data=wiki_data[:500])
        results[("text", 1)] = {
            "name": "Text Prediction (Wiki)",
            "accuracy": acc,
            "grade": grade_accuracy(acc),
            "nodes": diag["total_nodes"],
            "edges": diag["total_edges"],
        }
        print(f"      {acc:.1%} ({results[('text', 1)]['grade']})")
    else:
        print("  [v2] Skipping Text (no wiki data cached)")

    return results


def grade_accuracy(acc: float) -> str:
    if acc > 0.8:
        return "A"
    elif acc > 0.6:
        return "B"
    elif acc > 0.4:
        return "C"
    elif acc > 0.25:
        return "D"
    return "F"


def print_v2_report(results: dict, train_episodes: int, eval_episodes: int):
    """Print v2 token graph report card."""
    print()
    print("=" * 70)
    print("  v2 TOKEN GRAPH — REPORT CARD")
    print(f"  Train: {train_episodes} eps (interleaved)  |  Eval: {eval_episodes} eps")
    print("=" * 70)
    print(f"  {'Domain':<30} {'Accuracy':>10} {'Grade':>7} "
          f"{'Nodes':>7} {'Edges':>8}")
    print(f"  {'─' * 66}")

    for key in sorted(results.keys()):
        r = results[key]
        print(f"  {r['name']:<30} {r['accuracy']:>9.1%} {r['grade']:>7} "
              f"{r['nodes']:>7} {r['edges']:>8}")

    print(f"  {'─' * 66}")

    accs = [r["accuracy"] for r in results.values()]
    if accs:
        avg = sum(accs) / len(accs)
        print(f"  {'Average':<30} {avg:>9.1%} {grade_accuracy(avg):>7}")

    print("=" * 70)
    print("  Grading: A>80% B>60% C>40% D>25% F<25%")
    print("=" * 70)
    print()


def main():
    parser = argparse.ArgumentParser(description="Model Report Card")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Eval episodes per config")
    parser.add_argument("--arch", type=str, default="all",
                        choices=["v0_attention", "v1_graph", "v2_token", "all"],
                        help="Which architecture to evaluate")
    parser.add_argument("--v2-train", type=int, default=1000,
                        help="Training episodes for v2 (trains from scratch)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.arch in ("v0_attention", "v1_graph"):
        archs = [args.arch]
    elif args.arch == "v2_token":
        archs = []
    else:
        archs = ["v0_attention", "v1_graph"]

    # v0/v1 checkpoint-based eval
    for arch in archs:
        results = {}
        for sim_key, sim in SIMS.items():
            for level in sim["levels"]:
                level_name = sim["levels"][level][0]
                path = ckpt_path(sim_key, level, arch)
                tag = f"{sim['name']} L{level} ({level_name})"
                if os.path.exists(path):
                    print(f"  [{arch}] Evaluating {tag}...")
                    results[(sim_key, level)] = evaluate(
                        sim_key, level, args.episodes, arch)
                else:
                    results[(sim_key, level)] = {"status": "NO CKPT"}

        print_report(results, args.episodes, arch)

    # v2 train-and-eval
    if args.arch in ("v2_token", "all"):
        v2_results = run_v2_report(args.v2_train, args.episodes)
        print_v2_report(v2_results, args.v2_train, args.episodes)


if __name__ == "__main__":
    main()
