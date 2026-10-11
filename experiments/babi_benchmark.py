"""
bAbI Benchmark — Labyrinth vs published baselines on Facebook's 20 QA tasks.

Protocol:
  1. Parse bAbI training stories into WM teaching sequences
  2. Pre-teach the WM with story statements
  3. Train the AN via PPO on the task
  4. Evaluate on the test split
  5. Compare against published baselines (MemN2N, etc.)

Usage:
    python3 -m experiments.babi_benchmark --tasks 1
    python3 -m experiments.babi_benchmark --tasks 1,2,3
    python3 -m experiments.babi_benchmark --tasks all
"""

import argparse
import random
import sys
import os
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.babi import (
    BabiEnv, parse_babi_file, generate_teaching_sequences, _task_file, TASK_NAMES,
)


# Published baselines (test accuracy, from original bAbI paper + MemN2N)
# Source: Weston et al. 2015, Sukhbaatar et al. 2015
BASELINES = {
    1: {"LSTM": 50, "MemN2N": 100, "random": 20},
    2: {"LSTM": 20, "MemN2N": 83, "random": 20},
    3: {"LSTM": 20, "MemN2N": 73, "random": 20},
    4: {"LSTM": 61, "MemN2N": 61, "random": 20},
    5: {"LSTM": 70, "MemN2N": 86, "random": 20},
    6: {"LSTM": 48, "MemN2N": 92, "random": 50},
    7: {"LSTM": 49, "MemN2N": 86, "random": 20},
    8: {"LSTM": 45, "MemN2N": 91, "random": 20},
    9: {"LSTM": 64, "MemN2N": 86, "random": 50},
    10: {"LSTM": 44, "MemN2N": 84, "random": 50},
    11: {"LSTM": 72, "MemN2N": 99, "random": 20},
    12: {"LSTM": 74, "MemN2N": 100, "random": 20},
    13: {"LSTM": 94, "MemN2N": 100, "random": 20},
    14: {"LSTM": 27, "MemN2N": 99, "random": 20},
    15: {"LSTM": 21, "MemN2N": 100, "random": 20},
    16: {"LSTM": 23, "MemN2N": 51, "random": 20},
    17: {"LSTM": 51, "MemN2N": 65, "random": 20},
    18: {"LSTM": 52, "MemN2N": 87, "random": 20},
    19: {"LSTM": 8, "MemN2N": 10, "random": 20},
    20: {"LSTM": 91, "MemN2N": 100, "random": 20},
}


def ppo_train(wm, an, env, episodes: int):
    """PPO training loop for bAbI."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for _ in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False

            while not done:
                # Observe story statements in WM
                for stmt in env.get_statement_tokens():
                    wm.observe_sequence(stmt)

                # Observe question
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)

                # Get state
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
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


def evaluate(wm, an, env, episodes: int = 10) -> float:
    """Evaluate accuracy on bAbI task."""
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
            for stmt in env.get_statement_tokens():
                wm.observe_sequence(stmt)
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            state = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
            total += 1
            if info.get("correct"):
                correct += 1
    return correct / max(total, 1)


def run_task(task_id: int, train_eps: int, eval_eps: int,
             seed: int, verbose: bool = True) -> dict:
    """Run full protocol on a single bAbI task."""
    random.seed(seed)
    torch.manual_seed(seed)

    # Parse training data for WM teaching
    train_path = _task_file(task_id, "train")
    train_stories = parse_babi_file(train_path)
    teaching_seqs = generate_teaching_sequences(train_stories)

    # Initialize WM and pre-teach with bAbI vocabulary
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(teaching_seqs, verbose=False)
    diag = wm.get_diagnostics()

    if verbose:
        print(f"    WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges "
              f"from {len(teaching_seqs)} teaching sequences")

    # Create AN
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)

    # Train on bAbI task
    train_env = BabiEnv(task_id=task_id, split="train", max_rounds=50)
    ppo_train(wm, an, train_env, train_eps)

    # Evaluate on train split
    train_acc = evaluate(wm, an, train_env, eval_eps)

    # Evaluate on test split
    test_env = BabiEnv(task_id=task_id, split="test", max_rounds=50)
    test_acc = evaluate(wm, an, test_env, eval_eps)

    return {
        "task_id": task_id,
        "task_name": TASK_NAMES[task_id],
        "train_acc": train_acc,
        "test_acc": test_acc,
        "wm_nodes": diag["total_nodes"],
        "wm_edges": diag["total_edges"],
        "teaching_seqs": len(teaching_seqs),
        "train_stories": len(train_stories),
    }


def main(args):
    print("=" * 70)
    print("  bAbI BENCHMARK — Labyrinth vs Published Baselines")
    print("=" * 70)

    # Parse task list
    if args.tasks == "all":
        task_ids = list(range(1, 21))
    else:
        task_ids = [int(t) for t in args.tasks.split(",")]

    results = []
    for task_id in task_ids:
        name = TASK_NAMES.get(task_id, "unknown")
        print(f"\n  Task {task_id}: {name}")
        print(f"  {'─' * 60}")

        result = run_task(task_id, args.train, args.eval, args.seed)
        results.append(result)

        baselines = BASELINES.get(task_id, {})
        print(f"    Train accuracy: {result['train_acc']:.1%}")
        print(f"    Test accuracy:  {result['test_acc']:.1%}")
        print(f"    vs LSTM:        {baselines.get('LSTM', '?')}%")
        print(f"    vs MemN2N:      {baselines.get('MemN2N', '?')}%")
        print(f"    vs random:      {baselines.get('random', 20)}%")

    # Summary
    if len(results) > 1:
        print(f"\n{'=' * 70}")
        print(f"  SUMMARY")
        print(f"{'=' * 70}")
        print(f"\n  {'Task':<35} {'Test':>6} {'LSTM':>6} {'MemN2N':>7} {'Beat LSTM':>10}")
        print(f"  {'─' * 66}")

        beat_lstm = 0
        beat_memnn = 0
        for r in results:
            tid = r["task_id"]
            bl = BASELINES.get(tid, {})
            lstm = bl.get("LSTM", 0)
            memnn = bl.get("MemN2N", 0)
            test_pct = r["test_acc"] * 100

            beats_lstm = "YES" if test_pct > lstm else "no"
            if test_pct > lstm:
                beat_lstm += 1
            if test_pct > memnn:
                beat_memnn += 1

            print(f"  {r['task_name']:<35} {test_pct:>5.1f}% {lstm:>5}% {memnn:>6}% {beats_lstm:>10}")

        avg_test = sum(r["test_acc"] for r in results) / len(results) * 100
        avg_lstm = sum(BASELINES.get(r["task_id"], {}).get("LSTM", 0) for r in results) / len(results)
        avg_memnn = sum(BASELINES.get(r["task_id"], {}).get("MemN2N", 0) for r in results) / len(results)

        print(f"  {'─' * 66}")
        print(f"  {'AVERAGE':<35} {avg_test:>5.1f}% {avg_lstm:>5.0f}% {avg_memnn:>6.0f}%")
        print(f"\n  Beat LSTM on {beat_lstm}/{len(results)} tasks")
        print(f"  Beat MemN2N on {beat_memnn}/{len(results)} tasks")

    print(f"\n{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="bAbI Benchmark")
    parser.add_argument("--tasks", type=str, default="1",
                        help="Task IDs: '1', '1,2,3', or 'all'")
    parser.add_argument("--train", type=int, default=200,
                        help="Training episodes per task")
    parser.add_argument("--eval", type=int, default=10,
                        help="Evaluation episodes per task")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
