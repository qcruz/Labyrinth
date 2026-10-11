"""
Interleaved Regression Investigation — P1 remaining work.

Tests whether interleaved WM expansion causes accuracy regression
on Sequence and TextGen. Compares MLP vs Transformer AN.

Previous results (from session log):
  - Sequence: 80.7% cold → 58.9% interleaved (MLP)
  - TextGen: 46.5% cold → 19.9% interleaved (MLP)
  - Session 13 noted: "Transformer eliminates regression" for Sequence

This test reproduces and verifies with the current codebase (7-channel state).

Usage:
    python3 -m experiments.interleaved_regression_test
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
from src.data_generators.text_generator import text_starter_library
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.text_generation import TextGenerationEnv
from src.environments.facts_qa import FactsQAEnv


def ppo_train(wm, an, env, episodes: int, is_transformer: bool = False):
    """PPO training loop."""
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
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    if is_transformer:
                        logits, value = an(state)
                    else:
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
    """Evaluate accuracy."""
    correct = total = 0
    for _ in range(episodes):
        obs = env.reset()
        wm.reset_memory()
        done = False
        while not done:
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


def interleaved_train(wm, an, env, episodes: int, expand_data: list,
                      rounds: int = 5, is_transformer: bool = False):
    """Train with interleaved WM expansion."""
    eps_per_round = episodes // rounds
    chunk_size = len(expand_data) // rounds

    for round_i in range(rounds):
        if round_i > 0:
            start = (round_i - 1) * chunk_size
            chunk = expand_data[start:start + chunk_size]
            if chunk:
                wm.pre_teach(chunk, verbose=False)

        ppo_train(wm, an, env, eps_per_round, is_transformer)

    # Final expansion
    start = (rounds - 1) * chunk_size
    chunk = expand_data[start:]
    if chunk:
        wm.pre_teach(chunk, verbose=False)


def make_an(wm, is_transformer: bool):
    """Create a fresh AN matching the current WM state size."""
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    if is_transformer:
        return TransformerActionNetwork(
            input_size=input_size, num_actions=5,
            hidden_size=64, num_layers=2, num_heads=4,
            component_splits=splits)
    else:
        return ActionNetwork(
            input_size=input_size, num_actions=5,
            hidden_size=128, component_splits=splits)


def run_condition(domain: str, an_type: str, interleaved: bool,
                  train_eps: int, eval_eps: int, seed: int) -> dict:
    """Run one condition and return results."""
    random.seed(seed)
    torch.manual_seed(seed)
    is_transformer = (an_type == "transformer")

    # Build WM with domain-specific + cross-domain data
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)

    if domain == "sequence":
        env = SequenceCompletionEnv(difficulty=1)
        expand_data = facts_starter_library("comprehensive") if interleaved else []
    elif domain == "textgen":
        env = TextGenerationEnv(difficulty=1)
        text_data = text_starter_library("standard")
        wm.pre_teach(text_data, verbose=False)
        expand_data = text_starter_library("comprehensive") if interleaved else []
    elif domain == "facts":
        env = FactsQAEnv(difficulty=1)
        expand_data = facts_starter_library("comprehensive") if interleaved else []

    diag_before = wm.get_diagnostics()
    an = make_an(wm, is_transformer)

    if interleaved and expand_data:
        interleaved_train(wm, an, env, train_eps, expand_data,
                          rounds=5, is_transformer=is_transformer)
    else:
        ppo_train(wm, an, env, train_eps, is_transformer)

    diag_after = wm.get_diagnostics()
    acc = evaluate(wm, an, env, eval_eps)

    return {
        "domain": domain,
        "an_type": an_type,
        "interleaved": interleaved,
        "accuracy": acc,
        "nodes_before": diag_before["total_nodes"],
        "nodes_after": diag_after["total_nodes"],
        "edges_before": diag_before["total_edges"],
        "edges_after": diag_after["total_edges"],
    }


def main(args):
    print("=" * 70)
    print("  INTERLEAVED REGRESSION INVESTIGATION")
    print("=" * 70)

    domains = ["sequence", "textgen", "facts"]
    an_types = ["mlp", "transformer"]

    results = []
    for domain in domains:
        for an_type in an_types:
            for interleaved in [False, True]:
                label = (f"{domain}/{an_type}/"
                         f"{'interleaved' if interleaved else 'cold'}")
                print(f"\n  {label}...")
                r = run_condition(domain, an_type, interleaved,
                                  args.train, args.eval, args.seed)
                results.append(r)
                print(f"    {r['accuracy']:.1%} "
                      f"(WM: {r['nodes_before']}→{r['nodes_after']} nodes)")

    # Summary table
    print(f"\n{'=' * 70}")
    print("  RESULTS")
    print(f"{'=' * 70}")
    print(f"\n  {'Domain':<12} {'AN':<13} {'Cold':>6} {'Interleaved':>12} {'Delta':>7}")
    print(f"  {'─' * 55}")

    for domain in domains:
        for an_type in an_types:
            cold = [r for r in results if r["domain"] == domain
                    and r["an_type"] == an_type and not r["interleaved"]]
            inter = [r for r in results if r["domain"] == domain
                     and r["an_type"] == an_type and r["interleaved"]]
            if cold and inter:
                c = cold[0]["accuracy"]
                i = inter[0]["accuracy"]
                delta = i - c
                status = "REGRESSED" if delta < -0.05 else "OK"
                print(f"  {domain:<12} {an_type:<13} {c:>5.1%} {i:>11.1%} "
                      f"{delta:>+6.1%}  {status}")

    print(f"  {'─' * 55}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
