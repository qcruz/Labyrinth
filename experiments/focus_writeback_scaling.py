"""
Focus + Write-Back Budget Scaling Test

Tests whether focus + write-back emerges as beneficial with sufficient
training budget. Tracks focus rate, write-back count, and accuracy at
checkpoints throughout training.

If the agent learns to selectively focus on relevant segments AND its
write-backs improve subsequent answers, this confirms self-directed
knowledge improvement — a core autonomy capability.

Conditions at each budget checkpoint:
  C) Baseline (pre-taught, no wrappers)
  F) Focus + Write-back combined

Tracked at each checkpoint:
  - Accuracy (eval)
  - Focus rate (% of reading steps where agent chose focus)
  - Writes made
  - Focus selectivity (does focus rate change over training?)

Usage:
    python3 -m experiments.focus_writeback_scaling
    python3 -m experiments.focus_writeback_scaling --topic solar_system --max-budget 1000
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
from src.data_generators.wiki_crawler import fetch_article
from src.environments.logical_extrapolation import (
    LogicalExtrapolationEnv, prepare_extrapolation_data, TOPIC_CLUSTERS,
)
from src.environments.reading_wrapper import ReadingWrapper
from src.environments.self_teaching import WriteBackWrapper


def fetch_cluster(topic: str, verbose: bool = True) -> dict[str, str]:
    titles = TOPIC_CLUSTERS[topic]
    articles = {}
    for title in titles:
        if verbose:
            print(f"    Fetching {title}...", end=" ", flush=True)
        text = fetch_article(title, max_chars=10000)
        if text and len(text) > 100:
            articles[title] = text
            if verbose:
                print(f"{len(text)} chars")
        else:
            if verbose:
                print("SKIPPED")
    return articles


def evaluate(wm, env, an, episodes=3):
    """Quick evaluation pass. Returns (accuracy, focus_count, skip_count, writes)."""
    correct = total = 0
    focus = skip = writes = 0

    for _ in range(episodes):
        env.reset()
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
                probs = F.softmax(logits, dim=-1)
                action = logits.argmax().item()
                confidence = probs[action].item()

            if hasattr(env, 'set_confidence'):
                env.set_confidence(confidence)
            elif hasattr(env, 'base_env') and hasattr(env.base_env, 'set_confidence'):
                env.base_env.set_confidence(confidence)

            _, _, done, info = env.step(action)
            if info.get("phase") == "task" or "correct" in info:
                total += 1
                if info.get("correct"):
                    correct += 1

        if hasattr(env, 'get_stats'):
            s = env.get_stats()
            focus += s.get("focused", 0)
            skip += s.get("skipped", 0)
        if hasattr(env, 'writes_made'):
            writes += env.writes_made
        elif hasattr(env, 'base_env') and hasattr(env.base_env, 'writes_made'):
            writes += env.base_env.writes_made

    return correct / max(total, 1), focus, skip, writes


def train_with_checkpoints(wm, env, an, optimizer, num_actions,
                           total_episodes, checkpoint_every, eval_eps=3):
    """Train with periodic evaluation checkpoints."""
    batch_size = 5
    total_updates = total_episodes // batch_size
    checkpoint_updates = checkpoint_every // batch_size
    checkpoints = []

    episodes_done = 0
    # Track cumulative training stats between checkpoints
    cp_focus = cp_skip = cp_writes = 0

    for upd in range(total_updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

        for _ in range(batch_size):
            env.reset()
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
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()

                confidence = probs[action.item()].item()
                if hasattr(env, 'set_confidence'):
                    env.set_confidence(confidence)
                elif hasattr(env, 'base_env') and hasattr(env.base_env, 'set_confidence'):
                    env.base_env.set_confidence(confidence)

                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)

            if hasattr(env, 'get_stats'):
                s = env.get_stats()
                cp_focus += s.get("focused", 0)
                cp_skip += s.get("skipped", 0)
            if hasattr(env, 'writes_made'):
                cp_writes += env.writes_made
            elif hasattr(env, 'base_env') and hasattr(env.base_env, 'writes_made'):
                cp_writes += env.base_env.writes_made

            if not states:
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

        episodes_done += batch_size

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

        # Checkpoint
        if episodes_done % checkpoint_every == 0:
            acc, ef, es, ew = evaluate(wm, env, an, eval_eps)
            fr = cp_focus / max(cp_focus + cp_skip, 1)
            checkpoints.append({
                "episodes": episodes_done,
                "accuracy": acc,
                "train_focus": cp_focus,
                "train_skip": cp_skip,
                "train_focus_rate": fr,
                "train_writes": cp_writes,
                "eval_focus": ef,
                "eval_skip": es,
                "eval_writes": ew,
            })
            cp_focus = cp_skip = cp_writes = 0

    return checkpoints


def run_scaling_test(topic: str, blank_fraction: float, max_budget: int,
                     checkpoint_every: int, eval_eps: int, seed: int):
    print(f"\n{'=' * 70}")
    print(f"  FOCUS + WRITE-BACK SCALING TEST — {topic}")
    print(f"  Budget: {max_budget} eps, Checkpoints every {checkpoint_every} eps")
    print(f"{'=' * 70}")

    articles = fetch_cluster(topic)
    if len(articles) < 3:
        print(f"  Not enough articles ({len(articles)})")
        return

    titles = list(articles.keys())
    test_title = titles[-1]
    data = prepare_extrapolation_data(
        articles, test_title, blank_fraction=blank_fraction)

    if len(data["test_problems"]) < 5:
        print(f"  Too few problems ({len(data['test_problems'])})")
        return

    print(f"  Test article: {test_title}")
    print(f"  Problems: {len(data['test_problems'])}")
    print(f"  Teaching sequences: {len(data['teaching_sequences'])}")

    # --- Condition C: Baseline ---
    print(f"\n  Training [C] Baseline...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_c = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_c.pre_teach(data["teaching_sequences"], verbose=False)
    env_c = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    input_size = wm_c.compact_output_size(num_options=5)
    splits = wm_c.compact_component_splits(num_options=5)
    an_c = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    opt_c = torch.optim.Adam(an_c.parameters(), lr=3e-4)
    cp_c = train_with_checkpoints(
        wm_c, env_c, an_c, opt_c, 5,
        max_budget, checkpoint_every, eval_eps)

    # --- Condition F: Focus + Write-back ---
    print(f"  Training [F] Focus + Write-back...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_f = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_f.pre_teach(data["teaching_sequences"], verbose=False)
    base_f = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    wb_f = WriteBackWrapper(base_f, wm_f, write_weight=0.1)
    env_f = ReadingWrapper(
        wb_f, wm_f,
        segments=data["teaching_sequences"],
        reading_frequency=0.3,
        focus_repeats=3,
        focus_cost=0.05)
    an_f = TransformerActionNetwork(
        input_size=input_size, num_actions=6,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    opt_f = torch.optim.Adam(an_f.parameters(), lr=3e-4)
    cp_f = train_with_checkpoints(
        wm_f, env_f, an_f, opt_f, 6,
        max_budget, checkpoint_every, eval_eps)

    # --- Condition E: Write-back only ---
    print(f"  Training [E] Write-back only...")
    random.seed(seed)
    torch.manual_seed(seed)
    wm_e = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm_e.pre_teach(data["teaching_sequences"], verbose=False)
    base_e = LogicalExtrapolationEnv(data["test_problems"], max_rounds=30)
    env_e = WriteBackWrapper(base_e, wm_e, write_weight=0.1)
    an_e = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    opt_e = torch.optim.Adam(an_e.parameters(), lr=3e-4)
    cp_e = train_with_checkpoints(
        wm_e, env_e, an_e, opt_e, 5,
        max_budget, checkpoint_every, eval_eps)

    # --- Results Table ---
    print(f"\n  {'=' * 70}")
    print(f"  SCALING RESULTS — {topic}")
    print(f"  {'=' * 70}")
    print(f"  {'Episodes':>10} │ {'Baseline':>10} │ {'WB only':>10} │ "
          f"{'F+WB Acc':>10} │ {'Focus Rate':>11} │ {'Writes':>8}")
    print(f"  {'─' * 70}")

    for i in range(len(cp_c)):
        eps = cp_c[i]["episodes"]
        acc_c = cp_c[i]["accuracy"]
        acc_e = cp_e[i]["accuracy"] if i < len(cp_e) else 0
        acc_f = cp_f[i]["accuracy"] if i < len(cp_f) else 0
        fr = cp_f[i]["train_focus_rate"] if i < len(cp_f) else 0
        wr = cp_f[i]["train_writes"] if i < len(cp_f) else 0
        print(f"  {eps:>10} │ {acc_c:>9.1%} │ {acc_e:>9.1%} │ "
              f"{acc_f:>9.1%} │ {fr:>10.1%} │ {wr:>8}")

    # Final comparison
    if cp_c and cp_f and cp_e:
        final_c = cp_c[-1]["accuracy"]
        final_e = cp_e[-1]["accuracy"]
        final_f = cp_f[-1]["accuracy"]
        final_fr = cp_f[-1]["train_focus_rate"]

        print(f"  {'─' * 70}")
        print(f"  Final: Baseline {final_c:.1%} → "
              f"WB only {final_e:.1%} ({final_e - final_c:+.1%}) → "
              f"F+WB {final_f:.1%} ({final_f - final_c:+.1%})")
        print(f"  Final focus rate: {final_fr:.1%}")

        # Trend analysis
        if len(cp_f) >= 3:
            early_fr = cp_f[0]["train_focus_rate"]
            mid_fr = cp_f[len(cp_f) // 2]["train_focus_rate"]
            late_fr = cp_f[-1]["train_focus_rate"]
            print(f"\n  Focus rate trend: {early_fr:.0%} → {mid_fr:.0%} → {late_fr:.0%}")
            if late_fr > early_fr + 0.05:
                print(f"  ** Focus rate INCREASING — agent is learning to use focus **")
            elif late_fr < early_fr - 0.05:
                print(f"  Focus rate decreasing — agent learning to avoid focus")
            else:
                print(f"  Focus rate stable")

        # Crossover analysis
        crossover = None
        for i in range(len(cp_c)):
            if i < len(cp_f) and cp_f[i]["accuracy"] >= cp_c[i]["accuracy"]:
                crossover = cp_c[i]["episodes"]
                break
        if crossover:
            print(f"  F+WB crosses baseline at ~{crossover} episodes")
        else:
            print(f"  F+WB has not yet crossed baseline")

    print(f"  {'=' * 70}")
    return cp_c, cp_e, cp_f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Focus + Write-Back Scaling Test")
    parser.add_argument("--topic", type=str, default="solar_system")
    parser.add_argument("--blank", type=float, default=0.1)
    parser.add_argument("--max-budget", type=int, default=1000)
    parser.add_argument("--checkpoint", type=int, default=100)
    parser.add_argument("--eval", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_scaling_test(args.topic, args.blank, args.max_budget,
                     args.checkpoint, args.eval, args.seed)
