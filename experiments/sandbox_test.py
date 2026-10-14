"""
Sandbox Observation Test — P11 Progress Review.

Pre-trains the agent on multiple environments (facts, math, navigation,
novelty search), then places it in the sandbox with NO rewards.
We observe what the agent does when given freedom.

The key question: do navigation and novelty-seeking skills learned in
training transfer to the open sandbox?

Usage:
    python3 -u -m experiments.sandbox_test
    python3 -u -m experiments.sandbox_test --pretrain 400
"""

import argparse
import os
import random
import sys
import torch
import torch.nn.functional as F
from datetime import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.room_navigation import RoomNavigationEnv
from src.environments.novelty_search import NoveltySearchEnv
from src.data_generators.facts_generator import facts_starter_library


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    seqs = facts_starter_library()
    wm.pre_teach(seqs * 3, verbose=False)
    return wm


def build_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def pretrain_on_env(wm, an, env, episodes, label="", log_fn=None,
                    absorb_info_key=None):
    """Pre-train AN on a standard environment using PPO.

    If absorb_info_key is set, sequences from info[key] are fed to wm.observe_sequence().
    """
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        last_info = {}

        for _ in range(batch_size):
            states, actions, lps, vals, rews = [], [], [], [], []
            env.reset()
            wm.reset_memory()
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                context = env.get_context_tokens()
                options = env.get_option_tokens()
                state = wm.get_compact_state_tensor(
                    options, context_tokens=context)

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

                # Absorb content into WM if requested
                if absorb_info_key and info.get(absorb_info_key):
                    wm.observe_sequence(info[absorb_info_key])

                last_info = info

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

        ep_num = (update_i + 1) * batch_size
        if log_fn and ep_num % 100 == 0:
            acc = last_info.get("accuracy", 0)
            log_fn(f"    {label} ep {ep_num}: acc={acc:.0%}")


def run_sandbox_session(wm, an, env, use_stochastic=False):
    """Run agent through sandbox. No rewards. Pure observation.

    If use_stochastic, sample from policy. Otherwise greedy.
    """
    env.reset()
    wm.reset_memory()
    done = False

    while not done:
        tokens = env.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        context = env.get_context_tokens()
        options = env.get_option_tokens()

        state = wm.get_compact_state_tensor(
            options, context_tokens=context)

        with torch.no_grad():
            logits, _ = an(state)
            if use_stochastic:
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
            else:
                action = logits.argmax().item()

        obs, reward, done, info = env.step(action)

        # If agent chose to absorb, feed content to WM
        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    return info.get("summary", {}), info.get("action_log", [])


def print_sandbox_analysis(summary, action_log, log_fn, label=""):
    """Print behavioral analysis of a sandbox session."""
    if label:
        log_fn(f"\n  {label}:")

    log_fn(f"  Page Visits:")
    for page, count in summary.get("page_visits", {}).items():
        bar = "█" * min(count, 40)
        log_fn(f"    {page:<12} {count:>4}  {bar}")

    log_fn(f"  Absorptions: {summary.get('absorptions', 0)}"
           f"  Games: {summary.get('game_attempts', 0)}"
           f"  Written: {summary.get('tokens_written', 0)}"
           f"  Navigation: {summary.get('nav_actions', 0)}")

    # Unique pages visited
    pages_visited = set(e["page"] for e in action_log)
    log_fn(f"  Unique pages: {len(pages_visited)}/{len(PAGE_TYPES)}"
           f" ({', '.join(sorted(pages_visited))})")

    # Action diversity
    all_actions = [e["chosen"] for e in action_log]
    unique_actions = len(set(all_actions))
    log_fn(f"  Action diversity: {unique_actions} unique actions"
           f" out of {len(all_actions)} steps")

    # Repetition rate
    if len(all_actions) > 1:
        repeats = sum(1 for i in range(1, len(all_actions))
                      if all_actions[i] == all_actions[i-1])
        log_fn(f"  Repetition rate: {repeats}/{len(all_actions)-1}"
               f" ({repeats/(len(all_actions)-1):.0%})")

    # Per-page actions
    log_fn(f"  Action Preferences:")
    for page in PAGE_TYPES:
        entries = [e for e in action_log if e["page"] == page]
        if not entries:
            continue
        counts = Counter(e["chosen"] for e in entries)
        top = counts.most_common(3)
        top_str = ", ".join(f"{a}={c}" for a, c in top)
        log_fn(f"    {page:<12} ({len(entries)} steps): {top_str}")

    # Step log excerpt
    log_fn(f"  First 20 steps:")
    for entry in action_log[:20]:
        ctx_preview = " ".join(entry["context"][:4])
        flags = []
        if entry.get("absorbed"):
            flags.append("ABSORBED")
        if entry.get("game_answer"):
            flags.append(f"ANS:{entry['game_answer']}")
        if entry.get("wrote"):
            flags.append(f"WROTE:{entry['wrote']}")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        log_fn(f"    {entry['step']:>3}: [{entry['page']:<10}]"
               f" {ctx_preview:<25} → {entry['chosen']}{flag_str}")

    if summary.get("writing_output"):
        log_fn(f"  Writing: \"{summary['writing_output']}\"")


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  SANDBOX OBSERVATION — P11 Progress Review")
    log("  Navigation + Novelty training → Freeplay observation")
    log("=" * 65)

    # ── Build model ──
    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    log(f"\n  Initial WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # ── Pre-train on knowledge environments ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 1: Knowledge pre-training ({args.pretrain} eps each)")
    log(f"{'─' * 65}")

    log(f"  Training FactsQA...")
    pretrain_on_env(wm, an, FactsQAEnv(difficulty=3), args.pretrain,
                    label="FactsQA", log_fn=log)

    log(f"  Training TokenMath...")
    pretrain_on_env(wm, an, TokenMathEnv(), args.pretrain,
                    label="TokenMath", log_fn=log)

    diag_mid = wm.get_diagnostics()
    log(f"  Post-knowledge WM: {diag_mid['total_nodes']} nodes")

    # ── Pre-train on navigation + novelty ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 2: Navigation + Novelty training ({args.pretrain} eps each)")
    log(f"{'─' * 65}")

    # Teach room vocabulary to WM first
    from src.environments.room_navigation import ROOMS
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    log(f"  Training RoomNavigation...")
    pretrain_on_env(wm, an, RoomNavigationEnv(), args.pretrain,
                    label="RoomNav", log_fn=log)

    # Novelty search needs WM reference
    novelty_env = NoveltySearchEnv()
    novelty_env.set_wm(wm)
    log(f"  Training NoveltySearch...")
    pretrain_on_env(wm, an, novelty_env, args.pretrain,
                    label="Novelty", log_fn=log,
                    absorb_info_key="page_tokens")

    diag_post = wm.get_diagnostics()
    log(f"  Post-training WM: {diag_post['total_nodes']} nodes, {diag_post['total_edges']} edges")

    # ── Teach sandbox vocabulary ──
    # Ensure the sandbox navigation tokens are in the WM
    sandbox_vocab_seqs = [
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "solve", "attempt"],
        ["converse", "absorb", "next_convo", "respond"],
        ["writing", "go_home", "clear", "write"],
        ["go_home", "go_game", "go_reading", "go_converse"],
        ["reading", "library", "books", "knowledge"],
        ["stay", "explore", "navigate", "discover"],
    ]
    for seq in sandbox_vocab_seqs * 2:
        wm.observe_sequence(seq)

    diag_vocab = wm.get_diagnostics()
    log(f"  Post-vocab WM: {diag_vocab['total_nodes']} nodes")

    # ── Sandbox observation (greedy) ──
    log(f"\n{'─' * 65}")
    log(f"  SANDBOX SESSION 1: Greedy policy ({args.steps} steps)")
    log(f"{'─' * 65}")

    sandbox = SandboxEnv(max_steps=args.steps)
    random.seed(args.seed + 100)
    summary1, log1 = run_sandbox_session(wm, an, sandbox, use_stochastic=False)
    print_sandbox_analysis(summary1, log1, log, label="Greedy")

    wm_after_1 = wm.get_diagnostics()

    # ── Sandbox observation (stochastic) ──
    log(f"\n{'─' * 65}")
    log(f"  SANDBOX SESSION 2: Stochastic policy ({args.steps} steps)")
    log(f"{'─' * 65}")

    random.seed(args.seed + 200)
    summary2, log2 = run_sandbox_session(wm, an, sandbox, use_stochastic=True)
    print_sandbox_analysis(summary2, log2, log, label="Stochastic")

    wm_after_2 = wm.get_diagnostics()

    # ── Comparison: trained-nav vs no-nav baseline ──
    log(f"\n{'─' * 65}")
    log(f"  BASELINE: Agent trained on facts+math ONLY (no nav/novelty)")
    log(f"{'─' * 65}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wm_base = build_wm()
    an_base = build_an(wm_base)
    pretrain_on_env(wm_base, an_base, FactsQAEnv(difficulty=3), args.pretrain)
    pretrain_on_env(wm_base, an_base, TokenMathEnv(), args.pretrain)
    # Add sandbox vocab
    for seq in sandbox_vocab_seqs * 2:
        wm_base.observe_sequence(seq)

    random.seed(args.seed + 100)
    summary_base, log_base = run_sandbox_session(
        wm_base, an_base, sandbox, use_stochastic=False)
    print_sandbox_analysis(summary_base, log_base, log, label="Baseline (no nav)")

    # ── Final comparison ──
    log(f"\n{'=' * 65}")
    log("  COMPARISON SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Metric':<25} {'Baseline':>10} {'Nav+Nov':>10} {'Stoch':>10}")
    log(f"  {'─' * 57}")

    for metric in ["absorptions", "game_attempts", "tokens_written", "nav_actions"]:
        vb = summary_base.get(metric, 0)
        v1 = summary1.get(metric, 0)
        v2 = summary2.get(metric, 0)
        log(f"  {metric:<25} {vb:>10} {v1:>10} {v2:>10}")

    base_pages = len(set(e["page"] for e in log_base))
    nav_pages = len(set(e["page"] for e in log1))
    stoch_pages = len(set(e["page"] for e in log2))
    log(f"  {'unique_pages':<25} {base_pages:>10} {nav_pages:>10} {stoch_pages:>10}")

    base_actions = len(set(e["chosen"] for e in log_base))
    nav_actions_u = len(set(e["chosen"] for e in log1))
    stoch_actions_u = len(set(e["chosen"] for e in log2))
    log(f"  {'unique_actions':<25} {base_actions:>10} {nav_actions_u:>10} {stoch_actions_u:>10}")

    # WM growth
    log(f"\n  WM Growth:")
    log(f"    Pre-sandbox:  {diag_vocab['total_nodes']} nodes")
    log(f"    After greedy: {wm_after_1['total_nodes']} nodes"
        f" (+{wm_after_1['total_nodes'] - diag_vocab['total_nodes']})")
    log(f"    After stoch:  {wm_after_2['total_nodes']} nodes"
        f" (+{wm_after_2['total_nodes'] - wm_after_1['total_nodes']})")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_sandbox.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"sandbox_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_sandbox.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=int, default=200,
                        help="Pre-training episodes per environment")
    parser.add_argument("--steps", type=int, default=200,
                        help="Steps per sandbox session")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
