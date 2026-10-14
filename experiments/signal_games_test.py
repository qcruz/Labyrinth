"""
Signal Changes + Game Library Test — P11 WM-AN Coupling.

Tests how new WM signal channels (A-D) and game training domains
affect AN performance and sandbox behavior.

Signal changes:
  A) Per-option coverage — how much WM knows about each option
  B) Absolute affinity — unnormalized edge weight (WM richness visible)
  C) Option familiarity — neighbor density per option

Training conditions compared:
  1) Standard (existing 9 channels)
  2) Standard + A+B+C (12 channels)
  3) Standard + games (9 channels, game training)
  4) Standard + A+B+C + games (12 channels, game training)

Measures: MSI-style accuracy across domains + sandbox behavioral diversity.

Usage:
    python3 -u -m experiments.signal_games_test
    python3 -u -m experiments.signal_games_test --pretrain 200
"""

import argparse
import copy
import json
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
from src.environments.room_navigation import RoomNavigationEnv, ROOMS
from src.environments.novelty_search import NoveltySearchEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.rock_paper_scissors import RockPaperScissorsEnv
from src.environments.tic_tac_toe import TicTacToeEnv
from src.environments.number_guessing import NumberGuessingEnv
from src.environments.coin_prediction import CoinPredictionEnv
from src.environments.card_war import CardWarEnv
from src.data_generators.facts_generator import facts_starter_library


def build_wm(extended_signals=False):
    """Build WM. If extended_signals, monkey-patch to include A+B+C channels."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    seqs = facts_starter_library()
    wm.pre_teach(seqs * 3, verbose=False)

    if extended_signals:
        _patch_extended_signals(wm)

    return wm


def _patch_extended_signals(wm):
    """Monkey-patch WM to add 3 extra signal channels to compact state."""
    original_get = wm.get_compact_state_tensor
    original_size = wm.compact_output_size
    original_splits = wm.compact_component_splits

    def extended_get(option_tokens=None, context_tokens=None):
        base = original_get(option_tokens=option_tokens,
                           context_tokens=context_tokens)
        if option_tokens is None:
            return base

        # Add 3 new channels before coverage (last element)
        opt_cov = wm.compute_option_coverage(option_tokens)
        abs_aff = wm.compute_absolute_affinity(
            context_tokens or [], option_tokens)
        familiarity = wm.compute_option_familiarity(option_tokens)

        # Insert before coverage (last 1 element)
        parts = [
            base[:-1],
            torch.tensor(opt_cov, dtype=torch.float32),
            torch.tensor(abs_aff, dtype=torch.float32),
            torch.tensor(familiarity, dtype=torch.float32),
            base[-1:],
        ]
        return torch.cat(parts)

    def extended_size(num_options=5):
        return original_size(num_options) + num_options * 3

    def extended_splits(num_options=5):
        base = original_splits(num_options)
        # Insert 3 new channels before coverage (last element)
        return base[:-1] + [num_options, num_options, num_options] + base[-1:]

    wm.get_compact_state_tensor = extended_get
    wm.compact_output_size = extended_size
    wm.compact_component_splits = extended_splits


def build_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def pretrain_on_env(wm, an, env, episodes):
    """Quick PPO pre-training. No logging."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    updates = episodes // batch_size

    for update_i in range(updates):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []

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


def eval_env(wm, an, env, episodes=50) -> float:
    """Evaluate AN accuracy on an environment."""
    total_correct = 0
    total = 0
    for _ in range(episodes):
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
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
        total_correct += info.get("accuracy", 0) * 100
        total += 1
    return total_correct / max(total, 1)


def run_sandbox(wm, an, steps=200):
    """Run sandbox, return metrics."""
    sandbox = SandboxEnv(max_steps=steps)
    sandbox.reset()
    wm.reset_memory()
    done = False
    while not done:
        tokens = sandbox.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        context = sandbox.get_context_tokens()
        options = sandbox.get_option_tokens()
        state = wm.get_compact_state_tensor(options, context_tokens=context)
        with torch.no_grad():
            logits, _ = an(state)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample().item()
        obs, reward, done, info = sandbox.step(action)
        if "absorb_tokens" in info:
            wm.observe_sequence(info["absorb_tokens"])

    summary = info.get("summary", {})
    action_log = info.get("action_log", [])
    total = summary.get("total_steps", len(action_log))
    page_visits = summary.get("page_visits", {})

    return {
        "unique_pages": len(set(e["page"] for e in action_log)),
        "unique_actions": len(set(e["chosen"] for e in action_log)),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "nav_actions": summary.get("nav_actions", 0),
        "activity_pct": {p: round(page_visits.get(p, 0) / max(total, 1) * 100, 1)
                         for p in PAGE_TYPES},
    }


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  SIGNAL CHANGES + GAME LIBRARY TEST — P11 WM-AN Coupling")
    log("=" * 70)

    # Define conditions
    conditions = [
        {
            "key": "standard",
            "name": "Standard 9ch",
            "extended": False,
            "games": False,
        },
        {
            "key": "extended",
            "name": "Extended 12ch (A+B+C)",
            "extended": True,
            "games": False,
        },
        {
            "key": "games",
            "name": "Standard 9ch + Games",
            "extended": False,
            "games": True,
        },
        {
            "key": "extended_games",
            "name": "Extended 12ch + Games",
            "extended": True,
            "games": True,
        },
    ]

    # Game vocabulary sequences to teach WM
    game_vocab_seqs = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["two", "three", "four", "five", "six", "seven"],
        ["eight", "nine", "ten", "high", "mid", "low"],
        ["stay", "switch", "skip", "heads_confident", "tails_confident"],
        ["top_left", "top_mid", "top_right", "mid_left", "center"],
        ["mid_right", "bot_left", "bot_mid", "bot_right", "pass"],
    ]

    # Sandbox vocab
    sandbox_vocab_seqs = [
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "solve", "attempt"],
        ["converse", "absorb", "next_convo", "respond"],
        ["writing", "go_home", "clear", "write"],
        ["go_home", "go_game", "go_reading", "go_converse"],
    ]

    all_results = {}

    for cond in conditions:
        log(f"\n{'─' * 70}")
        log(f"  CONDITION: {cond['name']}")
        log(f"{'─' * 70}")

        random.seed(args.seed)
        torch.manual_seed(args.seed)

        # Build WM
        wm = build_wm(extended_signals=cond["extended"])

        # Teach game vocabulary
        if cond["games"]:
            for seq in game_vocab_seqs * 2:
                wm.observe_sequence(seq)

        # Teach sandbox vocabulary
        for seq in sandbox_vocab_seqs * 2:
            wm.observe_sequence(seq)

        # Teach room vocabulary for nav
        for room_name, room_data in ROOMS.items():
            wm.observe_sequence([room_name] + room_data["tokens"])

        diag = wm.get_diagnostics()
        channels = 12 if cond["extended"] else 9
        log(f"  WM: {diag['total_nodes']} nodes, {channels} signal channels")

        # Build AN
        an = build_an(wm)
        log(f"  AN input size: {wm.compact_output_size(num_options=5)}")

        # ── Phase 1: Standard training ──
        log(f"  Training standard domains ({args.pretrain} eps each)...")
        pretrain_on_env(wm, an, FactsQAEnv(difficulty=3), args.pretrain)
        pretrain_on_env(wm, an, TokenMathEnv(), args.pretrain)
        pretrain_on_env(wm, an, RoomNavigationEnv(), args.pretrain)
        nov = NoveltySearchEnv()
        nov.set_wm(wm)
        pretrain_on_env(wm, an, nov, args.pretrain)

        # ── Phase 2: Game training (if enabled) ──
        if cond["games"]:
            log(f"  Training game domains ({args.pretrain} eps each)...")
            pretrain_on_env(wm, an, RockPaperScissorsEnv(), args.pretrain)
            pretrain_on_env(wm, an, TicTacToeEnv(), args.pretrain)
            pretrain_on_env(wm, an, NumberGuessingEnv(), args.pretrain)
            pretrain_on_env(wm, an, CoinPredictionEnv(), args.pretrain)
            pretrain_on_env(wm, an, CardWarEnv(), args.pretrain)

        # ── Phase 3: Evaluate across domains ──
        log(f"  Evaluating...")
        eval_results = {}

        # Standard domains
        eval_results["FactsQA"] = eval_env(wm, an, FactsQAEnv(difficulty=3))
        eval_results["TokenMath"] = eval_env(wm, an, TokenMathEnv())
        eval_results["Confidence"] = eval_env(wm, an, ConfidenceCalibrationEnv())
        eval_results["GapDetect"] = eval_env(wm, an, GapDetectionEnv())

        # Game domains
        eval_results["RPS"] = eval_env(wm, an, RockPaperScissorsEnv())
        eval_results["TicTacToe"] = eval_env(wm, an, TicTacToeEnv())
        eval_results["NumGuess"] = eval_env(wm, an, NumberGuessingEnv())
        eval_results["CoinPred"] = eval_env(wm, an, CoinPredictionEnv())
        eval_results["CardWar"] = eval_env(wm, an, CardWarEnv())

        for name, acc in eval_results.items():
            log(f"    {name:<15} {acc:>5.1f}%")

        # ── Phase 4: Sandbox observation ──
        log(f"  Sandbox observation (stochastic, {args.steps} steps)...")
        random.seed(args.seed + 999)
        sandbox_result = run_sandbox(wm, an, steps=args.steps)

        log(f"    Pages: {sandbox_result['unique_pages']}/5"
            f"  Actions: {sandbox_result['unique_actions']}"
            f"  Absorb: {sandbox_result['absorptions']}"
            f"  Game: {sandbox_result['game_attempts']}"
            f"  Write: {sandbox_result['tokens_written']}"
            f"  Nav: {sandbox_result['nav_actions']}")

        all_results[cond["key"]] = {
            "name": cond["name"],
            "eval": eval_results,
            "sandbox": sandbox_result,
        }

    # ══════════════════════════════════════════════════════════════
    # COMPARISON
    # ══════════════════════════════════════════════════════════════
    log(f"\n{'=' * 70}")
    log("  COMPARISON: Domain Accuracy")
    log(f"{'=' * 70}")

    domains = list(all_results["standard"]["eval"].keys())
    header = f"  {'Domain':<15}"
    for cond in conditions:
        header += f" {cond['name'][:15]:>15}"
    log(header)
    log(f"  {'─' * (15 + 15 * len(conditions))}")

    for domain in domains:
        row = f"  {domain:<15}"
        for cond in conditions:
            acc = all_results[cond["key"]]["eval"].get(domain, 0)
            row += f" {acc:>14.1f}%"
        log(row)

    # Averages
    log(f"  {'─' * (15 + 15 * len(conditions))}")
    row = f"  {'AVERAGE':<15}"
    for cond in conditions:
        vals = list(all_results[cond["key"]]["eval"].values())
        avg = sum(vals) / len(vals) if vals else 0
        row += f" {avg:>14.1f}%"
    log(row)

    # Game-only average
    game_domains = ["RPS", "TicTacToe", "NumGuess", "CoinPred", "CardWar"]
    row = f"  {'GAMES AVG':<15}"
    for cond in conditions:
        vals = [all_results[cond["key"]]["eval"].get(d, 0) for d in game_domains]
        avg = sum(vals) / len(vals) if vals else 0
        row += f" {avg:>14.1f}%"
    log(row)

    log(f"\n{'=' * 70}")
    log("  COMPARISON: Sandbox Behavior")
    log(f"{'=' * 70}")

    metrics = ["unique_pages", "unique_actions", "absorptions",
               "game_attempts", "tokens_written", "nav_actions"]
    header = f"  {'Metric':<20}"
    for cond in conditions:
        header += f" {cond['name'][:15]:>15}"
    log(header)
    log(f"  {'─' * (20 + 15 * len(conditions))}")
    for m in metrics:
        row = f"  {m:<20}"
        for cond in conditions:
            val = all_results[cond["key"]]["sandbox"].get(m, 0)
            row += f" {val:>15}"
        log(row)

    # Activity percentages
    log(f"\n  Activity Percentages:")
    header = f"  {'Page':<12}"
    for cond in conditions:
        header += f" {cond['name'][:15]:>15}"
    log(header)
    log(f"  {'─' * (12 + 15 * len(conditions))}")
    for page in PAGE_TYPES:
        row = f"  {page:<12}"
        for cond in conditions:
            pct = all_results[cond["key"]]["sandbox"]["activity_pct"].get(page, 0)
            row += f" {pct:>14.1f}%"
        log(row)

    log(f"\n{'=' * 70}")

    # Save results
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_signal_games.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"signal_games_{ts}.txt"), "w") as f:
        f.write(text)

    save_data = {
        "timestamp": ts,
        "config": {"pretrain": args.pretrain, "steps": args.steps, "seed": args.seed},
        "results": {k: {"name": v["name"], "eval": v["eval"],
                        "sandbox": {sk: sv for sk, sv in v["sandbox"].items()
                                    if sk != "action_log"}}
                    for k, v in all_results.items()},
    }
    with open(os.path.join(transcript_dir, f"signal_games_data_{ts}.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_signal_games.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=int, default=100,
                        help="Pre-training episodes per domain")
    parser.add_argument("--steps", type=int, default=200,
                        help="Sandbox steps")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
