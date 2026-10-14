"""
Expanded Game Library + Confidence Choice Test.

Tests the full 8-game library + confidence-discriminated training (Signal D)
at higher episode counts. Compares sandbox behavioral diversity.

Conditions:
  1) Standard training (FactsQA + TokenMath + RoomNav + Novelty)
  2) + Original 5 games (RPS, TicTacToe, NumGuess, CoinPred, CardWar)
  3) + All 8 games (+ TwentyQ, Maze, Trading)
  4) + All 8 games + ConfidenceChoice (Signal D)

Usage:
    python3 -u -m experiments.expanded_games_test
    python3 -u -m experiments.expanded_games_test --pretrain 200
"""

import argparse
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
from src.environments.twenty_questions import TwentyQuestionsEnv
from src.environments.maze_solve import MazeSolveEnv
from src.environments.trading_game import TradingGameEnv
from src.environments.confidence_choice import ConfidenceChoiceEnv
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


def pretrain(wm, an, env, episodes):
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
            state = wm.get_compact_state_tensor(options, context_tokens=context)
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            obs, reward, done, info = env.step(action)
        total_correct += info.get("accuracy", 0) * 100
        total += 1
    return total_correct / max(total, 1)


def run_sandbox(wm, an, steps=200):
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
    pv = summary.get("page_visits", {})

    return {
        "unique_pages": len(set(e["page"] for e in action_log)),
        "unique_actions": len(set(e["chosen"] for e in action_log)),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "tokens_written": summary.get("tokens_written", 0),
        "nav_actions": summary.get("nav_actions", 0),
        "activity_pct": {p: round(pv.get(p, 0) / max(total, 1) * 100, 1)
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
    log("  EXPANDED GAME LIBRARY + CONFIDENCE CHOICE TEST")
    log(f"  {args.pretrain} eps/domain, {args.steps} sandbox steps")
    log("=" * 70)

    # Game vocabulary
    game_vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["twenty_questions", "animal", "country", "object"],
        ["has_legs", "can_fly", "lives_water", "is_mammal", "is_large"],
        ["in_Europe", "in_Asia", "in_Americas", "is_cold", "is_tropical"],
        ["maze", "north", "east", "south", "west", "backtrack"],
        ["north_open", "east_wall", "south_visited", "west_open"],
        ["trading", "buy", "sell", "hold", "buy_big", "sell_all"],
        ["price_high", "price_low", "trend_up", "trend_down", "profit_up"],
        ["confidence", "which", "most", "familiar"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["two", "three", "four", "five", "six", "seven"],
        ["eight", "nine", "ten", "high", "mid", "low"],
        ["stay", "switch", "skip", "heads_confident", "tails_confident"],
        ["top_left", "top_mid", "top_right", "center", "pass"],
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "converse", "writing"],
        ["go_home", "go_game", "go_reading", "go_converse"],
    ]

    conditions = [
        ("standard", "Standard (4 domains)", []),
        ("games5", "Standard + 5 games", ["rps", "ttt", "numg", "coin", "war"]),
        ("games8", "Standard + 8 games", ["rps", "ttt", "numg", "coin", "war",
                                           "20q", "maze", "trade"]),
        ("games8_conf", "Std + 8 games + ConfChoice",
         ["rps", "ttt", "numg", "coin", "war", "20q", "maze", "trade", "conf"]),
    ]

    all_results = {}

    for cond_key, cond_name, game_list in conditions:
        log(f"\n{'─' * 70}")
        log(f"  CONDITION: {cond_name}")
        log(f"{'─' * 70}")

        random.seed(args.seed)
        torch.manual_seed(args.seed)

        wm = build_wm()

        # Teach vocabularies
        for seq in game_vocab * 2:
            wm.observe_sequence(seq)
        for room_name, room_data in ROOMS.items():
            wm.observe_sequence([room_name] + room_data["tokens"])

        an = build_an(wm)
        diag = wm.get_diagnostics()
        log(f"  WM: {diag['total_nodes']} nodes")

        # Standard training
        log(f"  Training standard domains...")
        pretrain(wm, an, FactsQAEnv(difficulty=3), args.pretrain)
        pretrain(wm, an, TokenMathEnv(), args.pretrain)
        pretrain(wm, an, RoomNavigationEnv(), args.pretrain)
        nov = NoveltySearchEnv()
        nov.set_wm(wm)
        pretrain(wm, an, nov, args.pretrain)

        # Game training
        if game_list:
            log(f"  Training games: {', '.join(game_list)}...")
            if "rps" in game_list:
                pretrain(wm, an, RockPaperScissorsEnv(), args.pretrain)
            if "ttt" in game_list:
                pretrain(wm, an, TicTacToeEnv(), args.pretrain)
            if "numg" in game_list:
                pretrain(wm, an, NumberGuessingEnv(), args.pretrain)
            if "coin" in game_list:
                pretrain(wm, an, CoinPredictionEnv(), args.pretrain)
            if "war" in game_list:
                pretrain(wm, an, CardWarEnv(), args.pretrain)
            if "20q" in game_list:
                pretrain(wm, an, TwentyQuestionsEnv(), args.pretrain)
            if "maze" in game_list:
                pretrain(wm, an, MazeSolveEnv(), args.pretrain)
            if "trade" in game_list:
                pretrain(wm, an, TradingGameEnv(), args.pretrain)
            if "conf" in game_list:
                cc = ConfidenceChoiceEnv()
                cc.set_wm(wm)
                pretrain(wm, an, cc, args.pretrain)

        # Evaluate
        log(f"  Evaluating...")
        evals = {}
        evals["FactsQA"] = eval_env(wm, an, FactsQAEnv(difficulty=3))
        evals["TokenMath"] = eval_env(wm, an, TokenMathEnv())
        evals["Confidence"] = eval_env(wm, an, ConfidenceCalibrationEnv())
        evals["GapDetect"] = eval_env(wm, an, GapDetectionEnv())
        evals["RPS"] = eval_env(wm, an, RockPaperScissorsEnv())
        evals["TicTacToe"] = eval_env(wm, an, TicTacToeEnv())
        evals["NumGuess"] = eval_env(wm, an, NumberGuessingEnv())
        evals["CoinPred"] = eval_env(wm, an, CoinPredictionEnv())
        evals["CardWar"] = eval_env(wm, an, CardWarEnv())
        evals["TwentyQ"] = eval_env(wm, an, TwentyQuestionsEnv())
        evals["Maze"] = eval_env(wm, an, MazeSolveEnv())
        evals["Trading"] = eval_env(wm, an, TradingGameEnv())

        cc_env = ConfidenceChoiceEnv()
        cc_env.set_wm(wm)
        evals["ConfChoice"] = eval_env(wm, an, cc_env)

        for name, acc in evals.items():
            log(f"    {name:<15} {acc:>5.1f}%")

        # Sandbox
        log(f"  Sandbox (stochastic)...")
        random.seed(args.seed + 999)
        sb = run_sandbox(wm, an, steps=args.steps)
        log(f"    Pages: {sb['unique_pages']}/5  Actions: {sb['unique_actions']}"
            f"  Absorb: {sb['absorptions']}  Game: {sb['game_attempts']}"
            f"  Write: {sb['tokens_written']}  Nav: {sb['nav_actions']}")

        all_results[cond_key] = {"name": cond_name, "eval": evals, "sandbox": sb}

    # ── Comparison ──
    log(f"\n{'=' * 70}")
    log("  DOMAIN ACCURACY COMPARISON")
    log(f"{'=' * 70}")

    domains = list(all_results["standard"]["eval"].keys())
    header = f"  {'Domain':<15}"
    for _, cond_name, _ in conditions:
        header += f" {cond_name[:14]:>14}"
    log(header)
    log(f"  {'─' * (15 + 14 * len(conditions))}")
    for d in domains:
        row = f"  {d:<15}"
        for cond_key, _, _ in conditions:
            acc = all_results[cond_key]["eval"].get(d, 0)
            row += f" {acc:>13.1f}%"
        log(row)

    log(f"  {'─' * (15 + 14 * len(conditions))}")
    row = f"  {'AVERAGE':<15}"
    for cond_key, _, _ in conditions:
        vals = list(all_results[cond_key]["eval"].values())
        row += f" {sum(vals)/len(vals):>13.1f}%"
    log(row)

    log(f"\n{'=' * 70}")
    log("  SANDBOX BEHAVIOR COMPARISON")
    log(f"{'=' * 70}")

    metrics = ["unique_pages", "unique_actions", "absorptions",
               "game_attempts", "tokens_written", "nav_actions"]
    header = f"  {'Metric':<20}"
    for _, cond_name, _ in conditions:
        header += f" {cond_name[:14]:>14}"
    log(header)
    log(f"  {'─' * (20 + 14 * len(conditions))}")
    for m in metrics:
        row = f"  {m:<20}"
        for cond_key, _, _ in conditions:
            row += f" {all_results[cond_key]['sandbox'].get(m, 0):>14}"
        log(row)

    log(f"\n  Activity Percentages:")
    header = f"  {'Page':<12}"
    for _, cond_name, _ in conditions:
        header += f" {cond_name[:14]:>14}"
    log(header)
    log(f"  {'─' * (12 + 14 * len(conditions))}")
    for page in PAGE_TYPES:
        row = f"  {page:<12}"
        for cond_key, _, _ in conditions:
            pct = all_results[cond_key]["sandbox"]["activity_pct"].get(page, 0)
            row += f" {pct:>13.1f}%"
        log(row)

    log(f"\n{'=' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_expanded_games.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"expanded_games_{ts}.txt"), "w") as f:
        f.write(text)

    save_data = {
        "timestamp": ts,
        "config": {"pretrain": args.pretrain, "steps": args.steps},
        "results": {k: {"name": v["name"], "eval": v["eval"],
                        "sandbox": v["sandbox"]}
                    for k, v in all_results.items()},
    }
    with open(os.path.join(transcript_dir, f"expanded_games_data_{ts}.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    log(f"  Saved to experiments/transcripts/latest_expanded_games.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=int, default=100,
                        help="Pre-training episodes per domain")
    parser.add_argument("--steps", type=int, default=200,
                        help="Sandbox steps")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
