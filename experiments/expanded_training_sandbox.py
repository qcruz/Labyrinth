"""
Expanded Training Domains — Sandbox Behavioral Observation (P11).

Single-condition test: train on standard domains + 5 games + 4 new reasoning/knowledge
domains, then observe sandbox behavior. Compare against Session 28 baseline (recorded).

Session 28 baseline (5 games, 200 eps): 52 unique actions, 5/5 pages, 5 nav actions.

Usage:
    python3 -u -m experiments.expanded_training_sandbox
"""

import argparse
import json
import os
import random
import sys
import time
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.environments.sandbox import SandboxEnv, PAGE_TYPES
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.room_navigation import RoomNavigationEnv, ROOMS
from src.environments.novelty_search import NoveltySearchEnv
from src.environments.rock_paper_scissors import RockPaperScissorsEnv
from src.environments.tic_tac_toe import TicTacToeEnv
from src.environments.number_guessing import NumberGuessingEnv
from src.environments.coin_prediction import CoinPredictionEnv
from src.environments.card_war import CardWarEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.trivia_quiz import TriviaQuizEnv
from src.data_generators.facts_generator import facts_starter_library


def build_wm():
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library() * 3, verbose=False)

    vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "converse", "writing"],
        ["go_home", "go_game", "go_reading", "go_converse"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    # Kinship relations
    kinship_env = KinshipReasoningEnv(difficulty=2)
    for seq in kinship_env.get_teaching_sequences():
        wm.observe_sequence(seq)

    # Trivia vocabulary
    trivia_vocab = [
        ["Asia", "Africa", "Europe", "continent", "largest"],
        ["Pacific", "Atlantic", "Indian", "ocean", "deepest"],
        ["Everest", "K2", "mountain", "tallest"],
        ["Saturn", "Jupiter", "planet", "moons"],
        ["diamond", "substance", "hardest", "natural"],
        ["gravity", "force", "orbit", "planets"],
        ["Washington", "president", "first", "USA"],
        ["piano", "instrument", "keys", "88"],
    ]
    for seq in trivia_vocab * 3:
        wm.observe_sequence(seq)

    return wm


def build_an(wm):
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits(num_options=5)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def pretrain(wm, an, env, episodes):
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    batch_size = 5
    for _ in range(episodes // batch_size):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(batch_size):
            states, actions, lps, vals, rews = [], [], [], [], []
            env.reset(); wm.reset_memory(); done = False
            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                state = wm.get_compact_state_tensor(
                    env.get_option_tokens(), context_tokens=env.get_context_tokens())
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
            if not rews: continue
            gae, nv = 0.0, 0.0; advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
            all_s.extend(states); all_a.extend(actions); all_lp.extend(lps)
            all_adv.extend(advs); all_ret.extend(rets)
        if not all_s: continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)
        for _ in range(4):
            logits, vals = an(st)
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(at)
            ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio * advt,
                              torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                    + 0.5 * F.smooth_l1_loss(vals, rt)
                    - 0.05 * dist.entropy().mean())
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def run_sandbox(wm, an, steps=200, time_limit=30):
    sandbox = SandboxEnv(max_steps=steps)
    sandbox.reset(); wm.reset_memory()
    done = False; start = time.time()
    while not done:
        if time.time() - start > time_limit:
            break
        tokens = sandbox.get_problem_tokens()
        wm.observe_tokens(tokens, read_only=True)
        state = wm.get_compact_state_tensor(
            sandbox.get_option_tokens(), context_tokens=sandbox.get_context_tokens())
        with torch.no_grad():
            logits, _ = an(state)
            action = torch.distributions.Categorical(
                F.softmax(logits, dim=-1)).sample().item()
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
        "total_steps": total,
        "elapsed_sec": round(time.time() - start, 1),
        "activity_pct": {p: round(pv.get(p, 0) / max(total, 1) * 100, 1)
                         for p in PAGE_TYPES},
    }


def main(args):
    exp_start = time.time()
    random.seed(args.seed); torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 70)
    log("  EXPANDED TRAINING — SANDBOX OBSERVATION (P11)")
    log(f"  {args.pretrain} eps/domain, {args.steps} sandbox steps")
    log("=" * 70)

    wm = build_wm()
    an = build_an(wm)
    diag = wm.get_diagnostics()
    log(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # All training domains
    train_domains = [
        ("FactsQA", FactsQAEnv(difficulty=3)),
        ("TokenMath", TokenMathEnv()),
        ("RoomNav", RoomNavigationEnv()),
        ("RPS", RockPaperScissorsEnv()),
        ("TicTacToe", TicTacToeEnv()),
        ("NumGuess", NumberGuessingEnv()),
        ("CoinPred", CoinPredictionEnv()),
        ("CardWar", CardWarEnv()),
        ("Logic", LogicPuzzleEnv(difficulty=2)),
        ("Kinship", KinshipReasoningEnv(difficulty=2)),
        ("AdvMath", AdvancedMathEnv(difficulty=2)),
        ("Trivia", TriviaQuizEnv(difficulty=2)),
    ]

    # Novelty needs WM reference
    nov = NoveltySearchEnv()
    nov.set_wm(wm)
    train_domains.insert(3, ("Novelty", nov))

    for name, env in train_domains:
        t0 = time.time()
        pretrain(wm, an, env, args.pretrain)
        log(f"  {name:<12} trained ({time.time()-t0:.1f}s)")

    log(f"\n  Total training: {time.time()-exp_start:.1f}s")

    # Sandbox
    log(f"\n  Sandbox ({args.steps} steps, 30s limit)...")
    random.seed(args.seed + 999)
    sb = run_sandbox(wm, an, steps=args.steps, time_limit=30)
    log(f"    Pages: {sb['unique_pages']}/5  Actions: {sb['unique_actions']}"
        f"  Steps: {sb['total_steps']}  Time: {sb['elapsed_sec']}s")
    log(f"    Absorb: {sb['absorptions']}  Game: {sb['game_attempts']}"
        f"  Write: {sb['tokens_written']}  Nav: {sb['nav_actions']}")
    for page in PAGE_TYPES:
        pct = sb["activity_pct"].get(page, 0)
        if pct > 0:
            log(f"      {page}: {pct}%")

    # Compare to Session 28 baseline
    log(f"\n{'═' * 70}")
    log("  vs SESSION 28 BASELINE (5 games, 200 eps)")
    log(f"{'═' * 70}")
    baseline = {"unique_pages": 5, "unique_actions": 52, "nav_actions": 5,
                "tokens_written": 14, "game_attempts": 198}
    for m in ["unique_pages", "unique_actions", "nav_actions",
              "tokens_written", "game_attempts"]:
        b = baseline.get(m, 0)
        f = sb.get(m, 0)
        log(f"  {m:<20} baseline={b:<6} now={f:<6} delta={f-b:+d}")

    log(f"\n  Note: baseline used 200 eps/domain; this test uses {args.pretrain}")
    log(f"  Total time: {time.time()-exp_start:.1f}s")
    log(f"{'═' * 70}")

    # Save
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name in [f"expanded_training_sandbox_{ts}.txt",
                 "latest_expanded_training_sandbox.txt"]:
        with open(os.path.join(transcript_dir, name), "w") as f:
            f.write(text)
    log(f"  Saved to experiments/transcripts/latest_expanded_training_sandbox.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=int, default=20,
                        help="Training episodes per domain")
    parser.add_argument("--steps", type=int, default=200,
                        help="Sandbox observation steps")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
