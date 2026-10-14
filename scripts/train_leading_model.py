"""
Train the leading model and save a checkpoint.

Trains WM (pre-teach + domain vocab) + AN (PPO + BCE confidence)
across all domains and saves to checkpoints/leading_model.pt.

Run in background for longer training:
    python3 -u scripts/train_leading_model.py --eps 200 &

Quick training for testing:
    python3 -u scripts/train_leading_model.py --eps 50 --lite
"""

import argparse
import os
import random
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.training.checkpoint import save_checkpoint
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.room_navigation import ROOMS

# All training environments
from src.environments.facts_qa import FactsQAEnv
from src.environments.token_math import TokenMathEnv
from src.environments.room_navigation import RoomNavigationEnv
from src.environments.novelty_search import NoveltySearchEnv
from src.environments.rock_paper_scissors import RockPaperScissorsEnv
from src.environments.tic_tac_toe import TicTacToeEnv
from src.environments.number_guessing import NumberGuessingEnv
from src.environments.coin_prediction import CoinPredictionEnv
from src.environments.card_war import CardWarEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv


def build_wm(seed=42, lite=False):
    random.seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    # Core knowledge — lite uses facts only (~180 nodes), full adds starter_library (~440 nodes)
    if lite:
        data = list(facts_starter_library("standard"))
    else:
        data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)

    # Game/sandbox vocabulary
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

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def ppo_train(wm, an, env, episodes, batch_size=5, bce_weight=0.5):
    """PPO + BCE confidence training on a single environment."""
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    for _ in range(episodes // batch_size):
        all_s, all_a, all_lp, all_adv, all_ret, all_correct = \
            [], [], [], [], [], []

        for _ in range(batch_size):
            states, actions, lps, vals, rews, corrects = \
                [], [], [], [], [], []
            env.reset(); wm.reset_memory(); done = False
            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                state = wm.get_compact_state_tensor(
                    env.get_option_tokens(), context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    logits, value = an(state)
                    dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                    action = dist.sample()
                states.append(state.clone())
                actions.append(action.item())
                lps.append(dist.log_prob(action).item())
                vals.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rews.append(reward)
                corrects.append(1.0 if info.get("correct", False) else 0.0)

            if not rews: continue
            gae, nv = 0.0, 0.0; advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99 * nv - vals[t]
                gae = delta + 0.99 * 0.95 * gae
                advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
            all_s.extend(states); all_a.extend(actions); all_lp.extend(lps)
            all_adv.extend(advs); all_ret.extend(rets)
            all_correct.extend(corrects)

        if not all_s: continue
        st = torch.stack(all_s)
        at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp)
        advt = torch.tensor(all_adv)
        rt = torch.tensor(all_ret)
        correct_t = torch.tensor(all_correct)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(st)
            conf = an.last_confidence

            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(at)
            ratio = torch.exp(nlp - olp)

            ppo_loss = (-torch.min(ratio * advt,
                                  torch.clamp(ratio, 0.8, 1.2) * advt).mean()
                        + 0.5 * F.smooth_l1_loss(vals, rt)
                        - 0.05 * dist.entropy().mean())

            bce_loss = F.binary_cross_entropy(conf, correct_t)
            loss = ppo_loss + bce_weight * bce_loss

            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main(args):
    start = time.time()
    random.seed(args.seed); torch.manual_seed(args.seed)

    print(f"Building WM (lite={args.lite})...", flush=True)
    wm = build_wm(args.seed, lite=args.lite)
    an = build_an(wm)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges", flush=True)
    print(f"State: {wm.compact_output_size(5)}d flat, "
          f"{wm.compact_num_signals()} channels", flush=True)

    # Training domains
    domains = [
        ("FactsQA", FactsQAEnv(difficulty=3)),
        ("TokenMath", TokenMathEnv()),
        ("Category", CategoryMembershipEnv()),
        ("Sequence", SequenceCompletionEnv()),
        ("RoomNav", RoomNavigationEnv()),
        ("RPS", RockPaperScissorsEnv()),
        ("TicTacToe", TicTacToeEnv()),
        ("NumGuess", NumberGuessingEnv()),
        ("CoinPred", CoinPredictionEnv()),
        ("CardWar", CardWarEnv()),
        ("Logic", LogicPuzzleEnv(difficulty=1)),
        ("AdvMath", AdvancedMathEnv(difficulty=1)),
    ]

    # Novelty needs WM ref
    nov = NoveltySearchEnv()
    nov.set_wm(wm)
    domains.insert(4, ("Novelty", nov))

    for name, env in domains:
        t0 = time.time()
        ppo_train(wm, an, env, args.eps, bce_weight=args.bce)
        print(f"  {name:<12} {args.eps} eps ({time.time()-t0:.1f}s)", flush=True)

    # Save checkpoint
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "checkpoints", "leading_model.pt")
    save_checkpoint(ckpt_path, wm, an, metadata={
        "eps_per_domain": args.eps,
        "num_domains": len(domains),
        "domain_names": [n for n, _ in domains],
        "seed": args.seed,
        "bce_weight": args.bce,
        "num_signals": wm.compact_num_signals(),
        "state_size": wm.compact_output_size(5),
        "wm_nodes": diag["total_nodes"],
        "wm_edges": diag["total_edges"],
    })

    total = time.time() - start
    print(f"\nSaved to {ckpt_path}", flush=True)
    print(f"Total time: {total:.1f}s ({total/60:.1f}min)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", type=int, default=100,
                        help="Training episodes per domain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lite", action="store_true",
                        help="Use smaller WM (facts only, ~180 nodes) for faster training")
    parser.add_argument("--bce", type=float, default=0.5,
                        help="BCE confidence loss weight (0 = disabled)")
    args = parser.parse_args()
    main(args)
