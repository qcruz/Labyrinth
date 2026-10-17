"""
Train the leading model and save a checkpoint.

Trains WM (pre-teach + domain vocab) + AN (PPO + BCE confidence)
across all domains using INTERLEAVED training and saves to
checkpoints/leading_model.pt.

Interleaved training collects experiences from ALL domains each round
and updates on the combined batch — prevents catastrophic forgetting
that occurs with sequential per-domain training.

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

# Progress log — written directly with open/flush to avoid pipe buffering
PROGRESS_LOG = "/tmp/training_progress.log"

def log(msg):
    """Print and write to progress log with guaranteed flush."""
    print(msg, flush=True)
    with open(PROGRESS_LOG, "a") as f:
        f.write(msg + "\n")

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
from src.environments.text_production import TextProductionEnv
from src.environments.llama_interaction import LlamaInteractionEnv
from src.environments.facts_gen import FactsGenEnv
from src.environments.text_review import TextReviewEnv
from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import load_corpus, corpus_stats
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.text_prediction import TextPredictionEnv
from src.environments.topic_continuation import TopicContinuationEnv, topic_continuation_starter_library
from src.environments.text_fidelity import TextFidelityEnv
from src.environments.math_gen import MathGenEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.audio_listen import AudioListenEnv
from src.environments.audio_simon import AudioSimonEnv
from src.environments.audio_pitch import AudioPitchEnv
from src.environments.audio_morse import AudioMorseEnv
from src.tools.audio_tool import AudioTool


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

    # Topic continuation teaching data
    for seq in topic_continuation_starter_library("standard"):
        wm.observe_sequence(seq)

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
        ["solve", "x", "=", "equation", "answer"],
        ["percent", "of", "fraction", "equals"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    # Review/confidence vocabulary
    for seq in [
        ["confidence:", "low"], ["confidence:", "medium"], ["confidence:", "high"],
        ["output:", "accept", "regenerate"],
    ]:
        wm.observe_sequence(seq)

    # Audio vocabulary + training sequences
    audio_tool = AudioTool()
    for token in audio_tool.get_vocab_tokens():
        wm.observe_sequence([token])
    audio_seqs = audio_tool.generate_training_sequences(100)
    for seq in audio_seqs:
        wm.observe_sequence(seq)
    audio_vocab = [
        ["audio", "listen", "silence", "tone"],
        ["audio", "reproduce", "match", "pattern"],
        ["low", "high", "ascending", "descending"],
        ["loud", "soft", "steady", "beep"],
        ["simon", "repeat", "recall", "morse", "decode"],
        ["match", "pitch", "same", "different"],
    ]
    for seq in audio_vocab:
        wm.observe_sequence(seq)

    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def collect_episodes(wm, an, env, batch_size=5):
    """Collect a batch of episodes using structured (ctx, opts) format.

    Returns list of per-step tuples: (ctx, opts, action, lp, adv, ret, correct).
    Steps may have different option counts — handled by group-by-width batching.
    """
    all_steps = []
    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects = \
            [], [], [], [], [], [], []
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone())
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)
        if not rews:
            continue
        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t]))
    return all_steps


def ppo_update(an, all_steps, optimizer, bce_weight=0.5):
    """PPO + BCE update with group-by-width batching for variable options.

    all_steps: list of (ctx, opts, action, lp, adv, ret, correct) tuples.
    Steps are grouped by option count so each group can be batched efficiently.
    """
    if not all_steps:
        return

    # Group steps by option count
    by_width = {}
    for step in all_steps:
        n = step[1].shape[0]  # num options
        by_width.setdefault(n, []).append(step)

    # Normalize advantages globally
    all_advs = torch.tensor([s[4] for s in all_steps])
    adv_mean, adv_std = all_advs.mean(), all_advs.std() + 1e-8

    for _ in range(4):
        total_loss = torch.tensor(0.0)
        total_steps = 0

        for width, steps in by_width.items():
            ctx_batch = torch.stack([s[0] for s in steps])
            opt_batch = torch.stack([s[1] for s in steps])
            act_batch = torch.tensor([s[2] for s in steps], dtype=torch.long)
            olp_batch = torch.tensor([s[3] for s in steps])
            adv_batch = (torch.tensor([s[4] for s in steps]) - adv_mean) / adv_std
            ret_batch = torch.tensor([s[5] for s in steps])
            corr_batch = torch.tensor([s[6] for s in steps])

            logits, v = an((ctx_batch, opt_batch))
            conf = an.last_confidence
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_batch)
            ratio = torch.exp(nlp - olp_batch)

            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_batch)
                        - 0.05 * dist.entropy().mean())
            bce_loss = F.binary_cross_entropy(conf, corr_batch)
            batch_loss = ppo_loss + bce_weight * bce_loss

            total_loss = total_loss + batch_loss * len(steps)
            total_steps += len(steps)

        if total_steps > 0:
            avg_loss = total_loss / total_steps
            optimizer.zero_grad(); avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()


def main(args):
    # Clear progress log
    with open(PROGRESS_LOG, "w") as f:
        f.write("")
    start = time.time()
    random.seed(args.seed); torch.manual_seed(args.seed)

    log(f"Building WM (lite={args.lite})...")
    wm = build_wm(args.seed, lite=args.lite)
    an = build_an(wm)
    diag = wm.get_diagnostics()
    log(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    log(f"State: {wm.compact_output_size(5)}d flat, "
        f"{wm.compact_num_signals()} channels")

    log("Creating training domains...")
    # Training domains
    domains = [
        ("FactsQA", FactsQAEnv(difficulty=3)),
        ("TokenMath", TokenMathEnv()),
        ("Category", CategoryMembershipEnv()),
        ("Sequence", SequenceCompletionEnv()),
        ("TextPred", TextPredictionEnv(difficulty=1)),
        ("TopicCont", TopicContinuationEnv(difficulty=1)),
        ("RoomNav", RoomNavigationEnv()),
        ("RPS", RockPaperScissorsEnv()),
        ("TicTacToe", TicTacToeEnv()),
        ("NumGuess", NumberGuessingEnv()),
        ("CoinPred", CoinPredictionEnv()),
        ("CardWar", CardWarEnv()),
        ("Logic", LogicPuzzleEnv(difficulty=1)),
        ("AdvMath", AdvancedMathEnv(difficulty=3)),
        ("Calibration", ConfidenceCalibrationEnv(difficulty=1)),
        ("GapDetect", GapDetectionEnv()),
    ]

    # Novelty needs WM ref
    nov = NoveltySearchEnv()
    nov.set_wm(wm)
    domains.insert(4, ("Novelty", nov))

    log(f"  Base domains: {len(domains)}")
    # Audio domains (need WM for token observation)
    al = AudioListenEnv(difficulty=1, rounds=20)
    al.set_tools(wm)
    domains.append(("AudioListen", al))
    asim = AudioSimonEnv(difficulty=1, rounds=15)
    asim.set_tools(wm)
    domains.append(("AudioSimon", asim))
    ap = AudioPitchEnv(difficulty=1, rounds=20)
    ap.set_tools(wm)
    domains.append(("AudioPitch", ap))
    am = AudioMorseEnv(difficulty=1, rounds=15)
    am.set_tools(wm)
    domains.append(("AudioMorse", am))

    log(f"  +Audio domains: {len(domains)}")
    # TextProduction needs WM + TextGen
    log("Loading corpus...")
    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    if sequences:
        stats = corpus_stats(corpus)
        log(f"TextGen corpus: {stats['sequences']} seqs, "
            f"{stats['total_tokens']} tokens")
        tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
        tg.build_vocab(sequences)
        # Ensure WM tokens are in TextGen vocab (so factual tokens aren't UNK)
        for token in wm.vocab:
            if token not in tg.token_to_id:
                tg.token_to_id[token] = len(tg.token_to_id)
        tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}
        tg_stats = tg.train(sequences, epochs=50, lr=1e-3, batch_size=64,
                             max_seq_len=50, verbose=True)
        log(f"TextGen trained: loss={tg_stats['final_loss']:.4f}, "
            f"vocab={len(tg.token_to_id)}")
        tp = TextProductionEnv(max_rounds=20)
        tp.set_tools(wm, tg)
        domains.append(("TextProd", tp))
        li = LlamaInteractionEnv(max_rounds=30)
        li.set_tools(wm, tg)
        domains.append(("LlamaInt", li))
        fg = FactsGenEnv(difficulty=3, max_rounds=30)
        fg.set_tools(wm, tg)
        domains.append(("FactsGen", fg))
        tr = TextReviewEnv(max_rounds=30)
        tr.set_tools(wm, tg, an=an)
        domains.append(("TextReview", tr))
        mg = MathGenEnv(auto_generate=True)
        mg.set_tools(wm, tg)
        domains.append(("MathGen", mg))

        # TextFidelity: split long sequences into known/unknown articles
        long_seqs = [s for s in sequences if len(s) >= 25]
        if len(long_seqs) >= 10:
            rng = random.Random(12345)
            rng.shuffle(long_seqs)
            n = len(long_seqs)
            n_known = int(n * 0.6)
            known_articles = long_seqs[:n_known]
            unknown_articles = long_seqs[n_known:]
            # Absorb known articles into WM
            for seq in known_articles:
                wm.observe_sequence(seq)
            log(f"TextFidelity: {len(known_articles)} known + "
                f"{len(unknown_articles)} unknown articles")
            fidelity_articles = {"known": known_articles, "unknown": unknown_articles}
        else:
            fidelity_articles = None
            log("Not enough long sequences for TextFidelity")
    else:
        log("No TextGen corpus — skipping TextProduction domain")
        tg = None
        fidelity_articles = None

    # Interleaved training: collect from all domains each round, update together.
    # Prevents catastrophic forgetting from sequential domain training.
    batch_size = 5
    num_rounds = args.eps // batch_size
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    # TextFidelity phased curriculum (integrated into interleaved loop)
    # Phase boundaries as fraction of total rounds:
    #   0-25%:  auto_generate, pred=1 (learn submit only)
    #   25-50%: auto_generate, pred=3 (harder predictions, still scaffolded)
    #   50-75%: manual generate, pred=3 (learn generate control)
    #   75-100%: manual generate, pred=5 (scale up)
    fidelity_phases = [
        (0.00, dict(context_len=5, predict_len=1, max_steps=6, max_content_options=4,
                    show_targets=False, show_absorb=False, auto_generate=True)),
        (0.25, dict(context_len=8, predict_len=3, max_steps=10, max_content_options=4,
                    show_targets=False, show_absorb=False, auto_generate=True)),
        (0.50, dict(context_len=8, predict_len=3, max_steps=15, max_content_options=4,
                    show_targets=False, show_absorb=False, auto_generate=False)),
        (0.75, dict(context_len=10, predict_len=5, max_steps=20, max_content_options=6,
                    show_targets=False, show_absorb=True, auto_generate=False)),
    ]
    fidelity_env = None
    fidelity_phase_idx = -1

    def make_fidelity_env(phase_kw):
        env = TextFidelityEnv(
            articles_known=fidelity_articles["known"],
            articles_unknown=fidelity_articles["unknown"],
            **phase_kw)
        env.set_tools(wm, tg)
        return env

    log(f"\nInterleaved training: {num_rounds} rounds × {len(domains)} domains "
        f"× {batch_size} eps = {args.eps} eps/domain")

    for round_i in range(num_rounds):
        # Update fidelity phase if needed
        if fidelity_articles and tg:
            progress = round_i / max(num_rounds, 1)
            new_phase = 0
            for pi, (threshold, _) in enumerate(fidelity_phases):
                if progress >= threshold:
                    new_phase = pi
            if new_phase != fidelity_phase_idx:
                fidelity_phase_idx = new_phase
                _, phase_kw = fidelity_phases[fidelity_phase_idx]
                fidelity_env = make_fidelity_env(phase_kw)
                log(f"  Fidelity phase {fidelity_phase_idx}: "
                    f"pred={phase_kw['predict_len']} "
                    f"auto={'Y' if phase_kw['auto_generate'] else 'N'} "
                    f"absorb={'Y' if phase_kw['show_absorb'] else 'N'}")

        all_steps = []
        for name, env in domains:
            steps = collect_episodes(wm, an, env, batch_size=batch_size)
            all_steps.extend(steps)

        # Add fidelity episodes to the interleaved batch
        if fidelity_env:
            steps = collect_episodes(wm, an, fidelity_env, batch_size=batch_size)
            all_steps.extend(steps)

        ppo_update(an, all_steps, optimizer, bce_weight=args.bce)

        if (round_i + 1) % max(1, num_rounds // 5) == 0:
            elapsed = time.time() - start
            log(f"  Round {round_i+1}/{num_rounds} ({elapsed:.0f}s)")

    log(f"  Training complete: {len(domains)} domains × {args.eps} eps")

    # Save checkpoint
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "checkpoints", "leading_model.pt")
    save_checkpoint(ckpt_path, wm, an, textgen=tg, metadata={
        "eps_per_domain": args.eps,
        "num_domains": len(domains) + (1 if fidelity_env else 0),
        "domain_names": [n for n, _ in domains] + (["TextFidelity"] if fidelity_env else []),
        "seed": args.seed,
        "bce_weight": args.bce,
        "num_signals": wm.compact_num_signals(),
        "state_size": wm.compact_output_size(5),
        "wm_nodes": diag["total_nodes"],
        "wm_edges": diag["total_edges"],
    })

    total = time.time() - start
    log(f"\nSaved to {ckpt_path}")
    log(f"Total time: {total:.1f}s ({total/60:.1f}min)")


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
