"""
Train the leading model and save a checkpoint.

Trains WM (pre-teach + domain vocab) + AN (PPO + BCE confidence)
across all domains using INTERLEAVED training and saves to
checkpoints/leading_model.pt.

Interleaved training collects experiences from ALL domains each round
and updates on the combined batch — prevents catastrophic forgetting
that occurs with sequential per-domain training.

Training uses a minimal WM (~346 nodes) for speed. Benchmarks swap
in the full leading WM (45K+ nodes) for evaluation.

Usage:
    python3 -u scripts/train_leading_model.py --eps 200
"""

import argparse
import os
import random
import subprocess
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
# NoveltySearchEnv replaced by ExplorationEnv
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
from src.environments.cooperative_acquisition import CooperativeAcquisitionEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.source_evaluation import SourceEvaluationEnv
from src.environments.llama_conversation import LlamaConversationEnv
from src.environments.audio_listen import AudioListenEnv
from src.environments.audio_simon import AudioSimonEnv
from src.environments.audio_pitch import AudioPitchEnv
from src.environments.audio_morse import AudioMorseEnv
from src.tools.audio_tool import AudioTool
from src.environments.reading_comprehension import ReadingComprehensionEnv
from src.environments.literary_understanding import LiteraryUnderstandingEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.exploration import ExplorationEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.data_generators.equivalence_generator import (
    generate_equivalence_chains, generate_proof_sequences,
    generate_property_sequences
)


LEADING_WM_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "checkpoints", "leading_wm.pt")


def build_wm(seed=42):
    """Build a minimal training WM from teaching data (~346 nodes).

    Training uses a small WM for speed. Benchmarks swap in the full
    leading WM (45K+ nodes) for evaluation.
    """
    random.seed(seed)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    data = list(starter_library("standard")) + list(facts_starter_library("standard"))
    data += generate_equivalence_chains(500, difficulty=2, max_val=20)
    data += generate_proof_sequences(500, max_val=20, ops=["+", "-", "*"])
    data += generate_property_sequences(max_val=20, count=100)
    random.shuffle(data)
    wm.pre_teach(data, verbose=False)
    return wm


def build_an(wm):
    return TransformerActionNetwork(
        input_size=wm.compact_output_size(5), num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        context_size=wm.compact_context_size(),
        num_signals=wm.compact_num_signals(),
        component_splits=wm.compact_component_splits())


def _get_novelty_target(wm):
    """Get cached per-option novelty targets from WM.

    Computed inside get_compact_state_structured BEFORE control token
    zeroing, so control tokens get their real WM familiarity values.
    """
    return getattr(wm, '_last_novelty_targets', None)


def collect_episodes(wm, an, env, batch_size=5):
    """Collect a batch of episodes using structured (ctx, opts) format.

    Returns list of per-step tuples:
        (ctx, opts, action, lp, adv, ret, correct, novelty_target_or_None).
    Steps may have different option counts — handled by group-by-width batching.

    Content selection steps (from submit's internal forward pass) are captured
    as additional training steps so the AN gets gradient signal on WHICH content
    to select, not just that submitting is good.
    """
    all_steps = []
    for _ in range(batch_size):
        ctxs, opts_list, actions, lps, vals, rews, corrects, nov_targets = \
            [], [], [], [], [], [], [], []
        # Track content selection steps injected after their parent submit
        content_steps = []  # (insert_after_idx, ctx, opts, action, lp, val)
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, value = an((ctx_t, opt_t))
                dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
                action = dist.sample()
            ctxs.append(ctx_t.clone())
            opts_list.append(opt_t.clone() if opt_t is not None else opt_t)
            actions.append(action.item())
            lps.append(dist.log_prob(action).item())
            vals.append(value.item())
            nov_targets.append(_get_novelty_target(wm))
            obs, reward, done, info = env.step(action.item())
            rews.append(reward)
            corrects.append(1.0 if info.get("correct", False) else 0.0)

            # Capture content selection as a trainable step
            if "_content_ctx" in info and "_content_opts" in info:
                c_ctx = info["_content_ctx"]
                c_opts = info["_content_opts"]
                c_correct = info.get("_content_correct_idx", 0)
                # Run a proper forward pass to get log_prob for the selected action
                with torch.no_grad():
                    c_logits, c_value = an((c_ctx, c_opts))
                    c_dist = torch.distributions.Categorical(
                        F.softmax(c_logits, dim=-1))
                    c_action = c_logits.argmax().item()  # deterministic (matches _do_submit)
                    c_lp = c_dist.log_prob(torch.tensor(c_action)).item()
                step_idx = len(rews) - 1  # index of the submit step
                content_steps.append((step_idx, c_ctx, c_opts, c_action,
                                      c_lp, c_value.item(), c_correct))

        if not rews:
            continue

        # Insert content selection steps — they share reward/value with their
        # parent submit step but train the AN on content discrimination
        for insert_idx, c_ctx, c_opts, c_action, c_lp, c_val, c_correct_idx in reversed(content_steps):
            # Content step gets same reward as the submit that triggered it
            c_reward = rews[insert_idx]
            c_correct_flag = 1.0 if c_action == c_correct_idx else 0.0
            # Insert after the submit step
            pos = insert_idx + 1
            ctxs.insert(pos, c_ctx)
            opts_list.insert(pos, c_opts)
            actions.insert(pos, c_action)
            lps.insert(pos, c_lp)
            vals.insert(pos, c_val)
            rews.insert(pos, c_reward)
            corrects.insert(pos, c_correct_flag)
            nov_targets.insert(pos, None)  # no novelty target for content steps

        gae, nv = 0.0, 0.0; advs, rets = [], []
        for t in reversed(range(len(rews))):
            delta = rews[t] + 0.99 * nv - vals[t]
            gae = delta + 0.99 * 0.95 * gae
            advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
        for t in range(len(rews)):
            all_steps.append((ctxs[t], opts_list[t], actions[t],
                              lps[t], advs[t], rets[t], corrects[t],
                              nov_targets[t]))
    return all_steps


def ppo_update(an, all_steps, optimizer, bce_weight=0.5, entropy_coeff=0.05,
               novelty_coeff=0.3):
    """PPO + BCE + novelty MSE update with group-by-width batching.

    all_steps: list of (ctx, opts, action, lp, adv, ret, correct, nov_target) tuples.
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
            novelty_pred = an.last_novelty
            dist = torch.distributions.Categorical(F.softmax(logits, dim=-1))
            nlp = dist.log_prob(act_batch)
            ratio = torch.exp(nlp - olp_batch)

            ppo_loss = (-torch.min(ratio * adv_batch,
                                  torch.clamp(ratio, 0.8, 1.2) * adv_batch).mean()
                        + 0.5 * F.smooth_l1_loss(v, ret_batch)
                        - entropy_coeff * dist.entropy().mean())
            mean_conf = conf.mean(dim=-1) if conf.dim() > 1 else conf
            bce_loss = F.binary_cross_entropy(mean_conf, corr_batch)
            batch_loss = ppo_loss + bce_weight * bce_loss

            # Novelty head MSE: train on channel-derived targets
            if novelty_pred.dim() > 1 and novelty_pred.shape[1] == width:
                nov_preds = []
                nov_targs = []
                for bi, s in enumerate(steps):
                    nt = s[7]  # novelty_target or None
                    if nt is not None and nt.shape[0] == width:
                        nov_preds.append(novelty_pred[bi])
                        nov_targs.append(nt)
                if nov_preds:
                    pred_t = torch.stack(nov_preds)
                    targ_t = torch.stack(nov_targs)
                    nov_loss = F.mse_loss(pred_t, targ_t)
                    batch_loss = batch_loss + novelty_coeff * nov_loss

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

    log("Building training WM...")
    wm = build_wm(args.seed)
    an = build_an(wm)
    diag = wm.get_diagnostics()
    log(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges (training WM)")
    log(f"State: {wm.compact_output_size(5)}d flat, "
        f"{wm.compact_num_signals()} channels")

    log("Creating training domains...")
    domains = []

    # NoveltySearch replaced by ExplorationEnv (ControlEnv-based, in TIER_1)

    # Game/binary envs (ControlEnv — need set_tools)
    room_nav = RoomNavigationEnv()
    room_nav.set_tools(wm, an=an)
    domains.append(("RoomNav", room_nav))

    rps = RockPaperScissorsEnv()
    rps.set_tools(wm, an=an)
    domains.append(("RPS", rps))

    ttt = TicTacToeEnv()
    ttt.set_tools(wm, an=an)
    domains.append(("TicTacToe", ttt))

    num_guess = NumberGuessingEnv()
    num_guess.set_tools(wm, an=an)
    domains.append(("NumGuess", num_guess))

    coin_pred = CoinPredictionEnv()
    coin_pred.set_tools(wm, an=an)
    domains.append(("CoinPred", coin_pred))

    card_war = CardWarEnv()
    card_war.set_tools(wm, an=an)
    domains.append(("CardWar", card_war))

    # MC envs (ControlEnv — need set_tools)
    token_math = TokenMathEnv(difficulty=2)
    token_math.set_tools(wm, an=an)
    domains.append(("TokenMath", token_math))

    topic_cont = TopicContinuationEnv(difficulty=1)
    topic_cont.set_tools(wm, an=an)
    domains.append(("TopicCont", topic_cont))

    logic = LogicPuzzleEnv(difficulty=1)
    logic.set_tools(wm, an=an)
    domains.append(("Logic", logic))

    adv_math = AdvancedMathEnv(difficulty=3)
    adv_math.set_tools(wm, an=an)
    domains.append(("AdvMath", adv_math))

    gap_detect = GapDetectionEnv(difficulty=3)
    gap_detect.set_tools(wm, an=an)
    domains.append(("GapDetect", gap_detect))

    kinship = KinshipReasoningEnv(difficulty=3, rounds=30)
    kinship.set_tools(wm, an=an)
    domains.append(("Kinship", kinship))

    # Cooperative acquisition needs WM + AN for confidence-weighted absorb
    coop = CooperativeAcquisitionEnv(max_rounds=20)
    coop.set_tools(wm, an=an)
    domains.append(("CoopAcq", coop))

    # Source evaluation needs WM + AN for confidence-weighted absorb
    src_eval = SourceEvaluationEnv(difficulty=2, rounds=30)
    src_eval.set_tools(wm, an=an)
    domains.append(("SourceEval", src_eval))

    # MC environments (ControlEnv subclasses — need WM for retrieve + control tokens)
    facts_qa = FactsQAEnv(difficulty=3)
    facts_qa.set_tools(wm, an=an)
    domains.append(("FactsQA", facts_qa))
    cat_mem = CategoryMembershipEnv(difficulty=2)
    cat_mem.set_tools(wm, an=an)
    domains.append(("Category", cat_mem))
    seq_comp = SequenceCompletionEnv(difficulty=2)
    seq_comp.set_tools(wm, an=an)
    domains.append(("Sequence", seq_comp))
    calib = ConfidenceCalibrationEnv(difficulty=2)
    calib.set_tools(wm, an=an)
    domains.append(("Calibration", calib))
    text_pred = TextPredictionEnv(difficulty=2)
    text_pred.set_tools(wm, an=an)
    domains.append(("TextPred", text_pred))

    # Literary curriculum environments
    read_comp = ReadingComprehensionEnv(difficulty=1, max_rounds=20)
    read_comp.set_tools(wm, an=an)
    domains.append(("ReadComp", read_comp))
    lit_und = LiteraryUnderstandingEnv(difficulty=1, max_rounds=20)
    lit_und.set_tools(wm, an=an)
    domains.append(("LitUnd", lit_und))

    # Signal recognition — pure AN pattern detection (no WM needed)
    signal = SignalRecognitionEnv(difficulty=2, max_rounds=20)
    signal.set_tools(wm, an=an)
    domains.append(("Signal", signal))

    # Exploration — foundational novelty-seeking behavior
    explore = ExplorationEnv(max_steps=20)
    explore.set_tools(wm, an=an)
    domains.append(("Exploration", explore))

    # Equivalence proof — d1 (direct) and d2 (one-hop)
    equiv_d1 = EquivalenceProofEnv(difficulty=1, max_rounds=30, max_steps_per_round=4)
    equiv_d1.set_tools(wm, an=an)
    domains.append(("EquivD1", equiv_d1))
    equiv_d2 = EquivalenceProofEnv(difficulty=2, max_rounds=20, max_steps_per_round=6)
    equiv_d2.set_tools(wm, an=an)
    domains.append(("EquivD2", equiv_d2))

    log(f"  Base domains: {len(domains)}")
    # Audio domains (ControlEnv — need WM + AN for submit-based content selection)
    al = AudioListenEnv(difficulty=1, rounds=20)
    al.set_tools(wm, an=an)
    domains.append(("AudioListen", al))
    asim = AudioSimonEnv(difficulty=1, rounds=15)
    asim.set_tools(wm, an=an)
    domains.append(("AudioSimon", asim))
    ap = AudioPitchEnv(difficulty=1, rounds=20)
    ap.set_tools(wm, an=an)
    domains.append(("AudioPitch", ap))
    am = AudioMorseEnv(difficulty=1, rounds=15)
    am.set_tools(wm, an=an)
    domains.append(("AudioMorse", am))

    log(f"  +Audio domains: {len(domains)}")
    # TextProduction needs WM + TextGen
    # Try loading TextGen from existing checkpoint first
    tg = None
    leading_ckpt_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpoints", "leading_model.pt")
    if os.path.exists(leading_ckpt_path):
        try:
            ckpt_data = torch.load(leading_ckpt_path, weights_only=False, map_location="cpu")
            if "textgen" in ckpt_data:
                from src.tools.text_gen import TextGenTool as TGLoad
                tg_cfg = ckpt_data["textgen"].get("config", {})
                tg = TGLoad(
                    embed_dim=tg_cfg.get("embed_dim", 128),
                    hidden_dim=tg_cfg.get("hidden_dim", 256),
                    num_layers=tg_cfg.get("num_layers", 2))
                tg.load_state_dict(ckpt_data["textgen"])
                log(f"TextGen loaded from checkpoint: vocab={len(tg.token_to_id)}, "
                    f"trained={tg._trained}")
            del ckpt_data
        except Exception as e:
            log(f"Failed to load TextGen from checkpoint: {e}")
            tg = None

    # If no checkpoint TextGen, train from scratch
    if tg is None:
        log("Loading corpus for TextGen training...")
        corpus = load_corpus()
        sequences = corpus.get("sequences", [])
        if sequences:
            stats = corpus_stats(corpus)
            log(f"TextGen corpus: {stats['sequences']} seqs, "
                f"{stats['total_tokens']} tokens")
            tg = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
            tg.build_vocab(sequences)
            for token in wm.vocab:
                if token not in tg.token_to_id:
                    tg.token_to_id[token] = len(tg.token_to_id)
            tg.id_to_token = {v: k for k, v in tg.token_to_id.items()}
            tg_stats = tg.train(sequences, epochs=50, lr=1e-3, batch_size=64,
                                 max_seq_len=50, verbose=True)
            log(f"TextGen trained: loss={tg_stats['final_loss']:.4f}, "
                f"vocab={len(tg.token_to_id)}")

    log("Loading corpus...")
    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    if tg is not None and sequences:
        tp = TextProductionEnv(max_rounds=20)
        tp.set_tools(wm, tg, an=an)
        domains.append(("TextProd", tp))
        li = LlamaInteractionEnv(max_rounds=10)
        li.set_tools(wm, tg, an=an)
        domains.append(("LlamaInt", li))
        fg = FactsGenEnv(difficulty=3, max_rounds=10)
        fg.set_tools(wm, tg, an=an)
        domains.append(("FactsGen", fg))
        tr = TextReviewEnv(max_rounds=10)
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
            # Leading WM already has all corpus data absorbed — skip re-absorption
            log(f"TextFidelity: {len(known_articles)} known + "
                f"{len(unknown_articles)} unknown articles")
            fidelity_articles = {"known": known_articles, "unknown": unknown_articles}
        else:
            fidelity_articles = None
            log("Not enough long sequences for TextFidelity")
    else:
        log("No TextGen or corpus — skipping TextGen-dependent domains")
        fidelity_articles = None

    # Interleaved training: collect from all domains each round, update together.
    # Prevents catastrophic forgetting from sequential domain training.
    batch_size = 5
    num_rounds = args.eps // batch_size
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_rounds, eta_min=1e-5)

    # ── Global control token scaffold reduction ──
    # Applied to ALL ControlEnv domains. The AN learns one control at a time.
    # Phase 1: optionState only — learn content selection workflow
    # Phase 2: + retrieve — learn to enrich context before selecting
    # Phase 3: + generate, submit — generative envs come alive
    # Phase 4: all controls (review, absorb, skip)
    if args.no_scaffold:
        CONTROL_PHASES = [(0.00, None)]  # all controls from start
    else:
        CONTROL_PHASES = [
            # Phase 0: optionState + submit + queries
            # optionState loads content, submit selects via confidence
            # Queries enrich context before submit for higher accuracy
            (0.00, {"optionState", "submit", "query_direct", "query_compare", "query_sequence"}),
            # Phase 1: + retrieve — WM neighbor enrichment
            (0.33, {"optionState", "submit", "query_direct", "query_compare", "query_sequence",
                    "retrieve"}),
            # Phase 2: + generate — generative envs come alive
            (0.55, {"optionState", "submit", "query_direct", "query_compare", "query_sequence",
                    "retrieve", "generate"}),
            # Phase 3: all controls
            (0.75, None),
        ]
    current_control_phase = -1

    # ── Domain tier expansion ──
    # Tier 1: Core MC — learn basic content selection
    # Tier 2: + remaining MC/games — broader skill transfer
    # Tier 3: + generative — TextGen-dependent envs
    # Tier 4: + all remaining (audio, cooperative, novelty)
    TIER_1 = {"FactsQA", "Category", "Sequence", "TokenMath", "Calibration", "Signal", "Exploration", "EquivD1"}
    TIER_2 = {"GapDetect", "TopicCont", "Kinship", "Logic", "AdvMath",
              "ReadComp", "LitUnd", "RoomNav", "RPS", "TicTacToe",
              "NumGuess", "CoinPred", "CardWar", "TextPred", "SourceEval", "EquivD2"}
    TIER_3 = {"TextProd", "LlamaInt", "FactsGen", "TextReview", "MathGen"}
    TIER_4 = {"AudioListen", "AudioSimon", "AudioPitch", "AudioMorse",
              "CoopAcq"}
    ALL_TIERS = TIER_1 | TIER_2 | TIER_3 | TIER_4
    if args.no_scaffold:
        DOMAIN_TIERS = [(0.00, ALL_TIERS)]  # all domains from start
    else:
        DOMAIN_TIERS = [
            (0.00, TIER_1),
            (0.25, TIER_1 | TIER_2),
            (0.50, TIER_1 | TIER_2 | TIER_3),
            (0.75, ALL_TIERS),
        ]
    current_domain_tier = -1

    # TextFidelity internal phasing (complexity, not controls — controls come from global phase)
    fidelity_phases = [
        (0.00, dict(context_len=5, predict_len=3, max_steps=10)),
        (0.30, dict(context_len=8, predict_len=5, max_steps=15)),
        (0.60, dict(context_len=8, predict_len=5, max_steps=20)),
        (0.85, dict(context_len=10, predict_len=5, max_steps=25)),
    ]
    fidelity_env = None
    fidelity_phase_idx = -1

    def make_fidelity_env(phase_kw):
        env = TextFidelityEnv(
            articles_known=fidelity_articles["known"],
            articles_unknown=fidelity_articles["unknown"],
            **phase_kw)
        env.set_tools(wm, tg, an=an)
        return env

    # LlamaConversation internal phasing (complexity, not controls)
    llama_phases = [
        (0.00, dict(max_exchanges=3, max_steps=15, auto_submit_len=8)),
        (0.30, dict(max_exchanges=3, max_steps=20, auto_submit_len=12)),
        (0.60, dict(max_exchanges=3, max_steps=20, auto_submit_len=12)),
        (0.85, dict(max_exchanges=3, max_steps=25, auto_submit_len=15)),
    ]
    llama_env = None
    llama_phase_idx = -1

    def make_llama_env(phase_kw):
        env = LlamaConversationEnv(**phase_kw)
        env.set_tools(wm, tg, an=an)
        return env

    # Collect all ControlEnv instances for global control phase updates
    all_control_envs = []
    for name, env in domains:
        if hasattr(env, '_enabled_controls'):
            all_control_envs.append(env)

    def apply_control_phase(controls_set):
        """Set _enabled_controls on all ControlEnv instances."""
        for env in all_control_envs:
            env._enabled_controls = set(controls_set) if controls_set is not None else None
        if fidelity_env and hasattr(fidelity_env, '_enabled_controls'):
            fidelity_env._enabled_controls = set(controls_set) if controls_set is not None else None
        if llama_env and hasattr(llama_env, '_enabled_controls'):
            llama_env._enabled_controls = set(controls_set) if controls_set is not None else None

    # ── Channel attenuation ──
    ATTENUATION_FLOOR = args.channel_floor

    log(f"\nProgressive training: {num_rounds} rounds × {batch_size} eps/domain")
    log(f"  Control phases: optionState → +queries → +retrieve → +generate/submit → all")
    log(f"  Domain tiers: {len(TIER_1)} core → +{len(TIER_2)} expanded → "
        f"+{len(TIER_3)} generative → +{len(TIER_4)} all")

    log(f"  Channel attenuation floor: {ATTENUATION_FLOOR:.0%}")
    log(f"  Total domains: {len(domains)}")

    for round_i in range(num_rounds):
        progress = round_i / max(num_rounds, 1)

        # ── Update global control phase ──
        new_ctrl_phase = 0
        for pi, (threshold, _) in enumerate(CONTROL_PHASES):
            if progress >= threshold:
                new_ctrl_phase = pi
        if new_ctrl_phase != current_control_phase:
            current_control_phase = new_ctrl_phase
            _, ctrl_set = CONTROL_PHASES[current_control_phase]
            apply_control_phase(ctrl_set)
            ctrl_str = "ALL" if ctrl_set is None else ", ".join(sorted(ctrl_set))
            log(f"  Control phase {current_control_phase}: [{ctrl_str}]")

        # ── Update domain tier ──
        new_tier = 0
        for ti, (threshold, _) in enumerate(DOMAIN_TIERS):
            if progress >= threshold:
                new_tier = ti
        if new_tier != current_domain_tier:
            current_domain_tier = new_tier
            _, active_names = DOMAIN_TIERS[current_domain_tier]
            log(f"  Domain tier {current_domain_tier}: {len(active_names)} domains active")

        # ── Update fidelity phase if needed ──
        if fidelity_articles and tg:
            new_phase = 0
            for pi, (threshold, _) in enumerate(fidelity_phases):
                if progress >= threshold:
                    new_phase = pi
            if new_phase != fidelity_phase_idx:
                fidelity_phase_idx = new_phase
                _, phase_kw = fidelity_phases[fidelity_phase_idx]
                fidelity_env = make_fidelity_env(dict(phase_kw))
                # Register with global control phase system
                if fidelity_env not in all_control_envs:
                    all_control_envs.append(fidelity_env)
                _, ctrl_set = CONTROL_PHASES[current_control_phase]
                if hasattr(fidelity_env, '_enabled_controls'):
                    fidelity_env._enabled_controls = set(ctrl_set) if ctrl_set is not None else None
                log(f"  Fidelity phase {fidelity_phase_idx}: "
                    f"pred={phase_kw['predict_len']}")

        # ── Update Llama conversation phase if needed ──
        if args.with_llama and tg:
            new_phase = 0
            for pi, (threshold, _) in enumerate(llama_phases):
                if progress >= threshold:
                    new_phase = pi
            if new_phase != llama_phase_idx:
                llama_phase_idx = new_phase
                _, phase_kw = llama_phases[llama_phase_idx]
                llama_env = make_llama_env(phase_kw)
                if llama_env not in all_control_envs:
                    all_control_envs.append(llama_env)
                _, ctrl_set = CONTROL_PHASES[current_control_phase]
                if hasattr(llama_env, '_enabled_controls'):
                    llama_env._enabled_controls = set(ctrl_set) if ctrl_set is not None else None
                log(f"  Llama phase {llama_phase_idx}: "
                    f"auto_submit={phase_kw['auto_submit_len']}")

        # ── Channel attenuation ──
        # Channels are zeroed from the start. The AN must learn to call
        # query tokens (available from Phase 3) to get any channel signal.
        wm.set_channel_attenuation(ATTENUATION_FLOOR)

        # ── Collect episodes from active domains ──
        all_steps = []
        _, active_names = DOMAIN_TIERS[current_domain_tier]

        for name, env in domains:
            if name in active_names:
                steps = collect_episodes(wm, an, env, batch_size=batch_size)
                all_steps.extend(steps)

        # Add fidelity episodes (tier 3+ — generative env)
        if fidelity_env and current_domain_tier >= 2:
            steps = collect_episodes(wm, an, fidelity_env, batch_size=batch_size)
            all_steps.extend(steps)

        # Add Llama conversation episodes (tier 3+)
        if llama_env and current_domain_tier >= 2:
            steps = collect_episodes(wm, an, llama_env, batch_size=batch_size)
            all_steps.extend(steps)

        # Entropy coefficient: high early (exploration), low late (exploitation)
        # 0.15 at start → 0.05 by 50% training → 0.03 at end
        if progress < 0.5:
            ent_coeff = 0.15 - 0.2 * progress  # 0.15 → 0.05
        else:
            ent_coeff = 0.05 - 0.04 * (progress - 0.5)  # 0.05 → 0.03
        ppo_update(an, all_steps, optimizer, bce_weight=args.bce,
                   entropy_coeff=ent_coeff)
        scheduler.step()

        if (round_i + 1) % max(1, num_rounds // 5) == 0:
            elapsed = time.time() - start
            extra = []
            if wm._channel_attenuation < 1.0:
                extra.append(f"ch={wm._channel_attenuation:.2f}")
            extra.append(f"ent={ent_coeff:.3f}")
            extra.append(f"lr={optimizer.param_groups[0]['lr']:.6f}")
            extra_str = f" [{', '.join(extra)}]" if extra else ""
            log(f"  Round {round_i+1}/{num_rounds} ({elapsed:.0f}s){extra_str}")

    total_domains = len(domains) + (1 if fidelity_env else 0) + (1 if llama_env else 0)
    log(f"  Training complete: {total_domains} domains × {args.eps} eps")

    # Save checkpoint
    ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             "checkpoints", "leading_model.pt")
    extra_domains = (["TextFidelity"] if fidelity_env else []) + (["LlamaConv"] if llama_env else [])
    save_checkpoint(ckpt_path, wm, an, textgen=tg, metadata={
        "eps_per_domain": args.eps,
        "num_domains": len(domains) + len(extra_domains),
        "domain_names": [n for n, _ in domains] + extra_domains,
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

    # Run MSI + CLS benchmarks after training (unless --no-benchmark)
    if not args.no_benchmark:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tag = f"auto-{args.eps}eps-{len(domains)}dom"

        log(f"\n{'='*60}")
        log(f"Running post-training benchmarks...")
        log(f"{'='*60}")

        # MSI benchmark sweep (moderate WM for faster post-training feedback)
        log("\n--- MSI Benchmark Sweep ---")
        msi_cmd = [sys.executable, "-u", "-m", "experiments.benchmark_sweep",
                   "--tag", tag, "--wm-scale", "moderate"]
        msi_result = subprocess.run(msi_cmd, cwd=project_root,
                                    capture_output=False, text=True)
        if msi_result.returncode != 0:
            log(f"WARNING: MSI benchmark exited with code {msi_result.returncode}")

        # CLS measurement
        log("\n--- CLS Measurement ---")
        cls_cmd = [sys.executable, "-u", "scripts/measure_cls.py"]
        cls_result = subprocess.run(cls_cmd, cwd=project_root,
                                    capture_output=False, text=True)
        if cls_result.returncode != 0:
            log(f"WARNING: CLS measurement exited with code {cls_result.returncode}")

        log(f"\nBenchmarks complete. Total wall time: "
            f"{(time.time() - start):.1f}s ({(time.time() - start)/60:.1f}min)")
    else:
        log("Skipping benchmarks (--no-benchmark)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", type=int, default=100,
                        help="Training episodes per domain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-scaffold", action="store_true",
                        help="Disable progressive control/domain scaffolding "
                             "(all controls and domains from round 1)")
    parser.add_argument("--bce", type=float, default=0.5,
                        help="BCE confidence loss weight (0 = disabled)")
    parser.add_argument("--no-benchmark", action="store_true",
                        help="Skip MSI+CLS benchmarks after training")
    parser.add_argument("--with-llama", action="store_true",
                        help="Include LlamaConversation domain (requires live ollama)")
    parser.add_argument("--channel-floor", type=float, default=0.0,
                        help="Channel attenuation floor (1.0=no attenuation, "
                             "0.0=fully zeroed by end). Ramps from 1.0 at "
                             "Phase 3 to this value. Default 0.0 = AN must "
                             "use query tokens for all channel signal.")
    args = parser.parse_args()
    main(args)
