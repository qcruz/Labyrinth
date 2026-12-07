#!/usr/bin/env python3
"""Incremental training — 10 epochs per run, saves/resumes.

Supports multiple domains and control sets. Load checkpoint,
change domains/controls, continue training.

Usage: python3 -u scripts/train_incremental.py
       (run repeatedly to add 10 more epochs each time)
"""

import sys, os, time, random, json, torch
import torch.nn.functional as F
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.train_focused import (
    build_wm, build_an, collect_episodes, ppo_update, evaluate, print_eval,
)
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.memory_test import MemoryTestEnv
from src.environments.noise_exploration import NoiseExplorationEnv
from src.environments.text_fidelity import TextFidelityEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.word_relations import WordRelationsEnv
from src.environments.reading_comprehension import ReadingComprehensionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.episodic_recall import EpisodicRecallEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.comedy_relation import ComedyRelationEnv
from src.environments.general_train import GeneralTrainEnv
from src.environments.analogy import AnalogyEnv
from src.environments.text_production import TextProductionEnv
from src.environments.tic_tac_toe import TicTacToeEnv
from src.environments.rock_paper_scissors import RockPaperScissorsEnv
# from src.environments.self_train import SelfTrainEnv        # INACTIVE
# from src.environments.source_evaluation import SourceEvaluationEnv  # INACTIVE
from src.environments.room_navigation import RoomNavigationEnv
# from src.environments.coin_prediction import CoinPredictionEnv  # INACTIVE
from src.environments.card_war import CardWarEnv
from src.environments.pattern_match import PatternMatchEnv
from src.environments.trivia_quiz import TriviaQuizEnv
from src.tools.text_gen import TextGenTool

CKPT_PATH = "checkpoints/incremental_v44_rewhead.pt"
MIGRATE_FROM = ""  # Fresh start
EPOCHS_PER_RUN = 10
SAVE_EVERY = 5           # Save checkpoint every N epochs during long runs
SLEEPSTATE_ENABLED = True
SANDBOX_INTERVAL = 50           # Run sandbox observation every N epochs (0 = disabled)
SANDBOX_MAX_STEPS = 100         # Max steps per sandbox session
USE_SPARSE_WM = False           # Persistent WM — saves/loads from checkpoint
CORPUS_REPLENISH_INTERVAL = 15  # Feed corpus to WM every N epochs
CORPUS_SEQS_PER_REPLENISH = 200  # Random sequences to feed
TEXTGEN_RETRAIN_INTERVAL = 0    # Retrain TextGen every N epochs (0 = disabled)
TEXTGEN_RETRAIN_EPOCHS = 5      # Training epochs per retrain cycle

# ── Configure these between runs ──
ENABLED_CONTROLS = {
    # Core workflow
    "«optionState»", "«submit»", "«generate»",
    "«absorb»",
    # Context enrichment
    "«decompose»", "«rephrase»",
    # Queries
    "«query_direct»", "«query_compare»", "«query_sequence»",
    # Activation manipulation
    "«suppress»", "«dampen»",
    # Signal processing filters
    "«gate»", "«isolate»",
    # Combination controls
    "«contrast»", "«refine»", "«probe»",
    # Text buffer manipulation
    "«writeText»", "«appendText»", "«clearText»",
    # Activation-to-buffer bridge
    "«readActivation»",
    # Edge-aware queries
    "«query_edge»",
    # Spoke signal primitive
    "«converge»",
    # Direct buffer controls
    "«writeTop»",
    "«readFiltered»",
    # Variants (S84)
    "«absorbWeak»",
    "«query_rank»",
    "«writePivot»", "«writeSequence»",
    "«generateConstrained»",
    "«rewind»",
    # Graph algorithm controls (S87)
    "«bridge»", "«cluster»", "«sortByEdge»",
    "«consensus»", "«histogram»",
    # Data-transform controls (S86 A/B test — replacing absorbSelective + sampleBuffer)
    "«equilibrate»", "«spread»",
}
# Shelved controls (S83): skip, focus, sharpen, normalize, scatter
# Shelved controls (S84): retrieve, amplify, sweep, prune, boost
# Shelved controls (S86): absorbSelective, sampleBuffer
#   — bottom 2 by all-time usage (0.2% each). Replaced by equilibrate + spread.
# All domains — 3 random per epoch, no fixed
ALL_DOMAINS = [
    ("FactsQA_lv1", FactsQAEnv, 1),
    ("Category_lv1", CategoryMembershipEnv, 1),
    ("Sequence_lv1", SequenceCompletionEnv, 1),
    ("TokenMath_lv1", TokenMathEnv, 1),
    ("Equiv_lv1", EquivalenceProofEnv, 1),
    ("Kinship_lv1", KinshipReasoningEnv, 1),
    ("GapDetect_lv1", GapDetectionEnv, 1),
    ("Memory_lv1", MemoryTestEnv, 1),
    ("Fidelity_lv1", TextFidelityEnv, 1),
    ("AdvMath_lv1", AdvancedMathEnv, 1),
    ("Logic_lv1", LogicPuzzleEnv, 1),
    ("WikiComp_lv1", WikiCompletionEnv, 1),
    ("WordRel_lv1", WordRelationsEnv, 1),
    ("ReadComp_lv1", ReadingComprehensionEnv, 1),
    ("ConfCal_lv1", ConfidenceCalibrationEnv, 1),
    ("EpiRecall_lv1", EpisodicRecallEnv, 1),
    ("SignalRec_lv1", SignalRecognitionEnv, 1),
    ("Comedy_lv1", ComedyRelationEnv, 1),
    ("GenTrain_lv1", GeneralTrainEnv, 1),
    ("Analogy_lv1", AnalogyEnv, 1),
    # ── New domains (S77) ──
    ("TextProd_lv1", TextProductionEnv, 1),
    ("TicTacToe_lv1", TicTacToeEnv, 1),
    ("RPS_lv1", RockPaperScissorsEnv, 1),
    # ("SelfTrain_lv1", SelfTrainEnv, 1),    # INACTIVE — needs redesign
    # ("SourceEval_lv1", SourceEvaluationEnv, 1),  # INACTIVE — needs redesign
    ("RoomNav_lv1", RoomNavigationEnv, 1),
    # ("CoinPred_lv1", CoinPredictionEnv, 1),  # INACTIVE — no WM signal path
    ("CardWar_lv1", CardWarEnv, 1),
    ("PatMatch_lv1", PatternMatchEnv, 1),
    ("Trivia_lv1", TriviaQuizEnv, 1),
]
DOMAINS_PER_EPOCH = 4
ALWAYS_INCLUDE_GROUPS = set()  # No fixed domains — all rotate equally
ESCALATE_THRESHOLD = 0.30  # Base threshold for D4+ (5 opts). D1-D3 use option-aware thresholds.
DOMAIN_GROUPS = {
    "FactsQA": ["FactsQA_lv1"],
    "Category": ["Category_lv1"],
    "Sequence": ["Sequence_lv1"],
    "TokenMath": ["TokenMath_lv1"],
    "Equiv": ["Equiv_lv1"],
    "Kinship": ["Kinship_lv1"],
    "GapDetect": ["GapDetect_lv1"],
    "Memory": ["Memory_lv1"],
    # "SelfNoise": ["SelfNoise_lv3"],
    "Fidelity": ["Fidelity_lv1"],
    "AdvMath": ["AdvMath_lv1"],
    "Logic": ["Logic_lv1"],
    "WikiComp": ["WikiComp_lv1"],
    # "SelfTrain": ["SelfTrain_lv1"],
    "WordRel": ["WordRel_lv1"],
    "ReadComp": ["ReadComp_lv1"],
    "ConfCal": ["ConfCal_lv1"],
    "EpiRecall": ["EpiRecall_lv1"],
    "SignalRec": ["SignalRec_lv1"],
    # "SourceEval": ["SourceEval_lv1"],
    "Comedy": ["Comedy_lv1"],
    "GenTrain": ["GenTrain_lv1"],
    "Analogy": ["Analogy_lv1"],
    # ── New domains (S77) ──
    "TextProd": ["TextProd_lv1"],
    "TicTacToe": ["TicTacToe_lv1"],
    "RPS": ["RPS_lv1"],
    # "SelfTrain": ["SelfTrain_lv1"],    # INACTIVE — needs redesign
    # "SourceEval": ["SourceEval_lv1"],  # INACTIVE — needs redesign
    "RoomNav": ["RoomNav_lv1"],
    # "CoinPred": ["CoinPred_lv1"],      # INACTIVE — no WM signal path
    "CardWar": ["CardWar_lv1"],
    "PatMatch": ["PatMatch_lv1"],
    "Trivia": ["Trivia_lv1"],
}


HISTORY_PATH = "checkpoints/training_history.json"

def _random_for_diff(d):
    return {1: 0.50, 2: 0.33, 3: 0.25, 4: 0.20}.get(d, 0.20)

def append_history(epoch, running_avgs, episode_counts, domain_levels, domain_controls_snapshot=None, epoch_time_s=None, epoch_accs=None, max_epoch=0, wm_nodes=0, wm_edges=0, perplexity=None, reward_mae=None, reward_corr=None, head_alignment=None, qtype_stats=None, behavior=None):
    """Append a snapshot to the training history JSON file."""
    # Compute PI
    pi_scores = []
    for group, d in domain_levels.items():
        if not isinstance(d, int):
            d = 1
        if d >= 4:
            pi_scores.append(100.0)
        else:
            ra = running_avgs.get(group, 0)
            rand = _random_for_diff(d)
            pp = max(0, (ra - rand)) * 100
            pi_scores.append(min(pp, 100.0))
    pi = sum(pi_scores) / len(pi_scores) if pi_scores else 0

    entry = {
        "epoch": epoch,
        "timestamp": time.time(),
        "pi": round(pi, 2),
        "running_avgs": {g: round(v, 4) for g, v in running_avgs.items()},
        "domain_levels": dict(domain_levels),
        "episode_counts": dict(episode_counts),
    }
    if domain_controls_snapshot:
        entry["controls"] = {g: dict(c) for g, c in domain_controls_snapshot.items() if c}
    if epoch_time_s is not None:
        entry["epoch_time_s"] = round(epoch_time_s, 1)
    if epoch_accs:
        entry["epoch_accs"] = {g: round(v, 4) for g, v in epoch_accs.items()}
    if max_epoch > 0:
        entry["max_epoch"] = max_epoch
    if wm_nodes > 0:
        entry["wm_nodes"] = wm_nodes
        entry["wm_edges"] = wm_edges
    if perplexity is not None:
        entry["perplexity"] = round(perplexity, 4)
    if reward_mae is not None:
        entry["reward_mae"] = round(reward_mae, 4)
    if reward_corr is not None:
        entry["reward_corr"] = round(reward_corr, 4)
    if head_alignment is not None:
        entry["head_alignment"] = head_alignment
    if qtype_stats is not None:
        # Store as {q_type: {attempts, correct, accuracy}}
        entry["qtype_stats"] = {
            qt: {"attempts": att, "correct": cor,
                 "accuracy": round(cor / att, 4) if att > 0 else 0.0}
            for qt, (att, cor) in qtype_stats.items()
        }
    if behavior is not None:
        entry["behavior"] = behavior

    # Load existing history or start fresh
    history = []
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH) as f:
                history = json.load(f)
        except (json.JSONDecodeError, IOError):
            history = []

    # Deduplicate: if last entry has same epoch, replace it instead of appending
    if history and history[-1].get("epoch") == epoch:
        history[-1] = entry
    else:
        history.append(entry)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f)


def replenish_wm(wm, n_seqs=200):
    """Feed random corpus sequences to WM to replenish trimmed edges."""
    import json
    corpus_path = "data/text_corpus/corpus.json"
    if not os.path.exists(corpus_path):
        print("  No corpus found for replenishment")
        return 0
    with open(corpus_path) as f:
        corpus = json.load(f)
    seqs = corpus["sequences"]
    sample = random.sample(seqs, min(n_seqs, len(seqs)))
    before = len(wm._edges)
    for seq in sample:
        wm.observe_sequence(seq)
    after = len(wm._edges)
    print(f"  Replenished WM: fed {len(sample)} seqs, edges {before}→{after} (+{after-before})")
    return after - before


def run_sandbox_observation(wm, an, scoring_an=None, textgen=None, epoch=0,
                            max_steps=100, greedy=False):
    """Run sandbox observation inline and log to sandbox_live.jsonl.

    Called automatically every SANDBOX_INTERVAL epochs after sleepstate.
    Uses the same wm/an already in memory — no checkpoint reload needed.
    Logs step-by-step data for the dashboard sandbox tab.
    """
    from src.environments.sandbox import SandboxEnv
    from src.environments.control_env import CTRL_DISPLAY_NAMES

    log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "logs", "sandbox_live.jsonl")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def write_line(entry):
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # Clear previous and write header
    with open(log_path, "w") as f:
        f.write(json.dumps({"type": "header", "status": "running",
                            "rounds": max_steps, "greedy": greedy,
                            "started": time.time(), "epoch": epoch,
                            "auto": True}) + "\n")

    write_line({"type": "info", "epoch": epoch,
                "wm_nodes": len(wm.vocab), "wm_edges": len(wm._edges)})

    sandbox = SandboxEnv(max_rounds=max_steps, textgen=textgen)
    sandbox.set_tools(wm, textgen=textgen, an=an)
    if scoring_an is not None:
        sandbox._scoring_an = scoring_an

    # Save WM activation state to restore after sandbox
    saved_activation = dict(wm._ctx_activation) if wm._ctx_activation else {}
    saved_dirty = wm._ctx_emb_dirty

    sandbox.reset()
    wm.reset_memory()

    ctx_tokens = sandbox.get_initial_context()
    if ctx_tokens:
        wm.activate_context(ctx_tokens)

    done = False
    t0 = time.time()
    skip_decay = True
    step_num = 0

    while not done and step_num < max_steps:
        if time.time() - t0 > 120:  # 2 min hard limit for auto-run
            write_line({"type": "timeout"})
            break

        tokens = sandbox.get_problem_tokens()
        if tokens:
            wm.observe_tokens(tokens, read_only=True)

        if not skip_decay:
            wm.step_decay_activation()
        skip_decay = False

        ctx_t, opt_t = wm.get_compact_state_activated(sandbox.get_option_tokens())

        with torch.no_grad():
            logits, value = an((ctx_t, opt_t))
            probs = F.softmax(logits, dim=-1)
            if greedy:
                action = probs.argmax().item()
            else:
                action = torch.distributions.Categorical(probs).sample().item()

        conf = getattr(an, 'last_confidence', None)
        conf_val = conf.item() if conf is not None and conf.dim() == 0 else (
            conf.mean().item() if conf is not None else 0.5)
        nov = getattr(an, 'last_novelty', None)
        nov_val = nov.item() if nov is not None and nov.dim() == 0 else (
            nov.mean().item() if nov is not None else 0.5)
        rew_pred = getattr(an, 'last_reward_pred', None)
        if rew_pred is not None and rew_pred.dim() > 0:
            rew_pred_val = rew_pred[action].item()
        else:
            rew_pred_val = rew_pred.item() if rew_pred is not None else 0.0

        familiarity = wm.compute_familiarity()
        chosen_option = sandbox.options[action] if action < len(sandbox.options) else "?"
        display_name = CTRL_DISPLAY_NAMES.get(chosen_option, chosen_option)

        obs, reward, done, info = sandbox.step(action)
        step_num += 1

        text_output = ""
        if info.get("generated_text"):
            text_output = " ".join(info["generated_text"])
        elif info.get("content_selected"):
            text_output = info["content_selected"]

        write_line({
            "type": "step", "step": step_num,
            "round": sandbox.round_num,
            "page": sandbox._current_page,
            "control": display_name,
            "confidence": round(conf_val, 4),
            "novelty": round(nov_val, 4),
            "familiarity": round(familiarity, 4),
            "value": round(value.item(), 4),
            "reward_pred": round(rew_pred_val, 4),
            "reward": round(reward, 4),
            "text_output": text_output,
        })

        if info.get("new_question"):
            new_ctx = sandbox.get_initial_context()
            wm.clear_context_activation()
            wm.activate_context(new_ctx)
            skip_decay = True

    # Write summary
    summary = sandbox._compute_summary()
    elapsed = time.time() - t0
    write_line({
        "type": "summary", "status": "done",
        "control_counts": summary.get("control_counts", {}),
        "page_visits": summary.get("page_visits", {}),
        "absorptions": summary.get("absorptions", 0),
        "game_attempts": summary.get("game_attempts", 0),
        "game_correct": summary.get("game_correct", 0),
        "rounds_completed": summary.get("rounds_completed", 0),
        "total_steps": step_num,
        "elapsed_sec": round(elapsed, 1),
        "epoch": epoch,
    })

    # Restore WM activation state (sandbox shouldn't affect training)
    wm._ctx_activation = saved_activation
    wm._ctx_emb_dirty = saved_dirty
    wm._cached_activation_summary = None
    wm._cached_familiarity = None

    print(f"  Sandbox observation: {step_num} steps, {elapsed:.1f}s, "
          f"controls: {summary.get('control_counts', {})}")
    return step_num


def build_wm_enriched():
    """Build WM with extra data for stuck domains."""
    wm = build_wm()
    # Add kinship teaching sequences (names + relations)
    kinship_env = KinshipReasoningEnv(difficulty=1)
    kinship_seqs = kinship_env.get_teaching_sequences()

    # Primitive equivalence bridges: math-language connections
    equiv_seqs = []
    # Number words to digits
    number_words = [
        ("zero", "0"), ("one", "1"), ("two", "2"), ("three", "3"),
        ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"),
        ("eight", "8"), ("nine", "9"), ("ten", "10"), ("eleven", "11"),
        ("twelve", "12"), ("thirteen", "13"), ("fourteen", "14"),
        ("fifteen", "15"), ("sixteen", "16"), ("seventeen", "17"),
        ("eighteen", "18"), ("nineteen", "19"), ("twenty", "20"),
    ]
    for word, digit in number_words:
        equiv_seqs.append([word, "is", digit])
        equiv_seqs.append([digit, "is", word])
        equiv_seqs.append([word, "=", digit])
    # Operator bridges
    equiv_seqs.append(["plus", "is", "+"])
    equiv_seqs.append(["+", "is", "plus"])
    equiv_seqs.append(["minus", "is", "-"])
    equiv_seqs.append(["-", "is", "minus"])
    equiv_seqs.append(["times", "is", "*"])
    equiv_seqs.append(["*", "is", "times"])
    equiv_seqs.append(["equals", "is", "="])
    equiv_seqs.append(["=", "is", "equals"])
    # Equivalence concept sequences
    for _ in range(20):
        equiv_seqs.append(["equals", "=", "same"])
        equiv_seqs.append(["equal", "equivalent", "="])
        equiv_seqs.append(["not_equal", "different", "!="])
    # Word relations: synonyms, antonyms, definitions
    from src.data_generators.word_relations_generator import generate_word_relations_teaching_set
    word_seqs = generate_word_relations_teaching_set(repetitions=1)

    # Causal/if-then patterns — seed WM with cause→effect associations
    causal_seqs = []
    causal_pairs = [
        # Weather
        ("rain", "wet"), ("rain", "water"), ("water", "wet"),
        ("sun", "warm"), ("sun", "bright"), ("sun", "light"),
        ("cloud", "rain"), ("cloud", "dark"), ("cloud", "cloudy"),
        ("snow", "cold"), ("ice", "cold"), ("frost", "cold"),
        ("wind", "cool"), ("storm", "rain"), ("storm", "wind"),
        # Temperature
        ("heat", "hot"), ("fire", "hot"), ("fire", "burn"),
        ("freeze", "ice"), ("freeze", "cold"), ("cold", "frozen"),
        ("boil", "steam"), ("boil", "hot"), ("melt", "liquid"),
        # Nature
        ("plant", "grow"), ("seed", "plant"), ("light", "grow"),
        ("water", "grow"), ("tree", "wood"), ("flower", "bloom"),
        ("root", "soil"), ("leaf", "green"), ("fruit", "seed"),
        # Physical
        ("push", "move"), ("pull", "move"), ("drop", "fall"),
        ("throw", "fly"), ("cut", "break"), ("mix", "blend"),
        ("open", "enter"), ("close", "shut"), ("build", "create"),
        # Human
        ("study", "learn"), ("practice", "improve"), ("sleep", "rest"),
        ("eat", "energy"), ("exercise", "strong"), ("read", "know"),
        ("teach", "learn"), ("work", "tired"), ("play", "fun"),
    ]
    for cause, effect in causal_pairs:
        causal_seqs.append(["if", cause, "then", effect])
        causal_seqs.append([cause, "causes", effect])
        causal_seqs.append([cause, "leads_to", effect])

    # Sequential ordering data — counting, alphabet, days, months
    seq_order_seqs = []

    # Counting sequences 1-25 (sliding windows of length 3-6)
    numbers = [str(i) for i in range(1, 26)]
    for win in range(3, 7):
        for start in range(len(numbers) - win + 1):
            seq_order_seqs.append(numbers[start:start + win])

    # Even numbers 2-20
    evens = [str(i) for i in range(2, 21, 2)]
    for win in range(3, 6):
        for start in range(len(evens) - win + 1):
            seq_order_seqs.append(evens[start:start + win])

    # Odd numbers 1-19
    odds = [str(i) for i in range(1, 20, 2)]
    for win in range(3, 6):
        for start in range(len(odds) - win + 1):
            seq_order_seqs.append(odds[start:start + win])

    # Alphabet a-z (sliding windows of length 3-6)
    alphabet = [chr(c) for c in range(ord('a'), ord('z') + 1)]
    for win in range(3, 7):
        for start in range(len(alphabet) - win + 1):
            seq_order_seqs.append(alphabet[start:start + win])

    # Days of the week (cyclic windows)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for win in range(3, 6):
        for start in range(len(days)):
            seq_order_seqs.append([days[(start + i) % len(days)] for i in range(win)])

    # Months of the year (cyclic windows)
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    for win in range(3, 6):
        for start in range(len(months)):
            seq_order_seqs.append([months[(start + i) % len(months)] for i in range(win)])

    # Read dashboard feed config to check taxonomy toggle
    _feed_cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "config.json")
    _feed_cfg = {}
    if os.path.exists(_feed_cfg_path):
        try:
            with open(_feed_cfg_path) as _fcf:
                _feed_cfg = json.load(_fcf).get("wm_feed_sources", {})
        except Exception:
            pass
    taxonomy_enabled = _feed_cfg.get("taxonomy", True)

    # Category membership — reinforce taxonomy edges so they survive corpus dilution
    taxonomy_seqs = []
    cat_direct_seqs = []
    if taxonomy_enabled:
        from src.data_generators.facts_generator import (
            generate_facts_teaching_set, CATEGORIES as _CATS,
            CONTINENTS as _CONTS, ELEMENTS as _ELEMS,
        )
        taxonomy_seqs = generate_facts_teaching_set(
            include_geography=False, include_science=False,
            include_taxonomy=True, include_temporal=False, repetitions=5)
        # Also add direct category→member pairs without relation tokens
        # so the WM has strong direct edges (e.g., fruit→apple)
        for cat, members in _CATS.items():
            for member in members:
                cat_direct_seqs.append([cat, member])
                cat_direct_seqs.append([member, cat])
        for continent, countries in _CONTS.items():
            for country in countries:
                cat_direct_seqs.append([continent, country])
                cat_direct_seqs.append([country, continent])
        state_groups: dict[str, list[str]] = {}
        for elem, props in _ELEMS.items():
            state_groups.setdefault(props["state"], []).append(elem)
        for state, elems in state_groups.items():
            for elem in elems:
                cat_direct_seqs.append([state, elem])
                cat_direct_seqs.append([elem, state])
        # Repeat direct pairs to build strong edges
        cat_direct_seqs = cat_direct_seqs * 5
        print(f"  Taxonomy feed: {len(taxonomy_seqs)} taxonomy + {len(cat_direct_seqs)} direct pairs")
    else:
        print("  Taxonomy feed: DISABLED (dashboard toggle)")

    wm.pre_teach(kinship_seqs + equiv_seqs + word_seqs + causal_seqs + seq_order_seqs + taxonomy_seqs + cat_direct_seqs, verbose=False)

    # Feed corpus sample so corpus-based domains (WikiComp, GenTrain,
    # ReadComp) have WM signal from the start
    corpus_path = "data/text_corpus/corpus.json"
    if os.path.exists(corpus_path):
        import json as _json
        with open(corpus_path) as f:
            corpus = _json.load(f)
        seqs = corpus.get("sequences", [])
        sample = random.sample(seqs, min(500, len(seqs)))
        for seq in sample:
            wm.observe_sequence(seq)
        print(f"  Corpus seed: fed {len(sample)} sequences")

    diag = wm.get_diagnostics()
    print(f"  Enriched WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated domain groups to train (e.g. AdvMath,Memory)")
    parser.add_argument("--epochs", type=int, default=0,
                        help="Override epochs per run (0 = use EPOCHS_PER_RUN)")
    parser.add_argument("--max-epoch", type=int, default=0,
                        help="Stop training at this absolute epoch number (0 = no limit)")
    parser.add_argument("--eval", action="store_true")
    cli_args = parser.parse_args()

    if cli_args.only:
        only_groups = set(cli_args.only.split(","))
        global ALL_DOMAINS, DOMAIN_GROUPS, ALWAYS_INCLUDE_GROUPS, DOMAINS_PER_EPOCH
        ALL_DOMAINS = [(n, c, d) for n, c, d in ALL_DOMAINS
                       if n.rsplit("_", 1)[0] in only_groups]
        DOMAIN_GROUPS = {g: v for g, v in DOMAIN_GROUPS.items() if g in only_groups}
        ALWAYS_INCLUDE_GROUPS = ALWAYS_INCLUDE_GROUPS & only_groups
        DOMAINS_PER_EPOCH = min(DOMAINS_PER_EPOCH, len(ALL_DOMAINS))

    if cli_args.epochs > 0:
        global EPOCHS_PER_RUN
        EPOCHS_PER_RUN = cli_args.epochs

    max_epoch_limit = cli_args.max_epoch  # 0 = no limit

    random.seed(42); torch.manual_seed(42)

    # Load checkpoint once if it exists
    ckpt = None
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)

    # Load persistent WM from checkpoint if available, else build fresh
    wm = None
    wm_version = "fresh"
    if not USE_SPARSE_WM and ckpt and "wm_state" in ckpt:
        from src.world_model.token_graph_world_model import TokenGraphWorldModel
        wm = TokenGraphWorldModel()
        wm.load_state_dict(ckpt["wm_state"])
        wm_version = f"persistent (from epoch {ckpt.get('epoch', '?')})"
        diag = wm.get_diagnostics()
        print(f"  WM: {wm_version} — {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    if wm is None:
        wm = build_wm_enriched()
        diag = wm.get_diagnostics()
        wm_version = "sparse enriched" if USE_SPARSE_WM else "fresh enriched"
        print(f"  WM: {wm_version} — {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    an = build_an(wm)
    scoring_an = build_an(wm)  # Separate transformer for content scoring
    # Separate optimizers: PPO for policy AN, CE for scoring AN
    optimizer = torch.optim.Adam(an.parameters(), lr=5e-4)
    scoring_optimizer = torch.optim.Adam(scoring_an.parameters(), lr=3e-4)
    start_epoch = 0

    if ckpt:
        state = ckpt["an_state"]
        # Shape-based migration: drop any checkpoint keys whose shape doesn't
        # match the new model. Handles d_model changes, channel count changes, etc.
        new_sd = an.state_dict()
        dropped = []
        for k in list(state):
            if k in new_sd and state[k].shape != new_sd[k].shape:
                dropped.append(f"{k}: {list(state[k].shape)}→{list(new_sd[k].shape)}")
                del state[k]
        needs_migrate = len(dropped) > 0
        # Check if input projection layers changed — if so, the entire AN
        # is incompatible (transformer layers expect old projection output)
        proj_migrated = any("proj" in d for d in dropped)
        if needs_migrate and proj_migrated:
            print(f"  Input dimensions changed — starting fresh AN (dropped {len(dropped)} layers including projections)")
            for d in dropped[:5]:
                print(f"    {d}")
            # Don't load any old state — keep fresh random weights
            print("  Skipping optimizer load (fresh AN)")
        elif needs_migrate:
            print(f"  Migrating AN: dropped {len(dropped)} mismatched layers")
            for d in dropped[:5]:
                print(f"    {d}")
            if len(dropped) > 5:
                print(f"    ... and {len(dropped) - 5} more")
            an.load_state_dict(state, strict=False)
            print("  Skipping optimizer load (layer migration)")
        else:
            an.load_state_dict(state, strict=False)
            try:
                optimizer.load_state_dict(ckpt["opt_state"])
            except (ValueError, KeyError, RuntimeError):
                print("  Optimizer state mismatch — reinitializing")
        # Load scoring AN state
        if "scoring_an_state" in ckpt:
            scoring_state = ckpt["scoring_an_state"]
            scoring_sd = scoring_an.state_dict()
            s_dropped = []
            for k in list(scoring_state):
                if k in scoring_sd and scoring_state[k].shape != scoring_sd[k].shape:
                    s_dropped.append(k)
                    del scoring_state[k]
            s_needs_migrate = len(s_dropped) > 0
            s_proj_migrated = any("proj" in k for k in s_dropped)
            if s_needs_migrate and s_proj_migrated:
                print(f"  Scoring AN: input dimensions changed — starting fresh")
            elif s_needs_migrate:
                print(f"  Migrating scoring AN: dropped {len(s_dropped)} mismatched layers")
                scoring_an.load_state_dict(scoring_state, strict=False)
            else:
                scoring_an.load_state_dict(scoring_state, strict=False)
                try:
                    scoring_optimizer.load_state_dict(ckpt["scoring_opt_state"])
                except (ValueError, KeyError, RuntimeError):
                    print("  Scoring optimizer state mismatch — reinitializing")
        start_epoch = ckpt["epoch"]
        print(f"Resumed from epoch {start_epoch}")
    elif os.path.exists(MIGRATE_FROM):
        ckpt = torch.load(MIGRATE_FROM, weights_only=False)
        state = ckpt["an_state"]
        new_sd = an.state_dict()
        dropped = [k for k in list(state) if k in new_sd and state[k].shape != new_sd[k].shape]
        proj_migrated = any("proj" in k for k in dropped)
        if proj_migrated:
            print(f"  Input dimensions changed — starting fresh AN from {MIGRATE_FROM}")
        else:
            for k in dropped:
                del state[k]
            an.load_state_dict(state, strict=False)
        start_epoch = ckpt["epoch"]
        print(f"Migrated from {MIGRATE_FROM} epoch {start_epoch} (dropped {len(dropped)} mismatched layers)")
    else:
        print("Starting fresh")
        # Clear dashboard history for fresh checkpoint
        if os.path.exists(HISTORY_PATH):
            os.remove(HISTORY_PATH)
            print("  Cleared training history for dashboard")

    # Load TextGen — try incremental checkpoint first, then leading_model, then standalone
    textgen = None
    _tg_source = None
    if ckpt and "textgen_state" in ckpt and ckpt["textgen_state"].get("trained"):
        textgen = TextGenTool()
        textgen.load_state_dict(ckpt["textgen_state"])
        _tg_source = "incremental checkpoint"
    if textgen is None:
        leading_ckpt = "checkpoints/leading_model.pt"
        if os.path.exists(leading_ckpt):
            lm = torch.load(leading_ckpt, weights_only=False)
            if "textgen" in lm and lm["textgen"].get("trained"):
                textgen = TextGenTool()
                textgen.load_state_dict(lm["textgen"])
                _tg_source = "leading_model.pt"
            del lm
    if textgen is None:
        tg_path = "checkpoints/textgen.pt"
        if os.path.exists(tg_path):
            tg_state = torch.load(tg_path, weights_only=False)
            if tg_state.get("trained"):
                textgen = TextGenTool()
                textgen.load_state_dict(tg_state)
                _tg_source = "textgen.pt"
            del tg_state
    if textgen is not None:
        # Sync vocab with current WM — add new tokens TextGen doesn't know about
        wm_tokens = set(wm.vocab.keys()) if hasattr(wm, 'vocab') else set()
        tg_tokens = set(textgen.token_to_id.keys())
        new_tokens = wm_tokens - tg_tokens
        if new_tokens:
            for token in sorted(new_tokens):
                tid = len(textgen.token_to_id)
                textgen.token_to_id[token] = tid
                textgen.id_to_token[tid] = token
            # Rebuild model with expanded vocab
            old_state = textgen.model.state_dict() if textgen.model else None
            textgen._init_model()
            if old_state:
                # Copy old weights into expanded model — handle size mismatches
                new_state = textgen.model.state_dict()
                for k, v in old_state.items():
                    if k not in new_state:
                        continue
                    ns = new_state[k]
                    if ns.shape == v.shape:
                        new_state[k] = v
                    elif ns.dim() == 1 and ns.shape[0] >= v.shape[0]:
                        # 1D (bias) — copy old values, rest stays init
                        new_state[k][:v.shape[0]] = v
                    elif ns.dim() == 2:
                        # 2D (embedding or linear) — copy old block
                        r = min(ns.shape[0], v.shape[0])
                        c = min(ns.shape[1], v.shape[1])
                        new_state[k][:r, :c] = v[:r, :c]
                    else:
                        new_state[k] = v
                textgen.model.load_state_dict(new_state)
            print(f"TextGen loaded from {_tg_source}: vocab={len(textgen.token_to_id)} "
                  f"(+{len(new_tokens)} new from WM), trained={textgen._trained}")
        else:
            print(f"TextGen loaded from {_tg_source}: vocab={len(textgen.token_to_id)}, "
                  f"trained={textgen._trained}")
    else:
        print("TextGen: not found in any checkpoint — generate control will be unavailable")

    # ── Restore saved domain levels, then auto-escalate ──
    running_avgs = ckpt.get("running_avgs", {}) if ckpt else {}
    saved_levels = ckpt.get("domain_levels", {}) if ckpt else {}
    episode_counts = ckpt.get("episode_counts", {}) if ckpt else {}

    # Per-env max difficulty — 19 = only tier 10 questions (hardest).
    # D1-D10 widens tier range, D11+ raises the floor.
    MAX_DIFFICULTY = {}

    # Restore previously escalated levels (clamped to current max)
    for i, (name, cls, diff) in enumerate(ALL_DOMAINS):
        group = name.rsplit("_", 1)[0]
        if group in saved_levels and saved_levels[group] > diff:
            restored_diff = saved_levels[group]
            max_d = MAX_DIFFICULTY.get(group, 19)
            clamped_diff = min(restored_diff, max_d)
            # If clamped down, reset running avg and episode count
            if clamped_diff < restored_diff:
                running_avgs[group] = 0.0
                episode_counts[group] = 0
            restored_name = f"{group}_lv{clamped_diff}"
            ALL_DOMAINS[i] = (restored_name, cls, clamped_diff)
            if group in DOMAIN_GROUPS:
                DOMAIN_GROUPS[group] = [restored_name]

    # Auto-escalate: threshold = random_baseline + 10pp, min 10 episodes
    # D1(2opts)=50%+10%=60%, D2(3opts)=33%+10%=43%, D3(4opts)=25%+10%=35%, D4(5opts)=20%+10%=30%, D5+=30%
    _OPTION_RANDOM = {1: 0.50, 2: 0.33, 3: 0.25, 4: 0.20}
    MIN_EPISODES_TO_ESCALATE = 10
    escalated = []
    for i, (name, cls, diff) in enumerate(ALL_DOMAINS):
        group = name.rsplit("_", 1)[0]
        avg = running_avgs.get(group, 0)
        eps = episode_counts.get(group, 0)
        max_d = MAX_DIFFICULTY.get(group, 19)
        rand_base = _OPTION_RANDOM.get(diff, 0.20)
        threshold = rand_base + 0.10  # 10pp above random at each level
        if avg >= threshold and diff < max_d and eps >= MIN_EPISODES_TO_ESCALATE:
            new_diff = diff + 1
            new_name = f"{group}_lv{new_diff}"
            ALL_DOMAINS[i] = (new_name, cls, new_diff)
            # Update DOMAIN_GROUPS
            if group in DOMAIN_GROUPS:
                DOMAIN_GROUPS[group] = [new_name]
            # ALWAYS_INCLUDE_GROUPS uses group names, no update needed on escalation
            # Zero running avg and episode count — new difficulty starts fresh
            running_avgs[group] = 0.0
            episode_counts[group] = 0
            escalated.append(f"{name}→{new_name} (avg {avg:.0%})")
    if escalated:
        print(f"  Escalated: {', '.join(escalated)}")

    # Build all domains
    MAX_ROUNDS = 20  # Cap rounds to keep episodes fast

    # Load corpus articles for TextFidelity
    _fidelity_known, _fidelity_unknown = [], []
    corpus_path = "data/text_corpus/corpus.json"
    if os.path.exists(corpus_path):
        with open(corpus_path) as f:
            _corpus = json.load(f)
        long_seqs = [s for s in _corpus["sequences"] if len(s) >= 25]
        n_known = int(len(long_seqs) * 0.6)
        _fidelity_known = long_seqs[:n_known]
        _fidelity_unknown = long_seqs[n_known:]
        print(f"  TextFidelity articles: {len(_fidelity_known)} known, {len(_fidelity_unknown)} unknown")

    all_domains = []
    for name, cls, diff in ALL_DOMAINS:
        try:
            if cls is TextFidelityEnv:
                env = cls(difficulty=diff, max_rounds=MAX_ROUNDS,
                          articles_known=_fidelity_known,
                          articles_unknown=_fidelity_unknown)
            else:
                env = cls(difficulty=diff, max_rounds=MAX_ROUNDS)
        except TypeError:
            try:
                env = cls(difficulty=diff)
            except TypeError:
                env = cls()
        if hasattr(env, 'max_rounds') and env.max_rounds > MAX_ROUNDS:
            env.max_rounds = MAX_ROUNDS
        env.set_tools(wm, an=an, textgen=textgen)
        env._scoring_an = scoring_an

        env._enabled_controls = set(ENABLED_CONTROLS)
        all_domains.append((name, env))

    print(f"All domains: {[n for n,_ in all_domains]}")
    print(f"Controls: {ENABLED_CONTROLS}")
    print(f"Domains per epoch: {DOMAINS_PER_EPOCH} (always: {ALWAYS_INCLUDE_GROUPS})")

    def run_training_block(wm, an, optimizer, all_domains,
                           start_ep, n_epochs, initial_rotate_idx=0,
                           scoring_an=None, scoring_optimizer=None,
                           max_epoch=0):
        """Run N training epochs, return per-group averages."""
        t0 = time.time()
        session_accs = {g: [] for g in DOMAIN_GROUPS}
        session_controls = Counter()
        session_combos = Counter()
        domain_controls = {g: Counter() for g in DOMAIN_GROUPS}  # per-domain controls
        # Sequential rotation through domains
        def _is_always(name):
            group = name.rsplit("_", 1)[0]
            return group in ALWAYS_INCLUDE_GROUPS
        rotate_list = [(n, e) for n, e in all_domains if not _is_always(n)]
        rotate_idx = initial_rotate_idx
        for ep in range(start_ep, start_ep + n_epochs):
            always = [(n, e) for n, e in all_domains if _is_always(n)]
            n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
            picked = []
            for _ in range(n_pick):
                picked.append(rotate_list[rotate_idx % len(rotate_list)])
                rotate_idx += 1
            domains = always + picked
            random.shuffle(domains)

            ep_t0 = time.time()
            ep_raw = {}
            ep_ppls = []
            ep_rew_maes = []
            ep_rew_corrs = []
            ep_head_aligns = []
            ep_behavs = []
            ep_controls = Counter()
            ep_qtype_agg = {}  # aggregate question-type stats across domains
            for di, (name, env) in enumerate(domains):
                dt0 = time.time()
                steps, acc, counts, combos, sub_samples, ppl, rew_mae, rew_corr, head_align, qtype_stats, head_samples, behav = collect_episodes(wm, an, env, batch_size=8, )
                # Entropy decay: high early (explore), low later (exploit)
                ent_coeff = max(0.02, 0.15 - 0.005 * ep)
                ppo_update(an, steps, optimizer, entropy_coeff=ent_coeff,
                           submit_samples=sub_samples,
                           scoring_an=scoring_an, scoring_optimizer=scoring_optimizer,
                           head_train_samples=head_samples)
                ep_raw[name] = acc
                if ppl is not None:
                    ep_ppls.append(ppl)
                ep_rew_maes.append(rew_mae)
                ep_rew_corrs.append(rew_corr)
                ep_head_aligns.append(head_align)
                ep_behavs.append(behav)
                ppl_tag = f" ppl={ppl:.3f}" if ppl is not None else ""
                rew_tag = f" rew_mae={rew_mae:.3f} corr={rew_corr:+.2f}" if rew_mae > 0 else ""
                print(f"    {name}: {acc:.0%}{ppl_tag}{rew_tag} spr={behav['steps_per_round']:.1f} buf={behav['buffer_hit_rate']:.0%} div={behav['control_diversity']:.1f} ({time.time()-dt0:.0f}s)", flush=True)

                ep_controls.update(counts)
                session_combos.update(combos)
                # Track per-domain controls
                group = name.rsplit("_", 1)[0]
                if group in domain_controls:
                    domain_controls[group].update(counts)
                # Aggregate question-type stats
                for qt, (att, cor) in qtype_stats.items():
                    if qt not in ep_qtype_agg:
                        ep_qtype_agg[qt] = [0, 0]
                    ep_qtype_agg[qt][0] += att
                    ep_qtype_agg[qt][1] += cor


            ep_combined = []
            ep_group_accs = {}  # this epoch's accuracies (3 domains)
            for group, members in DOMAIN_GROUPS.items():
                vals = [ep_raw[m] for m in members if m in ep_raw]
                if vals:
                    avg = sum(vals) / len(vals)
                    ep_group_accs[group] = avg
                    session_accs[group].append(avg)
                    n = episode_counts.get(group, 0)
                    episode_counts[group] = n + 1
                    # True cumulative average: total / count
                    old = running_avgs.get(group, 0)
                    running_avgs[group] = (old * n + avg) / (n + 1)
                    ep_combined.append(f"{group}={avg:.0%}")

            session_controls.update(ep_controls)
            ep_ppl = sum(ep_ppls) / len(ep_ppls) if ep_ppls else None
            ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ep_controls.items()))
            ppl_str = f" ppl={ep_ppl:.3f}" if ep_ppl is not None else ""
            print(f"  ep {ep+1:3d}: {' '.join(ep_combined)}{ppl_str} | {ctrl_str} [{time.time()-ep_t0:.0f}s]", flush=True)

            # Append history every epoch so dashboard has per-epoch accuracy
            epoch_num = ep + 1
            _ep_levels = {}
            for _n, _c, _d in ALL_DOMAINS:
                _ep_levels[_n.rsplit("_", 1)[0]] = _d
            _wm_diag = wm.get_diagnostics()
            ep_rew_mae = sum(ep_rew_maes) / len(ep_rew_maes) if ep_rew_maes else None
            ep_rew_corr = sum(ep_rew_corrs) / len(ep_rew_corrs) if ep_rew_corrs else None
            # Aggregate head alignment across domains
            ep_head_align = None
            if ep_head_aligns:
                avg_keys = ["conf_correct","conf_wrong","nov_correct","nov_wrong",
                            "rew_correct","rew_wrong"]
                ep_head_align = {}
                for k in avg_keys:
                    vals_k = [a[k] for a in ep_head_aligns if a.get("n_correct",0)+a.get("n_wrong",0) > 0]
                    ep_head_align[k] = round(sum(vals_k)/len(vals_k), 4) if vals_k else 0.0
                # Value explained variance: average across domains
                ev_vals = [a["value_explained_var"] for a in ep_head_aligns if "value_explained_var" in a]
                ep_head_align["value_explained_var"] = round(sum(ev_vals)/len(ev_vals), 4) if ev_vals else 0.0
                n_c = sum(a.get("n_correct",0) for a in ep_head_aligns)
                n_w = sum(a.get("n_wrong",0) for a in ep_head_aligns)
                ep_head_align["n_correct"] = n_c
                ep_head_align["n_wrong"] = n_w
                # New universal head metrics
                fam_vals = [a.get("mean_familiarity", 0) for a in ep_head_aligns]
                ep_head_align["mean_familiarity"] = round(sum(fam_vals)/len(fam_vals), 4) if fam_vals else 0.0
                act_conf_vals = [a.get("mean_act_conf", 0) for a in ep_head_aligns]
                ep_head_align["mean_act_conf"] = round(sum(act_conf_vals)/len(act_conf_vals), 4) if act_conf_vals else 0.0
                nov_mae_vals = [a.get("nov_mae", 0) for a in ep_head_aligns]
                ep_head_align["nov_mae"] = round(sum(nov_mae_vals)/len(nov_mae_vals), 4) if nov_mae_vals else 0.0
                # Closed-loop metrics (S85)
                for ckey in ("value_mae", "conf_verification_acc", "wm_growth_rate",
                             "mean_intrinsic_reward", "intrinsic_blend"):
                    cvals = [a[ckey] for a in ep_head_aligns if ckey in a]
                    if cvals:
                        ep_head_align[ckey] = round(sum(cvals)/len(cvals), 4)
            # Aggregate behavioral metrics across domains
            ep_behavior = None
            if ep_behavs:
                ep_behavior = {}
                for k in ("steps_per_round", "buffer_hit_rate", "control_diversity"):
                    vals_k = [b[k] for b in ep_behavs]
                    ep_behavior[k] = round(sum(vals_k) / len(vals_k), 3)
            append_history(epoch_num, running_avgs, episode_counts, _ep_levels,
                           domain_controls, epoch_time_s=time.time()-ep_t0,
                           epoch_accs=ep_group_accs, max_epoch=max_epoch,
                           wm_nodes=_wm_diag['total_nodes'],
                           wm_edges=_wm_diag['total_edges'],
                           perplexity=ep_ppl,
                           reward_mae=ep_rew_mae, reward_corr=ep_rew_corr,
                           head_alignment=ep_head_align,
                           qtype_stats=ep_qtype_agg if ep_qtype_agg else None,
                           behavior=ep_behavior)

            # Periodic auto-escalation + checkpoint save during long runs
            if SAVE_EVERY > 0 and n_epochs > SAVE_EVERY and epoch_num % SAVE_EVERY == 0:
                # Auto-escalate domains that hit threshold
                esc_msgs = []
                for i, (dname, dcls, ddiff) in enumerate(ALL_DOMAINS):
                    dgroup = dname.rsplit("_", 1)[0]
                    davg = running_avgs.get(dgroup, 0)
                    deps = episode_counts.get(dgroup, 0)
                    max_d = MAX_DIFFICULTY.get(dgroup, 19)
                    rand_base = {1: 0.50, 2: 0.33, 3: 0.25, 4: 0.20}.get(ddiff, 0.20)
                    thresh = rand_base + 0.10
                    if davg >= thresh and ddiff < max_d and deps >= MIN_EPISODES_TO_ESCALATE:
                        new_diff = ddiff + 1
                        new_name = f"{dgroup}_lv{new_diff}"
                        ALL_DOMAINS[i] = (new_name, dcls, new_diff)
                        if dgroup in DOMAIN_GROUPS:
                            DOMAIN_GROUPS[dgroup] = [new_name]
                        running_avgs[dgroup] = 0.0
                        episode_counts[dgroup] = 0
                        # Rebuild env for escalated domain
                        try:
                            if dcls is TextFidelityEnv:
                                new_env = dcls(difficulty=new_diff, max_rounds=MAX_ROUNDS,
                                               articles_known=_fidelity_known,
                                               articles_unknown=_fidelity_unknown)
                            else:
                                new_env = dcls(difficulty=new_diff, max_rounds=MAX_ROUNDS)
                        except TypeError:
                            try:
                                new_env = dcls(difficulty=new_diff)
                            except TypeError:
                                new_env = dcls()
                        if hasattr(new_env, 'max_rounds') and new_env.max_rounds > MAX_ROUNDS:
                            new_env.max_rounds = MAX_ROUNDS
                        new_env.set_tools(wm, an=an, textgen=textgen)
                        new_env._scoring_an = scoring_an

                        new_env._enabled_controls = set(ENABLED_CONTROLS)
                        # Update all_domains list and rotate_list
                        for ai, (an_name, _) in enumerate(all_domains):
                            if an_name == dname:
                                all_domains[ai] = (new_name, new_env)
                                break
                        # Update rotate_list — just mutate in place
                        rotate_list[:] = [(n, e) for n, e in all_domains if not _is_always(n)]
                        esc_msgs.append(f"{dname}→{new_name} (avg {davg:.0%})")
                if esc_msgs:
                    print(f"    Escalated: {', '.join(esc_msgs)}", flush=True)

                _levels = {}
                for _n, _c, _d in ALL_DOMAINS:
                    _g = _n.rsplit("_", 1)[0]
                    _levels[_g] = _d
                os.makedirs("checkpoints", exist_ok=True)
                _save = {
                    "an_state": an.state_dict(),
                    "opt_state": optimizer.state_dict(),
                    "wm_state": wm.state_dict(),
                    "epoch": epoch_num,
                    "running_avgs": running_avgs,
                    "domain_levels": _levels,
                    "episode_counts": episode_counts,
                    "rotate_idx": rotate_idx,
                    "overall_accuracy": sum(v for v in running_avgs.values() if v > 0) / max(1, sum(1 for v in running_avgs.values() if v > 0)),
                }
                if scoring_an is not None:
                    _save["scoring_an_state"] = scoring_an.state_dict()
                if scoring_optimizer is not None:
                    _save["scoring_opt_state"] = scoring_optimizer.state_dict()
                if textgen is not None:
                    _save["textgen_state"] = textgen.state_dict()
                torch.save(_save, CKPT_PATH)
                print(f"    [auto-save at epoch {epoch_num}]", flush=True)

        # Compute group averages
        group_avgs = {}
        for group, vals in session_accs.items():
            if vals:
                group_avgs[group] = sum(vals) / len(vals)

        ctrl_avg = " ".join(f"{k}={v//n_epochs}" for k, v in sorted(session_controls.items()))
        return group_avgs, ctrl_avg, session_combos, domain_controls, rotate_idx

    # ── Sleepstate: consolidation + forgetting ──
    # Check dashboard config for override
    _sleepstate_on = SLEEPSTATE_ENABLED
    _config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "config.json")
    if os.path.exists(_config_path):
        try:
            with open(_config_path) as _cf:
                _dash_config = json.load(_cf)
            if "sleepstate_enabled" in _dash_config:
                _sleepstate_on = _dash_config["sleepstate_enabled"]
        except Exception:
            pass
    if _sleepstate_on:
        # Adaptive pressure: lighter trim when accuracy is improving,
        # standard/heavier when flat or declining.
        prev_overall = ckpt.get("overall_accuracy", 0.0) if ckpt else 0.0
        curr_vals = [v for v in running_avgs.values() if v > 0]
        curr_overall = sum(curr_vals) / len(curr_vals) if curr_vals else 0.0
        acc_delta = curr_overall - prev_overall

        if acc_delta > 0.02:
            # Improving — light trim, preserve what's working
            wm.forget_pressure = 0.3
            pressure_reason = f"LIGHT (improving {acc_delta:+.3f})"
        elif acc_delta > -0.01:
            # Flat — standard trim
            wm.forget_pressure = 0.7
            pressure_reason = f"STANDARD (flat {acc_delta:+.3f})"
        else:
            # Declining — heavier trim, clear noise
            wm.forget_pressure = 1.2
            pressure_reason = f"HEAVY (declining {acc_delta:+.3f})"
        print(f"  Sleepstate pressure: {wm.forget_pressure} — {pressure_reason} "
              f"(prev={prev_overall:.3f} curr={curr_overall:.3f})")

        wm.forget_target_edges = 100000
        wm.forget_target_nodes = 20000
        edges_before = len(wm._edges)
        nodes_before = len(wm.vocab)
        sleep_stats = wm.sleepstate(consolidate=True, decompose=True,
                                     recompose=True,
                                     forget=True, forget_chance=1.0,
                                     verbose=False)
        edges_after = len(wm._edges)
        nodes_after = len(wm.vocab)
        removed = sleep_stats.get('edges_removed', 0)
        created = sleep_stats.get('new_edges_created', 0)
        tombed = sleep_stats.get('nodes_tombstoned', 0)
        pressure = sleep_stats.get('pressure', 0)
        size_scale = sleep_stats.get('size_scale', 0)
        eff_w = sleep_stats.get('eff_max_weight', 0)
        eff_p = sleep_stats.get('eff_forget_prob', 0)
        dec_split = sleep_stats.get('decompose_tokens_split', 0)
        dec_nodes = sleep_stats.get('decompose_nodes_created', 0)
        dec_edges = sleep_stats.get('decompose_edges_created', 0)
        rec_compounds = sleep_stats.get('recompose_compounds_created', 0)
        rec_nodes = sleep_stats.get('recompose_nodes_created', 0)
        rec_edges = sleep_stats.get('recompose_edges_created', 0)
        rec_cands = sleep_stats.get('recompose_candidates_found', 0)
        total_compounds = sleep_stats.get('compound_tokens', 0)
        n_passes = sleep_stats.get('n_passes', 1)
        print(f"  Sleepstate: {nodes_before}→{nodes_after} nodes, {edges_before}→{edges_after} edges "
              f"(+{created} consolidated, +{dec_nodes}n/{dec_edges}e decomposed, "
              f"+{rec_compounds}n/{rec_edges}e recomposed [{rec_cands} cands, {total_compounds} total], "
              f"-{removed} forgotten [{n_passes} passes], {tombed} tombstoned)")
        print(f"    pressure={pressure} size_scale={size_scale} "
              f"eff_weight<{eff_w:.3f} eff_prob={eff_p:.2f}")

    # ── Sandbox observation (auto, every SANDBOX_INTERVAL epochs) ──
    if (SANDBOX_INTERVAL > 0 and start_epoch > 0
            and start_epoch % SANDBOX_INTERVAL == 0):
        try:
            run_sandbox_observation(
                wm, an, scoring_an=scoring_an, textgen=textgen,
                epoch=start_epoch, max_steps=SANDBOX_MAX_STEPS, greedy=False)
        except Exception as e:
            print(f"  Sandbox observation failed: {e}")

    # ── Question DBs: rerank tiers + save ──
    import importlib
    for _db_name, _db_mod_path, _db_getter in [
        ("GenTrain", "src.environments.general_train", "_get_db"),
        ("WikiComp", "src.environments.wiki_completion", "_get_db"),
    ]:
        try:
            _mod = importlib.import_module(_db_mod_path)
            _qdb = getattr(_mod, _db_getter)()
            _qdb.rerank_questions()
            _qdb.save()
            _qs = _qdb.summary()
            print(f"  {_db_name} DB: {_qs['active']} active, "
                  f"{_qs.get('retired', 0)} retired, "
                  f"{_qs['total_attempts']} attempts, "
                  f"tiers={_qs['tiers']}")
        except Exception as e:
            print(f"  {_db_name} DB update skipped: {e}")

    # ── Corpus replenishment every N epochs ──
    _corpus_replenish_on = True
    _corpus_replenish_size = CORPUS_SEQS_PER_REPLENISH
    if os.path.exists(_config_path):
        try:
            with open(_config_path) as _cf:
                _dash_cfg3 = json.load(_cf)
            if "corpus_replenish_enabled" in _dash_cfg3:
                _corpus_replenish_on = _dash_cfg3["corpus_replenish_enabled"]
            if "corpus_replenish_size" in _dash_cfg3:
                _corpus_replenish_size = int(_dash_cfg3["corpus_replenish_size"])
        except Exception:
            pass
    if _corpus_replenish_on and start_epoch > 0 and start_epoch % CORPUS_REPLENISH_INTERVAL == 0:
        replenish_wm(wm, n_seqs=_corpus_replenish_size)
    elif not _corpus_replenish_on:
        print("  Corpus replenishment: DISABLED (dashboard toggle)")

    # ── TextGen periodic retraining ──
    # Check dashboard config for toggle
    _textgen_retrain_on = TEXTGEN_RETRAIN_INTERVAL > 0
    if os.path.exists(_config_path):
        try:
            with open(_config_path) as _cf:
                _dash_cfg2 = json.load(_cf)
            if "textgen_retrain" in _dash_cfg2:
                _textgen_retrain_on = _dash_cfg2["textgen_retrain"]
        except Exception:
            pass
    if (_textgen_retrain_on and textgen is not None
            and start_epoch > 0 and TEXTGEN_RETRAIN_INTERVAL > 0
            and start_epoch % TEXTGEN_RETRAIN_INTERVAL == 0):
        corpus_path = "data/text_corpus/corpus.json"
        if os.path.exists(corpus_path):
            with open(corpus_path) as f:
                _tg_corpus = json.load(f)
            _tg_seqs = _tg_corpus.get("sequences", [])
            if _tg_seqs:
                print(f"  TextGen retrain: {len(_tg_seqs)} sequences, "
                      f"{TEXTGEN_RETRAIN_EPOCHS} epochs...")
                _tg_t0 = time.time()
                tg_stats = textgen.train(
                    _tg_seqs, epochs=TEXTGEN_RETRAIN_EPOCHS,
                    lr=5e-4, batch_size=64, verbose=False)
                print(f"    Done in {time.time()-_tg_t0:.0f}s — "
                      f"loss={tg_stats.get('final_loss', '?'):.4f}, "
                      f"vocab={len(textgen.token_to_id)}")

    # Apply max-epoch limit
    if max_epoch_limit > 0 and start_epoch >= max_epoch_limit:
        print(f"  Already at epoch {start_epoch} (limit {max_epoch_limit}) — nothing to train.")
        sys.exit(2)  # Signal to auto_train.py that max-epoch was reached
    if max_epoch_limit > 0:
        remaining = max_epoch_limit - start_epoch
        EPOCHS_PER_RUN = min(EPOCHS_PER_RUN, remaining)

    end_epoch = start_epoch + EPOCHS_PER_RUN
    print(f"  Starting training block ep {start_epoch+1}-{end_epoch}...", flush=True)

    # ── Training ──
    saved_rotate_idx = ckpt.get("rotate_idx", 0) if ckpt else 0
    avgs, ctrl_avg, combos, domain_controls, final_rotate_idx = run_training_block(
        wm, an, optimizer, all_domains, start_epoch, EPOCHS_PER_RUN,
        initial_rotate_idx=saved_rotate_idx,
        scoring_an=scoring_an, scoring_optimizer=scoring_optimizer,
        max_epoch=max_epoch_limit)

    # Random baselines — dynamic based on option count at current difficulty
    RANDOM_BASELINES = {}  # populated dynamically below
    for name, _, diff in ALL_DOMAINS:
        group = name.rsplit("_", 1)[0]
        RANDOM_BASELINES[group] = _random_for_diff(diff)
    DEFAULT_RANDOM = 0.20  # fallback for 5+ options

    # Running averages are now updated incrementally per-epoch inside the training block.
    # Only update here for groups that weren't seen during this block (shouldn't happen).
    for group, val in avgs.items():
        if group not in running_avgs:
            running_avgs[group] = val

    # Build current difficulty lookup
    current_diff = {name.rsplit("_", 1)[0]: diff for name, _, diff in ALL_DOMAINS}

    # ── Full domain performance table (sorted by difficulty level) ──
    all_groups = sorted(
        set(list(avgs.keys()) + list(running_avgs.keys())),
        key=lambda g: (-(current_diff.get(g, 0) if isinstance(current_diff.get(g), int) else 0), g)
    )
    print(f"\n  {'Domain':<12} {'Lvl':>3} {'Avg':>6} {'Rand':>5} {'pp>R':>5} {'RunAvg':>6} {'Eps':>4} {'ESC':<6}")
    print(f"  {'─'*12} {'─'*3} {'─'*6} {'─'*5} {'─'*5} {'─'*6} {'─'*4} {'─'*6}")
    for group in all_groups:
        d = current_diff.get(group, "?")
        sess_avg = avgs.get(group)
        run_avg = running_avgs.get(group, 0)
        eps = episode_counts.get(group, 0)
        rand = RANDOM_BASELINES.get(group, DEFAULT_RANDOM)
        max_d = MAX_DIFFICULTY.get(group, 19)

        avg_str = f"{sess_avg:.0%}" if sess_avg is not None else "—"
        pp = (sess_avg - rand) * 100 if sess_avg is not None else 0
        pp_str = f"{pp:+.0f}" if sess_avg is not None else "—"
        run_str = f"{run_avg:.0%}"

        if isinstance(d, int):
            rand_base = _random_for_diff(d)
            thresh = rand_base + 0.10
            at_cap = d >= max_d
            if at_cap: esc = "[CAP]"
            elif run_avg >= thresh: esc = "↑ESC"
            else: esc = ""
        else:
            esc = ""

        print(f"  {group:<12} D{d:<2} {avg_str:>5} {rand:>4.0%} {pp_str:>5} {run_str:>5} {eps:>4} {esc}")

    # ── Progress Index: average distance from random across all domains ──
    # D1-D3 (reduced options): pp above random scaled to 100
    # D4+ (full 5-way): count as 100% (proven non-random at full difficulty)
    pi_scores = []
    for group in all_groups:
        d = current_diff.get(group, 1)
        if not isinstance(d, int):
            d = 1
        if d >= 4:
            pi_scores.append(100.0)
        else:
            ra = running_avgs.get(group, 0)
            rand = _random_for_diff(d)
            pp = max(0, (ra - rand)) * 100  # floor at 0
            pi_scores.append(min(pp, 100.0))  # cap at 100
    pi = sum(pi_scores) / len(pi_scores) if pi_scores else 0
    n_above_d4 = sum(1 for s in pi_scores if s == 100.0)
    n_above_random = sum(1 for g in all_groups
                         if running_avgs.get(g, 0) > _random_for_diff(
                             current_diff.get(g, 1) if isinstance(current_diff.get(g), int) else 1))
    print(f"\n  Progress Index: {pi:.1f}  ({n_above_d4} at D4+, {n_above_random}/{len(all_groups)} above random)")

    # ── Per-domain control token breakout ──
    # Collect all control names used
    all_ctrl_names = sorted(set(
        k for dc in domain_controls.values() for k in dc.keys()
    ))
    # Short names for compact display
    short = {"«optionState»": "opt", "«retrieve»": "ret", "«generate»": "gen",
             "«review»": "rev", "«submit»": "sub", "«absorb»": "abs",
             "«decompose»": "dec", "«evaluate»": "eval", "«skip»": "skp",
             "«focus»": "foc", "«suppress»": "sup", "«boost»": "bst", "«dampen»": "dmp", "«prune»": "prn", "«scatter»": "sct"}

    print(f"\n  Per-domain control usage:")
    hdr = f"  {'Domain':<12}"
    for c in all_ctrl_names:
        hdr += f" {short.get(c, c[:4]):>4}"
    print(hdr)
    print(f"  {'─'*12}" + "".join(f" {'─'*4}" for _ in all_ctrl_names))
    for group in all_groups:
        dc = domain_controls.get(group, Counter())
        if not dc:
            continue
        row = f"  {group:<12}"
        for c in all_ctrl_names:
            v = dc.get(c, 0)
            row += f" {v:>4}"
        print(row)

    # ── Global controls summary ──
    print(f"\n  Controls/ep: {ctrl_avg}")
    print(f"\n  Top 10 control combos:")
    for combo, count in combos.most_common(10):
        print(f"    {count:5d}  {combo}")

    # Merge current ALL_DOMAINS levels into saved levels (preserve domains not in this run)
    domain_levels = ckpt.get("domain_levels", {}) if ckpt else {}
    for name, cls, diff in ALL_DOMAINS:
        group = name.rsplit("_", 1)[0]
        domain_levels[group] = diff

    os.makedirs("checkpoints", exist_ok=True)
    _final_save = {
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "scoring_an_state": scoring_an.state_dict(),
        "scoring_opt_state": scoring_optimizer.state_dict(),
        "wm_state": wm.state_dict(),
        "epoch": end_epoch,
        "running_avgs": running_avgs,
        "domain_levels": domain_levels,
        "episode_counts": episode_counts,
        "rotate_idx": final_rotate_idx,
        "overall_accuracy": sum(v for v in running_avgs.values() if v > 0) / max(1, sum(1 for v in running_avgs.values() if v > 0)),
    }
    if textgen is not None:
        _final_save["textgen_state"] = textgen.state_dict()
    torch.save(_final_save, CKPT_PATH)
    diag = wm.get_diagnostics()
    print(f"\nSaved checkpoint at epoch {end_epoch} "
          f"(WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges)")

    if cli_args.eval:
        results = evaluate(wm, an, all_domains, num_eps=3)
        print_eval(results, f"Eval (epoch {end_epoch})")


if __name__ == "__main__":
    main()
