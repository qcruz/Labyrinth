#!/usr/bin/env python3
"""Incremental training — 10 epochs per run, saves/resumes.

Supports multiple domains and control sets. Load checkpoint,
change domains/controls, continue training.

Usage: python3 -u scripts/train_incremental.py
       (run repeatedly to add 10 more epochs each time)
"""

import sys, os, time, random, torch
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
from src.environments.llama_conversation import LlamaConversationEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.self_train import SelfTrainEnv
from src.environments.word_relations import WordRelationsEnv
from src.environments.reading_comprehension import ReadingComprehensionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.episodic_recall import EpisodicRecallEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.source_evaluation import SourceEvaluationEnv
from src.environments.comedy_relation import ComedyRelationEnv
from src.environments.general_train import GeneralTrainEnv
from src.tools.text_gen import TextGenTool

CKPT_PATH = "checkpoints/incremental_v18.pt"
MIGRATE_FROM = "checkpoints/incremental_v17.pt"
EPOCHS_PER_RUN = 5
SLEEPSTATE_ENABLED = True
USE_SPARSE_WM = True            # Building up from sparse — will switch to persistent once large enough
CORPUS_REPLENISH_INTERVAL = 15  # Feed corpus to WM every N epochs
CORPUS_SEQS_PER_REPLENISH = 200  # Random sequences to feed

# ── Configure these between runs ──
ENABLED_CONTROLS = {"optionState", "submit", "decompose", "review", "evaluate", "absorb", "retrieve", "generate"}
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
    ("SelfNoise_D3", NoiseExplorationEnv, 3),
    # ("LlamaConvo_lv1", LlamaConversationEnv, 1),  # Dropped — validated at 100%, slow (Llama API)
    # ("LlamaConvo_lv2", LlamaConversationEnv, 2),
    ("AdvMath_lv1", AdvancedMathEnv, 1),
    ("Logic_lv1", LogicPuzzleEnv, 1),
    ("WikiComp_lv1", WikiCompletionEnv, 1),
    ("SelfTrain_lv1", SelfTrainEnv, 1),
    ("WordRel_lv7", WordRelationsEnv, 7),
    ("ReadComp_lv1", ReadingComprehensionEnv, 1),
    ("ConfCal_lv1", ConfidenceCalibrationEnv, 1),
    ("EpiRecall_lv1", EpisodicRecallEnv, 1),
    ("SignalRec_lv1", SignalRecognitionEnv, 1),
    # ("SourceEval_lv1", SourceEvaluationEnv, 1),  # Disabled — uses control decisions not content selection, needs integration work
    ("Comedy_lv1", ComedyRelationEnv, 1),
    ("GenTrain_lv1", GeneralTrainEnv, 1),
]
DOMAINS_PER_EPOCH = 3
ALWAYS_INCLUDE = set()  # Full random rotation — building up sparse WM
ESCALATE_THRESHOLD = 0.40  # Promote domain to next difficulty when running avg >= 40%
DOMAIN_GROUPS = {
    "FactsQA": ["FactsQA_lv1"],
    "Category": ["Category_lv1"],
    "Sequence": ["Sequence_lv1"],
    "TokenMath": ["TokenMath_lv1"],
    "Equiv": ["Equiv_lv1"],
    "Kinship": ["Kinship_lv1"],
    "GapDetect": ["GapDetect_lv1"],
    "Memory": ["Memory_lv1"],
    "SelfNoise": ["SelfNoise_D3"],
    # "LlamaConvo": ["LlamaConvo_lv1", "LlamaConvo_lv2"],
    "AdvMath": ["AdvMath_lv1"],
    "Logic": ["Logic_lv1"],
    "WikiComp": ["WikiComp_lv1"],
    "SelfTrain": ["SelfTrain_lv1"],
    "WordRel": ["WordRel_lv7"],
    "ReadComp": ["ReadComp_lv1"],
    "ConfCal": ["ConfCal_lv1"],
    "EpiRecall": ["EpiRecall_lv1"],
    "SignalRec": ["SignalRec_lv1"],
    # "SourceEval": ["SourceEval_lv1"],
    "Comedy": ["Comedy_lv1"],
    "GenTrain": ["GenTrain_lv1"],
}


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

    wm.pre_teach(kinship_seqs + equiv_seqs + word_seqs, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  Enriched WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def main():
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
    # Main optimizer for PPO (excludes scoring head)
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    # Separate optimizer for scoring head at higher lr
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)
    start_epoch = 0

    if ckpt:
        state = ckpt["an_state"]
        # Migrate layers if input size changed (15→26 channels, 16→27 option proj)
        sh_key = "scoring_head.0.weight"
        op_key = "option_proj.weight"
        needs_migrate = False
        if sh_key in state and state[sh_key].shape[1] != an.num_wm_channels:
            print(f"  Migrating scoring head: {state[sh_key].shape[1]}→{an.num_wm_channels} ch")
            for k in list(state):
                if k.startswith("scoring_head"):
                    del state[k]
            needs_migrate = True
        if op_key in state and state[op_key].shape[1] != wm.compact_num_signals():
            print(f"  Migrating option_proj: {state[op_key].shape[1]}→{wm.compact_num_signals()} ch")
            for k in list(state):
                if k.startswith("option_proj"):
                    del state[k]
            needs_migrate = True
        if needs_migrate:
            an.load_state_dict(state, strict=False)
        else:
            an.load_state_dict(state)
        try:
            optimizer.load_state_dict(ckpt["opt_state"])
        except (ValueError, KeyError):
            print("  Optimizer state mismatch — reinitializing")
        if "cw_opt_state" in ckpt:
            try:
                cw_optimizer.load_state_dict(ckpt["cw_opt_state"])
            except (ValueError, KeyError):
                print("  CW optimizer state mismatch — reinitializing")
        start_epoch = ckpt["epoch"]
        print(f"Resumed from epoch {start_epoch}")
    elif os.path.exists(MIGRATE_FROM):
        # Migrate from previous version: load AN policy weights, reset resized layers
        ckpt = torch.load(MIGRATE_FROM, weights_only=False)
        state = ckpt["an_state"]
        sh_key = "scoring_head.0.weight"
        op_key = "option_proj.weight"
        skip_prefixes = []
        if sh_key in state and state[sh_key].shape[1] != an.num_wm_channels:
            skip_prefixes.append("scoring_head")
        if op_key in state and state[op_key].shape[1] != wm.compact_num_signals():
            skip_prefixes.append("option_proj")
        for k in list(state):
            if any(k.startswith(p) for p in skip_prefixes):
                del state[k]
        an.load_state_dict(state, strict=False)
        start_epoch = ckpt["epoch"]
        print(f"Migrated from {MIGRATE_FROM} epoch {start_epoch} (reset: {skip_prefixes})")
    else:
        print("Starting fresh")

    # Load TextGen from leading_model checkpoint
    textgen = None
    leading_ckpt = "checkpoints/leading_model.pt"
    if os.path.exists(leading_ckpt):
        lm = torch.load(leading_ckpt, weights_only=False)
        if "textgen" in lm and lm["textgen"].get("trained"):
            textgen = TextGenTool()
            textgen.load_state_dict(lm["textgen"])
            print(f"TextGen loaded: vocab={len(textgen.token_to_id)}, trained={textgen._trained}")
            # Save standalone for future use
            tg_path = "checkpoints/textgen.pt"
            if not os.path.exists(tg_path):
                torch.save(lm["textgen"], tg_path)
                print(f"  Saved standalone TextGen to {tg_path}")
        del lm

    # ── Auto-escalate domains at 40% running avg ──
    running_avgs = ckpt.get("running_avgs", {}) if ckpt else {}
    escalated = []
    no_escalate = {"SelfNoise"}  # Non-standard naming, skip auto-escalation
    for i, (name, cls, diff) in enumerate(ALL_DOMAINS):
        group = name.rsplit("_", 1)[0]  # e.g. "Logic" from "Logic_lv1"
        avg = running_avgs.get(group, 0)
        if group in no_escalate:
            continue
        if avg >= ESCALATE_THRESHOLD and diff < 8:  # max difficulty is lv8
            new_diff = diff + 1
            new_name = f"{group}_lv{new_diff}"
            ALL_DOMAINS[i] = (new_name, cls, new_diff)
            # Update DOMAIN_GROUPS
            if group in DOMAIN_GROUPS:
                DOMAIN_GROUPS[group] = [new_name]
            # Update ALWAYS_INCLUDE if old name was in it
            if name in ALWAYS_INCLUDE:
                ALWAYS_INCLUDE.discard(name)
                ALWAYS_INCLUDE.add(new_name)
            escalated.append(f"{name}→{new_name} (avg {avg:.0%})")
    if escalated:
        print(f"  Escalated: {', '.join(escalated)}")

    # Build all domains
    all_domains = []
    for name, cls, diff in ALL_DOMAINS:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
        env.set_tools(wm, an=an, textgen=textgen)
        env._enabled_controls = set(ENABLED_CONTROLS)
        all_domains.append((name, env))

    print(f"All domains: {[n for n,_ in all_domains]}")
    print(f"Controls: {ENABLED_CONTROLS}")
    print(f"Domains per epoch: {DOMAINS_PER_EPOCH} (always: {ALWAYS_INCLUDE})")

    def run_training_block(wm, an, optimizer, cw_optimizer, all_domains,
                           start_ep, n_epochs):
        """Run N training epochs, return per-group averages."""
        t0 = time.time()
        session_accs = {g: [] for g in DOMAIN_GROUPS}
        session_controls = Counter()
        session_combos = Counter()
        for ep in range(start_ep, start_ep + n_epochs):
            always = [(n, e) for n, e in all_domains if n in ALWAYS_INCLUDE]
            rest = [(n, e) for n, e in all_domains if n not in ALWAYS_INCLUDE]
            random.shuffle(rest)
            n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
            domains = always + rest[:n_pick]
            random.shuffle(domains)

            ep_raw = {}
            ep_controls = Counter()
            for di, (name, env) in enumerate(domains):
                dt0 = time.time()
                steps, acc, counts, combos, sub_samples = collect_episodes(wm, an, env, batch_size=8)
                ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                           submit_samples=sub_samples, cw_optimizer=cw_optimizer)
                ep_raw[name] = acc
                print(f"    {name}: {acc:.0%} ({time.time()-dt0:.0f}s)", flush=True)

                ep_controls.update(counts)
                session_combos.update(combos)

                if isinstance(env, LlamaConversationEnv) and hasattr(env, 'transcript') and env.transcript:
                    print(f"    [Convo transcript — {env.topic}]")
                    for entry in env.transcript:
                        speaker = entry.get("speaker", "?")
                        text = entry.get("text", "")[:80]
                        print(f"      {speaker}: {text}")

            ep_combined = []
            for group, members in DOMAIN_GROUPS.items():
                vals = [ep_raw[m] for m in members if m in ep_raw]
                if vals:
                    avg = sum(vals) / len(vals)
                    session_accs[group].append(avg)
                    ep_combined.append(f"{group}={avg:.0%}")

            session_controls.update(ep_controls)
            ctrl_str = " ".join(f"{k}={v}" for k, v in sorted(ep_controls.items()))
            print(f"  ep {ep+1:3d}: {' '.join(ep_combined)}  | {ctrl_str} [{time.time()-t0:.0f}s]", flush=True)

        # Compute group averages
        group_avgs = {}
        for group, vals in session_accs.items():
            if vals:
                group_avgs[group] = sum(vals) / len(vals)

        ctrl_avg = " ".join(f"{k}={v//n_epochs}" for k, v in sorted(session_controls.items()))
        return group_avgs, ctrl_avg, session_combos

    # ── Sleepstate: consolidation + forgetting ──
    if SLEEPSTATE_ENABLED:
        # Training uses aggressive forgetting to keep WM fast
        wm.forget_pressure = 1.0
        wm.forget_target_edges = 15000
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
        print(f"  Sleepstate: {nodes_before}→{nodes_after} nodes, {edges_before}→{edges_after} edges "
              f"(+{created} consolidated, +{dec_nodes}n/{dec_edges}e decomposed, "
              f"+{rec_compounds}n/{rec_edges}e recomposed [{rec_cands} cands, {total_compounds} total], "
              f"-{removed} forgotten, {tombed} tombstoned)")
        print(f"    pressure={pressure} size_scale={size_scale} "
              f"eff_weight<{eff_w:.3f} eff_prob={eff_p:.2f}")

    # ── Corpus replenishment every N epochs ──
    if start_epoch > 0 and start_epoch % CORPUS_REPLENISH_INTERVAL == 0:
        replenish_wm(wm, n_seqs=CORPUS_SEQS_PER_REPLENISH)

    end_epoch = start_epoch + EPOCHS_PER_RUN
    print(f"  Starting training block ep {start_epoch+1}-{end_epoch}...", flush=True)

    # ── Training ──
    avgs, ctrl_avg, combos = run_training_block(
        wm, an, optimizer, cw_optimizer, all_domains, start_epoch, EPOCHS_PER_RUN)

    print(f"\n  Session avg (ep {start_epoch+1}-{end_epoch}):")
    for group, val in avgs.items():
        print(f"    {group}: {val:.1%}")
    print(f"    controls/ep: {ctrl_avg}")

    print(f"\n  Control combos (top 15):")
    for combo, count in combos.most_common(15):
        print(f"    {count:5d}  {combo}")

    # Update running averages (exponential moving avg, alpha=0.3)
    alpha = 0.3
    for group, val in avgs.items():
        old = running_avgs.get(group, val)
        running_avgs[group] = old * (1 - alpha) + val * alpha
    print(f"\n  Running averages:")
    # Build current difficulty lookup
    current_diff = {name.rsplit("_", 1)[0]: diff for name, _, diff in ALL_DOMAINS}
    for group, val in sorted(running_avgs.items()):
        d = current_diff.get(group, "?")
        esc = " ↑ESC" if val >= ESCALATE_THRESHOLD and d < 8 else ""
        print(f"    {group} (D{d}): {val:.1%}{esc}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "cw_opt_state": cw_optimizer.state_dict(),
        "wm_state": wm.state_dict(),
        "epoch": end_epoch,
        "running_avgs": running_avgs,
    }, CKPT_PATH)
    diag = wm.get_diagnostics()
    print(f"\nSaved checkpoint at epoch {end_epoch} "
          f"(WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges)")

    if "--eval" in sys.argv:
        results = evaluate(wm, an, all_domains, num_eps=3)
        print_eval(results, f"Eval (epoch {end_epoch})")


if __name__ == "__main__":
    main()
