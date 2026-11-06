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
from src.tools.text_gen import TextGenTool

CKPT_PATH = "checkpoints/incremental_v17.pt"
EPOCHS_PER_RUN = 10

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
    ("LlamaConvo_lv1", LlamaConversationEnv, 1),
    ("LlamaConvo_lv2", LlamaConversationEnv, 2),
    ("AdvMath_lv1", AdvancedMathEnv, 1),
    ("Logic_lv1", LogicPuzzleEnv, 1),
    ("WikiComp_lv1", WikiCompletionEnv, 1),
    ("SelfTrain_lv1", SelfTrainEnv, 1),
    ("WordRel_lv1", WordRelationsEnv, 1),
]
DOMAINS_PER_EPOCH = 3
ALWAYS_INCLUDE = set()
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
    "LlamaConvo": ["LlamaConvo_lv1", "LlamaConvo_lv2"],
    "AdvMath": ["AdvMath_lv1"],
    "Logic": ["Logic_lv1"],
    "WikiComp": ["WikiComp_lv1"],
    "SelfTrain": ["SelfTrain_lv1"],
    "WordRel": ["WordRel_lv1"],
}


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
    wm = build_wm_enriched()
    an = build_an(wm)
    # Main optimizer for PPO (excludes scoring head)
    sh_params = set(id(p) for p in an.scoring_head.parameters())
    main_params = [p for p in an.parameters() if id(p) not in sh_params]
    optimizer = torch.optim.Adam(main_params, lr=5e-4)
    # Separate optimizer for scoring head at higher lr
    cw_optimizer = torch.optim.Adam(an.scoring_head.parameters(), lr=0.01)
    start_epoch = 0

    MIGRATE_PATH = "checkpoints/incremental_v15.pt"
    if os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, weights_only=False)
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
    elif os.path.exists(MIGRATE_PATH):
        # Migrate from v15: load AN policy weights, skip scoring head (size changed)
        ckpt = torch.load(MIGRATE_PATH, weights_only=False)
        state = ckpt["an_state"]
        # Remove layers with size mismatch (14→15 WM channels, 15→16 option width)
        skip_prefixes = ["scoring_head", "option_proj"]
        for k in list(state):
            if any(k.startswith(p) for p in skip_prefixes):
                del state[k]
        an.load_state_dict(state, strict=False)
        start_epoch = ckpt["epoch"]
        print(f"Migrated from v15 epoch {start_epoch} (scoring_head + option_proj reset for 15ch split)")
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

    end_epoch = start_epoch + EPOCHS_PER_RUN
    t0 = time.time()
    session_accs = {g: [] for g in DOMAIN_GROUPS}
    session_controls = Counter()
    session_combos = Counter()

    for ep in range(start_epoch, end_epoch):
        # Pick domains: always-include + random sample of the rest
        always = [(n, e) for n, e in all_domains if n in ALWAYS_INCLUDE]
        rest = [(n, e) for n, e in all_domains if n not in ALWAYS_INCLUDE]
        random.shuffle(rest)
        n_pick = max(0, DOMAINS_PER_EPOCH - len(always))
        domains = always + rest[:n_pick]
        random.shuffle(domains)

        ep_raw = {}  # name -> acc
        ep_controls = Counter()
        for name, env in domains:
            steps, acc, counts, combos, sub_samples = collect_episodes(wm, an, env, batch_size=5)
            ppo_update(an, steps, optimizer, entropy_coeff=0.15,
                       submit_samples=sub_samples, cw_optimizer=cw_optimizer)
            ep_raw[name] = acc
            ep_controls.update(counts)
            session_combos.update(combos)

            # Print conversation transcript for LlamaConvo
            if isinstance(env, LlamaConversationEnv) and hasattr(env, 'transcript') and env.transcript:
                print(f"    [Convo transcript — {env.topic}]")
                for entry in env.transcript:
                    speaker = entry.get("speaker", "?")
                    text = entry.get("text", "")[:80]
                    print(f"      {speaker}: {text}")

        # Combine into groups (only show domains that ran this epoch)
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

    # Session averages
    print(f"\n  Session avg (ep {start_epoch+1}-{end_epoch}):")
    for group, vals in session_accs.items():
        if vals:
            print(f"    {group}: {sum(vals)/len(vals):.1%}")
    ctrl_avg = " ".join(f"{k}={v//EPOCHS_PER_RUN}" for k, v in sorted(session_controls.items()))
    print(f"    controls/ep: {ctrl_avg}")

    # Combo chart — top 15 most common control sequences
    print(f"\n  Control combos (top 15):")
    for combo, count in session_combos.most_common(15):
        print(f"    {count:5d}  {combo}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "an_state": an.state_dict(),
        "opt_state": optimizer.state_dict(),
        "cw_opt_state": cw_optimizer.state_dict(),
        "epoch": end_epoch,
    }, CKPT_PATH)
    print(f"\nSaved checkpoint at epoch {end_epoch}")

    if "--eval" in sys.argv:
        results = evaluate(wm, an, domains, num_eps=3)
        print_eval(results, f"Eval (epoch {end_epoch})")


if __name__ == "__main__":
    main()
