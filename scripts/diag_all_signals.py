#!/usr/bin/env python3
"""Cross-domain signal audit.

For each MC domain, generates 20 questions at D1, activates WM,
computes per-channel discrimination (correct vs wrong delta, rank1).
Prints a summary table showing which domains have signal and which don't.

Skips non-MC domains (Fidelity, GenTrain at high levels).
"""

import sys, os, random, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.gap_detection import GapDetectionEnv
from src.environments.kinship_reasoning import KinshipReasoningEnv
from src.environments.memory_test import MemoryTestEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.logic_puzzles import LogicPuzzleEnv
from src.environments.wiki_completion import WikiCompletionEnv
from src.environments.word_relations import WordRelationsEnv
from src.environments.reading_comprehension import ReadingComprehensionEnv
from src.environments.confidence_calibration import ConfidenceCalibrationEnv
from src.environments.episodic_recall import EpisodicRecallEnv
from src.environments.signal_recognition import SignalRecognitionEnv
from src.environments.comedy_relation import ComedyRelationEnv
from src.environments.analogy import AnalogyEnv

# Load leading WM
wm_path = "checkpoints/leading_wm.pt"
if not os.path.exists(wm_path):
    print(f"No WM at {wm_path}")
    sys.exit(1)

wm = TokenGraphWorldModel()
state = torch.load(wm_path, weights_only=False)
if "world_model" in state:
    wm.load_state_dict(state["world_model"])
else:
    wm.load_state_dict(state)
print(f"WM: {len(wm.vocab)} nodes, {len(wm._edges)} edges\n")

# Domains to audit (MC-only, D1)
DOMAINS = [
    ("FactsQA", FactsQAEnv, 1),
    ("Category", CategoryMembershipEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("TokenMath", TokenMathEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("Kinship", KinshipReasoningEnv, 1),
    ("GapDetect", GapDetectionEnv, 1),
    ("Memory", MemoryTestEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("Logic", LogicPuzzleEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
    ("WordRel", WordRelationsEnv, 1),
    ("ReadComp", ReadingComprehensionEnv, 1),
    ("ConfCal", ConfidenceCalibrationEnv, 1),
    ("EpiRecall", EpisodicRecallEnv, 1),
    ("SignalRec", SignalRecognitionEnv, 1),
    ("Comedy", ComedyRelationEnv, 1),
    ("Analogy", AnalogyEnv, 1),
]

N_QUESTIONS = 20
NUM_DATA_CH = 51  # K stats per band (band 0 used for diagnostic)

CH_NAMES = [
    # Activation shape (0-5)
    "act_fraction", "mean_act_idx", "act_mean", "act_min", "act_max", "act_sum",
    # Frequency (6-9)
    "freq_mean", "freq_min", "freq_max", "freq_sum",
    # Recency (10-13)
    "rec_mean", "rec_min", "rec_max", "rec_sum",
    # Stability (14-16)
    "stab_mean", "stab_min", "stab_max",
    # Familiarity (17-19)
    "fam_mean", "fam_min", "fam_max",
    # Seq count (20-22)
    "seq_mean", "seq_min", "seq_max",
    # Edge weight (23-26)
    "ew_mean", "ew_min", "ew_max", "ew_sum",
    # Edge distance (27-29)
    "ed_mean", "ed_min", "ed_max",
    # Edge recency (30)
    "edge_rec_mean",
    # Counts (31)
    "act_nb_count",
    # Chains (32-34)
    "max_chain", "chain_count", "interior_frac",
    # Activation-weighted (35-37)
    "awe_sum", "awp_prox", "awf_freq",
    # Context-exclusive (38-39)
    "ctx_awe", "diff_awe",
    # Structural (40-41)
    "triangle", "rec_grad_align",
    # Directional (42-43)
    "out_awe", "in_awe",
    # New discriminative (44-50)
    "opt_nb_act", "seq_chain", "harmonic_ovlp", "act_exclusion",
    "gap_bridge", "triang_density", "inv_freq_awe",
]

# Top channels to report per domain
TOP_K = 5

domain_results = []

for name, cls, diff in DOMAINS:
    try:
        env = cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = cls(difficulty=diff)
        except TypeError:
            env = cls()
    env.set_tools(wm)

    correct_sums = [0.0] * NUM_DATA_CH
    wrong_sums = [0.0] * NUM_DATA_CH
    correct_counts = 0
    wrong_counts = 0
    rank1_hits = [0] * NUM_DATA_CH
    n_opts_total = 0
    valid_q = 0
    sample_q = None

    for q in range(N_QUESTIONS):
        try:
            env._on_reset()
        except Exception:
            break

        try:
            options, correct_idx = env._get_content_options()
        except Exception:
            continue

        if not options or len(options) < 2:
            continue
        if all(o == options[0] for o in options):
            continue

        context = env.context_tokens
        ctx_tokens = [t for t in context if t not in ("___", "?", "_")]

        if not ctx_tokens:
            continue

        wm.clear_context_activation()
        wm.activate_context(ctx_tokens)

        opt_tokens = []
        for o in options:
            parts = o.split() if ' ' in o else [o]
            opt_tokens.append(parts[:1])  # first token only for WM lookup

        try:
            ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)
        except Exception:
            continue

        if opt_t is None or opt_t.numel() == 0:
            continue

        n_opts = len(options)
        n_opts_total += n_opts
        valid_q += 1

        if sample_q is None:
            sample_q = {
                "ctx": " ".join(ctx_tokens[:8]),
                "opts": options[:5],
                "correct": options[correct_idx] if correct_idx < len(options) else "?",
                "n_opts": n_opts,
            }

        for ch in range(NUM_DATA_CH):
            vals = opt_t[:n_opts, ch].tolist()
            if correct_idx >= len(vals):
                continue
            correct_val = vals[correct_idx]
            wrong_vals = [vals[i] for i in range(n_opts) if i != correct_idx]

            correct_sums[ch] += correct_val
            wrong_sums[ch] += sum(wrong_vals)
            if correct_val >= max(vals):
                rank1_hits[ch] += 1

        correct_counts += 1
        wrong_counts += (n_opts - 1)

    if valid_q == 0:
        domain_results.append({
            "name": name, "valid_q": 0, "n_opts": 0,
            "top_channels": [], "n_pro": 0, "n_anti": 0,
            "n_strong": 0, "sample": None,
        })
        continue

    avg_opts = n_opts_total / valid_q

    channels = []
    for ch in range(NUM_DATA_CH):
        c_mean = correct_sums[ch] / correct_counts
        w_mean = wrong_sums[ch] / wrong_counts if wrong_counts > 0 else 0
        delta = c_mean - w_mean
        direction = "PRO" if delta > 0.005 else ("ANTI" if delta < -0.005 else "FLAT")
        channels.append({
            "ch": ch, "name": CH_NAMES[ch],
            "delta": delta, "dir": direction,
            "rank1": rank1_hits[ch], "c_mean": c_mean, "w_mean": w_mean,
        })

    channels.sort(key=lambda x: abs(x["delta"]), reverse=True)
    n_pro = sum(1 for c in channels if c["dir"] == "PRO")
    n_anti = sum(1 for c in channels if c["dir"] == "ANTI")
    n_strong = sum(1 for c in channels if c["rank1"] >= valid_q * 0.6)

    domain_results.append({
        "name": name, "valid_q": valid_q, "n_opts": avg_opts,
        "top_channels": channels[:TOP_K],
        "n_pro": n_pro, "n_anti": n_anti, "n_strong": n_strong,
        "sample": sample_q,
    })

    # Progress
    top1 = channels[0]
    print(f"  {name:12s}: {valid_q}q, {avg_opts:.0f}opts | "
          f"best={top1['name']} {top1['delta']:+.3f} {top1['rank1']}/{valid_q} | "
          f"{n_pro}PRO {n_anti}ANTI {n_strong}strong")

# ── Summary table ──
print(f"\n{'='*100}")
print(f"Cross-Domain Signal Audit — {len(DOMAINS)} domains × {N_QUESTIONS} questions, leading WM ({len(wm.vocab)} nodes)")
print(f"{'='*100}")
print(f"{'Domain':<12} {'Q':>3} {'Opts':>4} {'PRO':>4} {'ANTI':>4} {'Strong':>6} | {'Top Channel':<20} {'Delta':>7} {'R1':>5} | {'#2':<18} {'Delta':>7} {'R1':>5}")
print(f"{'-'*12} {'-'*3} {'-'*4} {'-'*4} {'-'*4} {'-'*6} | {'-'*20} {'-'*7} {'-'*5} | {'-'*18} {'-'*7} {'-'*5}")

for r in domain_results:
    if r["valid_q"] == 0:
        print(f"{r['name']:<12} {'SKIP':>3}")
        continue
    t = r["top_channels"]
    t1 = t[0] if len(t) > 0 else {"name": "-", "delta": 0, "rank1": 0}
    t2 = t[1] if len(t) > 1 else {"name": "-", "delta": 0, "rank1": 0}
    print(f"{r['name']:<12} {r['valid_q']:>3} {r['n_opts']:>4.0f} {r['n_pro']:>4} {r['n_anti']:>4} {r['n_strong']:>6} | "
          f"{t1['name']:<20} {t1['delta']:>+7.3f} {t1['rank1']:>3}/{r['valid_q']:<2}| "
          f"{t2['name']:<18} {t2['delta']:>+7.3f} {t2['rank1']:>3}/{r['valid_q']}")

# ── Per-channel cross-domain summary ──
print(f"\n{'='*100}")
print(f"Per-Channel Summary — how often each channel is top-1 or top-3 discriminator across domains")
print(f"{'='*100}")

ch_top1 = [0] * NUM_DATA_CH
ch_top3 = [0] * NUM_DATA_CH
ch_pro_count = [0] * NUM_DATA_CH
ch_avg_delta = [0.0] * NUM_DATA_CH
n_valid = sum(1 for r in domain_results if r["valid_q"] > 0)

for r in domain_results:
    if r["valid_q"] == 0:
        continue
    for rank, c in enumerate(r["top_channels"]):
        if rank == 0:
            ch_top1[c["ch"]] += 1
        if rank < 3:
            ch_top3[c["ch"]] += 1

# Count PRO across all domains
for r in domain_results:
    if r["valid_q"] == 0:
        continue
    for c in r["top_channels"][:NUM_DATA_CH]:  # all channels
        pass  # already counted in domain loop

# Recompute from raw
for r in domain_results:
    if r["valid_q"] == 0:
        continue
    # Need full channel list, not just top_k
    # We only stored top_k, so approximate from what we have

print(f"{'Channel':<20} {'Top1':>5} {'Top3':>5}")
print(f"{'-'*20} {'-'*5} {'-'*5}")
ranked = sorted(range(NUM_DATA_CH), key=lambda i: (ch_top1[i], ch_top3[i]), reverse=True)
for ch in ranked:
    if ch_top1[ch] > 0 or ch_top3[ch] > 0:
        print(f"{CH_NAMES[ch]:<20} {ch_top1[ch]:>5} {ch_top3[ch]:>5}")

# ── Sample questions ──
print(f"\n{'='*100}")
print(f"Sample Questions (1 per domain)")
print(f"{'='*100}")
for r in domain_results:
    s = r.get("sample")
    if s:
        print(f"  {r['name']:<12}: ctx=\"{s['ctx'][:50]}...\"  opts={s['opts'][:4]}  correct={s['correct']}  ({s['n_opts']} opts)")
