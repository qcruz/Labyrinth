#!/usr/bin/env python3
"""Diagnostic: analyze signal quality for stuck domains.

For each domain, generates N questions, activates WM, computes band fingerprint
diffs, and reports:
  1. Raw signal rank-1 rate (is correct option highest by signal sum?)
  2. Per-band discrimination (which of the 8 bands separate correct from wrong?)
  3. Scoring AN prediction accuracy (does the trained scorer pick correctly?)
  4. Sample questions with detailed signal breakdown

Usage: python3 -u scripts/diag_stuck_domains.py
"""

import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net.transformer_action_network import TransformerActionNetwork
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.wiki_completion import WikiCompletionEnv
from scripts.train_focused import build_an

random.seed(42)
torch.manual_seed(42)

CKPT_PATH = "checkpoints/incremental_v43_ctx_only.pt"
N_QUESTIONS = 30
P = 8   # bands
K = 42  # stats per band

DOMAINS = [
    ("Category", CategoryMembershipEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

# Band stat names (K=38 per band)
STAT_NAMES = [
    # Activation shape (6)
    "mean_act", "max_act", "act_count", "act_density", "act_std", "act_top3_mean",
    # Node properties (17)
    "mean_freq", "mean_rec", "mean_stab", "mean_nb_count", "mean_total_wt",
    "freq_std", "rec_std", "stab_std", "nb_count_std", "total_wt_std",
    "max_freq", "max_rec", "max_stab", "max_nb_count", "max_total_wt",
    "min_freq", "min_rec",
    # Edge properties (8)
    "mean_edge_wt", "mean_edge_rec", "mean_edge_dist", "mean_edge_cnt",
    "edge_wt_std", "edge_rec_std", "max_edge_wt", "max_edge_rec",
    # Counts (1)
    "n_edges",
    # Chains (3)
    "chain_len", "chain_count", "chain_ratio",
    # Act-weighted (3)
    "aw_edge_wt", "aw_nb_act", "aw_overlap",
    # Context-exclusive (2)
    "ctx_only_awe", "diff_awe",
    # Structural (2)
    "triangle_closure", "recency_grad_align",
]

# Load checkpoint
print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)

wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

# Build scoring AN and load weights
scoring_an = build_an(wm)
if "scoring_an_state" in ckpt:
    scoring_an.load_state_dict(ckpt["scoring_an_state"], strict=False)
    print("Scoring AN loaded")
else:
    print("No scoring AN in checkpoint — using random weights")

print(f"\nDiagnosing {len(DOMAINS)} domains × {N_QUESTIONS} questions")
print(f"Band fingerprint: {P} bands × {K} stats = {P*K} channels + ctrl_id + activation_rank")
print()

all_results = []

for domain_name, env_cls, diff in DOMAINS:
    print(f"{'='*80}")
    print(f"  {domain_name} D{diff}")
    print(f"{'='*80}")

    try:
        env = env_cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = env_cls(difficulty=diff)
        except TypeError:
            env = env_cls()
    env.set_tools(wm)

    # Per-band accumulators
    band_correct_sums = [[0.0] * K for _ in range(P)]
    band_wrong_sums = [[0.0] * K for _ in range(P)]
    correct_counts = 0
    wrong_counts = 0

    raw_rank1 = 0
    scorer_rank1 = 0
    valid_q = 0
    sample_details = []  # first 3 questions with full detail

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

        context = env.context_tokens
        ctx_tokens = [t for t in context if t]

        if not ctx_tokens:
            continue

        wm.clear_context_activation()
        wm.activate_context(ctx_tokens)

        opt_tokens = []
        for o in options:
            parts = o.split() if ' ' in o else [o]
            opt_tokens.append(parts[:1])

        try:
            ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)
        except Exception as e:
            print(f"  Q{q}: ERROR {e}")
            continue

        if opt_t is None or opt_t.numel() == 0:
            continue

        n_opts = len(options)
        valid_q += 1

        # Raw signal analysis: sum of all band diff channels (excluding ctrl_id, activation_rank)
        n_data = P * K  # 304
        data_channels = opt_t[:n_opts, :n_data]
        raw_scores = data_channels.sum(dim=1)
        raw_rank = (raw_scores >= raw_scores[correct_idx]).sum().item()
        if raw_rank == 1:
            raw_rank1 += 1

        # Scoring AN prediction
        with torch.no_grad():
            logits, _ = scoring_an((ctx_t.unsqueeze(0), opt_t[:n_opts].unsqueeze(0)))
            scorer_pick = logits.squeeze(0).argmax().item()
        if scorer_pick == correct_idx:
            scorer_rank1 += 1

        # Accumulate per-band stats
        for band in range(P):
            start = band * K
            end = start + K
            for s in range(K):
                ch = start + s
                vals = opt_t[:n_opts, ch].tolist()
                if correct_idx < len(vals):
                    band_correct_sums[band][s] += vals[correct_idx]
                    for i in range(n_opts):
                        if i != correct_idx:
                            band_wrong_sums[band][s] += vals[i]
        correct_counts += 1
        wrong_counts += (n_opts - 1)

        # Save first 3 for detailed output
        if len(sample_details) < 3:
            sample_details.append({
                "q": q, "ctx": " ".join(ctx_tokens[:10]),
                "opts": options[:5], "correct_idx": correct_idx,
                "correct": options[correct_idx],
                "raw_rank": raw_rank,
                "scorer_pick": scorer_pick,
                "raw_scores": raw_scores[:n_opts].tolist(),
            })

    if valid_q == 0:
        print(f"  No valid questions generated")
        all_results.append({"name": domain_name, "valid": 0})
        continue

    raw_pct = raw_rank1 / valid_q * 100
    scorer_pct = scorer_rank1 / valid_q * 100
    random_pct = 100.0 / (n_opts if n_opts > 0 else 5)

    print(f"\n  Results ({valid_q} questions, {n_opts} options):")
    print(f"    Raw signal rank-1:   {raw_rank1}/{valid_q} = {raw_pct:.0f}% (random={random_pct:.0f}%)")
    print(f"    Scoring AN rank-1:   {scorer_rank1}/{valid_q} = {scorer_pct:.0f}% (random={random_pct:.0f}%)")

    # Per-band discrimination
    print(f"\n  Per-band discrimination (correct_mean - wrong_mean):")
    band_summaries = []
    for band in range(P):
        band_deltas = []
        for s in range(K):
            c_mean = band_correct_sums[band][s] / max(correct_counts, 1)
            w_mean = band_wrong_sums[band][s] / max(wrong_counts, 1)
            band_deltas.append(c_mean - w_mean)

        avg_delta = sum(abs(d) for d in band_deltas) / K
        n_pro = sum(1 for d in band_deltas if d > 0.001)
        n_anti = sum(1 for d in band_deltas if d < -0.001)
        top_stat_idx = max(range(K), key=lambda i: abs(band_deltas[i]))
        top_stat_name = STAT_NAMES[top_stat_idx] if top_stat_idx < len(STAT_NAMES) else f"stat{top_stat_idx}"
        top_delta = band_deltas[top_stat_idx]

        band_summaries.append({
            "band": band, "avg_delta": avg_delta, "n_pro": n_pro, "n_anti": n_anti,
            "top_stat": top_stat_name, "top_delta": top_delta,
        })

        print(f"    Band {band}: avg|Δ|={avg_delta:.4f}  {n_pro}pro/{n_anti}anti  "
              f"top={top_stat_name} Δ={top_delta:+.4f}")

    # Sample questions
    print(f"\n  Sample questions:")
    for s in sample_details:
        marker = "CORRECT" if s["scorer_pick"] == s["correct_idx"] else "WRONG"
        print(f"    Q{s['q']}: ctx='{s['ctx']}...'")
        print(f"      options={s['opts']}")
        print(f"      correct=[{s['correct_idx']}]='{s['correct']}'  "
              f"raw_rank={s['raw_rank']}  scorer={s['scorer_pick']}({marker})")
        raw_str = " ".join(f"[{i}]={v:.2f}" for i, v in enumerate(s["raw_scores"]))
        print(f"      raw_scores: {raw_str}")

    all_results.append({
        "name": domain_name, "valid": valid_q, "n_opts": n_opts,
        "raw_pct": raw_pct, "scorer_pct": scorer_pct,
        "bands": band_summaries,
    })
    print()

# ── Summary table ──
print(f"\n{'='*80}")
print(f"Summary — Stuck Domain Signal Audit")
print(f"{'='*80}")
print(f"{'Domain':<12} {'Q':>3} {'Opts':>4} {'RawR1':>7} {'ScorerR1':>9} {'Random':>7} | {'Best Band'}")
print(f"{'-'*12} {'-'*3} {'-'*4} {'-'*7} {'-'*9} {'-'*7} | {'-'*30}")
for r in all_results:
    if r["valid"] == 0:
        print(f"{r['name']:<12} SKIP")
        continue
    best_band = max(r["bands"], key=lambda b: b["avg_delta"])
    print(f"{r['name']:<12} {r['valid']:>3} {r['n_opts']:>4} {r['raw_pct']:>6.0f}% {r['scorer_pct']:>8.0f}% "
          f"{100/r['n_opts']:>6.0f}% | Band {best_band['band']} Δ={best_band['avg_delta']:.4f} "
          f"({best_band['top_stat']} {best_band['top_delta']:+.4f})")

print("\nDone.")
