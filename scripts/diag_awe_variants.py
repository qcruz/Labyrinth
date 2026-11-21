#!/usr/bin/env python3
"""Test 6 AWE variants for option discrimination across stuck domains.

For each domain × question, computes all variants and checks if the correct
option ranks #1. Also measures per-call timing.

Variants:
  V0: Current AWE (baseline)
  V1: Node-normalized AWE (edge_wt / max_edge_wt_for_node)
  V2: Context-exclusive AWE (only direct context tokens, act=1.0)
  V3: Distance-weighted AWE (edge_wt / (edge_dist + 0.1))
  V4: Inverse-freq weighted AWE (edge_wt / log1p(nb_freq))
  V5: Context ratio (AWE_to_context / AWE_to_all_activated)
  V6: Differential AWE (option+context AWE minus option-alone AWE)

Usage: python3 -u scripts/diag_awe_variants.py
"""

import sys, os, random, torch, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.category_membership import CategoryMembershipEnv
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.advanced_math import AdvancedMathEnv
from src.environments.wiki_completion import WikiCompletionEnv

random.seed(42)
torch.manual_seed(42)

CKPT_PATH = "checkpoints/incremental_v43_ctx_only.pt"
N_QUESTIONS = 30

_E_W = 0
_E_D = 1
_E_C = 2
_E_R = 3

DOMAINS = [
    ("Category", CategoryMembershipEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

VARIANT_NAMES = [
    "V0:Current",
    "V1:NodeNorm",
    "V2:CtxOnly",
    "V3:DistWt",
    "V4:InvFreq",
    "V5:CtxRatio",
    "V6:Diffrnl",
]

print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges\n")

# Precompute max edge weight per node for V1
max_ew_per_node = {}
for (a, b), edge in wm._edges.items():
    w = edge[_E_W]
    if a not in max_ew_per_node or w > max_ew_per_node[a]:
        max_ew_per_node[a] = w
    if b not in max_ew_per_node or w > max_ew_per_node[b]:
        max_ew_per_node[b] = w


def compute_awe_variants(wm, opt_token, ctx_activation, direct_ctx_ids):
    """Compute all 6 AWE variants for a single option token.

    direct_ctx_ids: set of node IDs that are directly in context (act=1.0)
    Returns list of 7 floats (V0-V6).
    """
    opt_id = wm.vocab.get(opt_token, -1)
    if opt_id < 0:
        return [0.0] * 7

    nbs = wm._neighbors.get(opt_id, set())
    act_set = set(ctx_activation.keys())
    active_nbs = act_set & nbs

    v0 = 0.0  # Current: sum(ew * act_a * act_b)
    v1 = 0.0  # Node-normalized: sum((ew/max_ew) * act_a * act_b)
    v2 = 0.0  # Context-exclusive: only direct context tokens
    v3 = 0.0  # Distance-weighted: sum(ew / (dist+0.1) * act_a * act_b)
    v4 = 0.0  # Inverse-freq: sum(ew / log1p(nb_freq) * act_a * act_b)
    v5_ctx = 0.0  # Numerator for context ratio
    v5_all = 0.0  # Denominator for context ratio

    opt_act = 1.0  # option activated at full strength in simulation

    for nb_id in active_nbs:
        nb_act = ctx_activation.get(nb_id, 0.0)
        if nb_act <= 0:
            continue
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if not edge:
            continue

        w = edge[_E_W]
        d = edge[_E_D]
        contrib_base = w * opt_act * nb_act

        # V0: current
        v0 += contrib_base

        # V1: node-normalized
        max_w = max_ew_per_node.get(opt_id, 1.0)
        v1 += (w / max(max_w, 1e-6)) * opt_act * nb_act

        # V2: context-exclusive (only direct context, not spread)
        if nb_id in direct_ctx_ids:
            v2 += contrib_base

        # V3: distance-weighted
        v3 += (w / (d + 0.1)) * opt_act * nb_act

        # V4: inverse-freq weighted
        nb_freq = wm._node_frequency[nb_id] if nb_id < len(wm._node_frequency) else 1.0
        v4 += (w / max(math.log1p(nb_freq), 0.1)) * opt_act * nb_act

        # V5: context ratio components
        if nb_id in direct_ctx_ids:
            v5_ctx += contrib_base
        v5_all += contrib_base

    v5 = v5_ctx / max(v5_all, 1e-6) if v5_all > 0 else 0.0

    return [v0, v1, v2, v3, v4, v5, 0.0]  # V6 computed separately


def compute_v6_differential(wm, opt_token, ctx_activation, direct_ctx_ids):
    """V6: Differential AWE — AWE with context minus AWE without context.

    'Without context' = only the option token activated (+ its 1-hop spread).
    """
    opt_id = wm.vocab.get(opt_token, -1)
    if opt_id < 0:
        return 0.0

    nbs = wm._neighbors.get(opt_id, set())

    # AWE with context (same as V0)
    act_set = set(ctx_activation.keys())
    active_nbs_ctx = act_set & nbs
    awe_with = 0.0
    for nb_id in active_nbs_ctx:
        nb_act = ctx_activation.get(nb_id, 0.0)
        if nb_act <= 0:
            continue
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if edge:
            awe_with += edge[_E_W] * 1.0 * nb_act

    # AWE without context (option alone + 1-hop spread at 0.3)
    solo_act = {opt_id: 1.0}
    for nb_id in nbs:
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if edge:
            spread = min(edge[_E_W] * 0.3, 0.3)
            solo_act[nb_id] = max(solo_act.get(nb_id, 0.0), spread)

    solo_set = set(solo_act.keys())
    solo_nbs = solo_set & nbs
    awe_without = 0.0
    for nb_id in solo_nbs:
        nb_act = solo_act.get(nb_id, 0.0)
        if nb_act <= 0:
            continue
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if edge:
            awe_without += edge[_E_W] * 1.0 * nb_act

    return awe_with - awe_without


# Main loop
all_results = {v: {} for v in range(7)}  # variant -> domain -> (rank1, total)
timing = {v: 0.0 for v in range(7)}
timing_calls = 0

for domain_name, env_cls, diff in DOMAINS:
    print(f"Testing {domain_name}...")

    try:
        env = env_cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = env_cls(difficulty=diff)
        except TypeError:
            env = env_cls()
    env.set_tools(wm)

    rank1_counts = [0] * 7
    valid_q = 0
    n_opts_last = 5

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

        # Direct context IDs (tokens activated at 1.0, not spread)
        direct_ctx_ids = set()
        for t in ctx_tokens:
            tid = wm.vocab.get(t, -1)
            if tid >= 0:
                direct_ctx_ids.add(tid)

        ctx_act = dict(wm._ctx_activation)
        n_opts = len(options)
        n_opts_last = n_opts
        valid_q += 1

        # Compute all variants for all options
        variant_scores = [[] for _ in range(7)]

        for oi in range(n_opts):
            opt_tok = options[oi].split()[0]

            # V0-V5
            t0 = time.perf_counter()
            scores = compute_awe_variants(wm, opt_tok, ctx_act, direct_ctx_ids)
            t_v05 = time.perf_counter() - t0

            # V6
            t0 = time.perf_counter()
            scores[6] = compute_v6_differential(wm, opt_tok, ctx_act, direct_ctx_ids)
            t_v6 = time.perf_counter() - t0

            for v in range(7):
                variant_scores[v].append(scores[v])

            # Timing (amortize V0-V5 evenly)
            per_v = t_v05 / 6
            for v in range(6):
                timing[v] += per_v
            timing[6] += t_v6
            timing_calls += 1

        # Check rank-1 for each variant
        for v in range(7):
            scores = variant_scores[v]
            correct_score = scores[correct_idx]
            rank = sum(1 for s in scores if s >= correct_score)
            if rank == 1:
                rank1_counts[v] += 1

    for v in range(7):
        all_results[v][domain_name] = (rank1_counts[v], valid_q, n_opts_last)

    # Print per-domain results
    pcts = []
    for v in range(7):
        r1, tot, no = all_results[v][domain_name]
        pct = r1 / tot * 100 if tot > 0 else 0
        pcts.append(f"{pct:.0f}%")
    random_pct = 100 / n_opts_last
    print(f"  {valid_q}q {n_opts_last}opt (random={random_pct:.0f}%): " + "  ".join(
        f"{VARIANT_NAMES[v]}={pcts[v]}" for v in range(7)))


# Summary table
print(f"\n{'='*100}")
print(f"SUMMARY — Rank-1 accuracy by AWE variant")
print(f"{'='*100}")

header = f"{'Domain':<12} {'Q':>3} {'Opts':>4} {'Rand':>5}"
for v in range(7):
    header += f" {VARIANT_NAMES[v]:>11}"
print(header)
print("-" * len(header))

# Per-domain rows
for domain_name, _, _ in DOMAINS:
    r1_0, tot, no = all_results[0][domain_name]
    if tot == 0:
        continue
    row = f"{domain_name:<12} {tot:>3} {no:>4} {100/no:>4.0f}%"
    for v in range(7):
        r1, _, _ = all_results[v][domain_name]
        pct = r1 / tot * 100
        row += f" {pct:>10.0f}%"
    print(row)

# Totals
print("-" * len(header))
row = f"{'TOTAL':<12} {'':>3} {'':>4} {'':>5}"
for v in range(7):
    total_r1 = sum(r1 for r1, _, _ in all_results[v].values())
    total_q = sum(tot for _, tot, _ in all_results[v].values())
    pct = total_r1 / total_q * 100 if total_q > 0 else 0
    row += f" {pct:>10.0f}%"
print(row)

# Timing
print(f"\n{'='*100}")
print(f"TIMING — per option-token (avg over {timing_calls} calls)")
print(f"{'='*100}")
for v in range(7):
    t = timing[v] / max(timing_calls, 1) * 1000
    print(f"  {VARIANT_NAMES[v]:<14} {t:.3f} ms/option")

print("\nDone.")
