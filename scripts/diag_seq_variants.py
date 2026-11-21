#!/usr/bin/env python3
"""Test sliding-window-equivalent AWE variants for Sequence domain.

Variants:
  V0: Current AWE (baseline)
  V2: ctx_only_awe (already added)
  VA: Recency-weighted ctx_only_awe (weight by activation value, emphasizes last token)
  VB: Max single edge to high-activation neighbor (max ew to any nb with act>=1.0)
  VD: Highest-activation neighbor edge (ew to the single neighbor with max activation)
  VU: User variant — recency-weighted ctx_awe MINUS sum of inactive edge weights.
      Recency weighting pushes up sequence-extending options closest to front.
      Subtracting inactive edges penalizes "bookend" tokens (common tokens with
      many non-context connections). End-of-sequence tokens have fewer inactive edges.

Also tests on Category/Equiv/AdvMath to check for regressions.

Usage: python3 -u scripts/diag_seq_variants.py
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

DOMAINS = [
    ("Sequence", SequenceCompletionEnv, 1),
    ("Category", CategoryMembershipEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

VARIANT_NAMES = [
    "V0:Current",
    "V2:CtxOnly",
    "VA:RecWt",
    "VB:MaxEdge",
    "VD:HiActNb",
    "VU:Rec-Inact",
]
N_VARIANTS = len(VARIANT_NAMES)

print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges\n")


def compute_variants(wm, opt_token, ctx_activation, direct_ctx_ids):
    """Compute all variant scores for a single option token."""
    opt_id = wm.vocab.get(opt_token, -1)
    if opt_id < 0:
        return [0.0] * N_VARIANTS

    nbs = wm._neighbors.get(opt_id, set())
    act_set = set(ctx_activation.keys())
    active_nbs = act_set & nbs

    v0 = 0.0   # Current AWE
    v2 = 0.0   # ctx_only_awe
    va = 0.0   # Recency-weighted ctx_only_awe
    vb = 0.0   # Max single edge to high-act neighbor
    vd = 0.0   # Edge to highest-activation neighbor
    vd_best_act = -1.0

    # Sum of inactive edge weights (edges to NON-activated neighbors)
    inactive_ew_sum = 0.0
    inactive_ct = 0

    for nb_id in nbs:
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if not edge:
            continue
        w = edge[_E_W]
        nb_act = ctx_activation.get(nb_id, 0.0)

        if nb_act > 0:
            # Activated neighbor
            v0 += w * 1.0 * nb_act

            if nb_id in direct_ctx_ids:
                v2 += w * 1.0 * nb_act
                # VA: weight by activation (recency proxy — last token has highest act)
                va += w * nb_act * nb_act  # squared act emphasizes recency more

            # VB: max edge to any direct context neighbor
            if nb_id in direct_ctx_ids and nb_act >= 0.5:
                if w > vb:
                    vb = w

            # VD: edge to the single highest-activation neighbor
            if nb_act > vd_best_act:
                vd_best_act = nb_act
                vd = w
        else:
            # Inactive neighbor — accumulate for VU penalty
            inactive_ew_sum += w
            inactive_ct += 1

    # VU: recency-weighted ctx_awe minus inactive edge weight average
    inactive_avg = inactive_ew_sum / max(inactive_ct, 1)
    vu = va - inactive_avg

    return [v0, v2, va, vb, vd, vu]


# Main loop
all_results = {v: {} for v in range(N_VARIANTS)}
timing = [0.0] * N_VARIANTS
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

    rank1_counts = [0] * N_VARIANTS
    valid_q = 0
    n_opts_last = 5
    # For detailed output on first 3 Sequence questions
    show_detail = (domain_name == "Sequence")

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

        direct_ctx_ids = set()
        for t in ctx_tokens:
            tid = wm.vocab.get(t, -1)
            if tid >= 0:
                direct_ctx_ids.add(tid)

        ctx_act = dict(wm._ctx_activation)
        n_opts = len(options)
        n_opts_last = n_opts
        valid_q += 1

        variant_scores = [[] for _ in range(N_VARIANTS)]

        for oi in range(n_opts):
            opt_tok = options[oi].split()[0]
            t0 = time.perf_counter()
            scores = compute_variants(wm, opt_tok, ctx_act, direct_ctx_ids)
            elapsed = time.perf_counter() - t0

            for v in range(N_VARIANTS):
                variant_scores[v].append(scores[v])
            for v in range(N_VARIANTS):
                timing[v] += elapsed / N_VARIANTS
            timing_calls += 1

        # Show detail for first 3 Sequence questions
        if show_detail and q < 5:
            print(f"  Q{q}: {' '.join(ctx_tokens[:8])}  correct=[{correct_idx}]={options[correct_idx]}")
            for oi in range(n_opts):
                m = "*" if oi == correct_idx else " "
                vals = " ".join(f"{VARIANT_NAMES[v].split(':')[1]}={variant_scores[v][oi]:>+8.2f}" for v in range(N_VARIANTS))
                print(f"    [{oi}]{options[oi]:>4} {m} {vals}")

        # Check rank-1
        for v in range(N_VARIANTS):
            scores = variant_scores[v]
            correct_score = scores[correct_idx]
            rank = sum(1 for s in scores if s >= correct_score)
            if rank == 1:
                rank1_counts[v] += 1

    for v in range(N_VARIANTS):
        all_results[v][domain_name] = (rank1_counts[v], valid_q, n_opts_last)

    pcts = [f"{rank1_counts[v]/valid_q*100:.0f}%" if valid_q > 0 else "N/A" for v in range(N_VARIANTS)]
    random_pct = 100 / n_opts_last
    print(f"  {valid_q}q {n_opts_last}opt (rand={random_pct:.0f}%): " + "  ".join(
        f"{VARIANT_NAMES[v]}={pcts[v]}" for v in range(N_VARIANTS)))
    print()

# Summary
print(f"{'='*100}")
print(f"SUMMARY — Rank-1 accuracy")
print(f"{'='*100}")

header = f"{'Domain':<12} {'Q':>3} {'Opt':>3} {'Rand':>5}"
for v in range(N_VARIANTS):
    header += f" {VARIANT_NAMES[v]:>12}"
print(header)
print("-" * len(header))

for domain_name, _, _ in DOMAINS:
    r1_0, tot, no = all_results[0][domain_name]
    if tot == 0:
        continue
    row = f"{domain_name:<12} {tot:>3} {no:>3} {100/no:>4.0f}%"
    for v in range(N_VARIANTS):
        r1, _, _ = all_results[v][domain_name]
        pct = r1 / tot * 100
        row += f" {pct:>11.0f}%"
    print(row)

print("-" * len(header))
row = f"{'TOTAL':<12} {'':>3} {'':>3} {'':>5}"
for v in range(N_VARIANTS):
    total_r1 = sum(r1 for r1, _, _ in all_results[v].values())
    total_q = sum(tot for _, tot, _ in all_results[v].values())
    pct = total_r1 / total_q * 100 if total_q > 0 else 0
    row += f" {pct:>11.0f}%"
print(row)

# Timing
print(f"\nTIMING — per option ({timing_calls} calls):")
for v in range(N_VARIANTS):
    t = timing[v] / max(timing_calls, 1) * 1000
    print(f"  {VARIANT_NAMES[v]:<14} {t:.4f} ms")

print("\nDone.")
