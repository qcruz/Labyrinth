#!/usr/bin/env python3
"""Diagnostic: detailed AWE (activation-weighted edge) values per option.

For each stuck domain, generates questions, activates WM, computes option
fingerprints, and dumps the raw activation-weighted stats for correct vs
wrong options. Shows what the scoring head actually sees.

Focuses on the 3 activation-weighted channels (awe_sum, awp_sum, awf_mean)
across all bands, plus key discriminative channels from prior analysis.

Usage: python3 -u scripts/diag_awe_detail.py
"""

import sys, os, random, torch, math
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
N_QUESTIONS = 10
P = 8
K = 38

# AWE-related stat indices within each band's K=38 stats
AWE_STATS = {
    35: "awe_sum",      # log1p(sum(edge_wt * act_a * act_b))
    36: "awp_sum",      # log1p(sum(act_a * act_b / (dist + 0.1)))
    37: "awf_mean",     # log1p(act-weighted freq mean)
}

# Other discriminative stats to track
OTHER_STATS = {
    0: "act_frac",
    2: "act_mean",
    5: "act_sum",
    23: "ew_mean",
    26: "ew_sum",
    31: "act_nb_ct",
    34: "int_frac",
}

ALL_TRACKED = {**AWE_STATS, **OTHER_STATS}

DOMAINS = [
    ("Category", CategoryMembershipEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
print(f"Bands: {P} x {K} = {P*K} channels\n")

# Helper: get raw pre-log AWE components for a single option
def get_raw_awe_for_option(wm, opt_token, ctx_activation):
    """Compute raw (pre-normalization) AWE values for a single option token."""
    opt_id = wm.vocab.get(opt_token, -1)
    if opt_id < 0:
        return {"token": opt_token, "id": -1, "in_wm": False,
                "n_neighbors": 0, "n_activated_neighbors": 0,
                "raw_awe": 0.0, "raw_awp": 0.0,
                "edges_to_context": []}

    nbs = wm._neighbors.get(opt_id, set())
    act_set = set(ctx_activation.keys())

    # Find activated neighbors
    active_nbs = act_set & nbs
    edges_to_ctx = []
    raw_awe = 0.0
    raw_awp = 0.0

    for nb_id in active_nbs:
        nb_act = ctx_activation.get(nb_id, 0.0)
        if nb_act <= 0:
            continue
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, opt_id))
        if edge:
            w = edge[0]  # _E_W
            d = edge[1]  # _E_D
            nb_token = wm.reverse_vocab.get(nb_id, f"?{nb_id}")
            awe_contrib = w * 1.0 * nb_act  # opt activated at 1.0
            awp_contrib = 1.0 * nb_act / (d + 0.1)
            raw_awe += awe_contrib
            raw_awp += awp_contrib
            edges_to_ctx.append({
                "nb_token": nb_token, "nb_id": nb_id, "nb_act": nb_act,
                "edge_wt": w, "edge_dist": d,
                "awe_contrib": awe_contrib, "awp_contrib": awp_contrib,
            })

    # Sort by AWE contribution
    edges_to_ctx.sort(key=lambda e: e["awe_contrib"], reverse=True)

    return {
        "token": opt_token, "id": opt_id, "in_wm": True,
        "n_neighbors": len(nbs), "n_activated_neighbors": len(active_nbs),
        "raw_awe": raw_awe, "raw_awp": raw_awp,
        "edges_to_context": edges_to_ctx,
    }


for domain_name, env_cls, diff in DOMAINS:
    print(f"\n{'='*80}")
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

        # Print question header
        print(f"\n  Q{q}: ctx='{' '.join(ctx_tokens[:12])}...'")
        print(f"      options={options[:6]}  correct=[{correct_idx}]='{options[correct_idx]}'")

        # Print tracked channel values per option (band 0 only for compact output, plus summary)
        print(f"\n      Band 0 tracked stats (option fingerprint DIFFS from baseline):")
        print(f"      {'opt':<8} {'C':>1}", end="")
        for si in sorted(ALL_TRACKED.keys()):
            print(f" {ALL_TRACKED[si]:>9}", end="")
        print()

        for oi in range(n_opts):
            marker = "*" if oi == correct_idx else " "
            print(f"      [{oi}]{options[oi]:<4} {marker}", end="")
            for si in sorted(ALL_TRACKED.keys()):
                ch = 0 * K + si  # band 0
                val = opt_t[oi, ch].item()
                print(f" {val:>+9.4f}", end="")
            print()

        # Cross-band AWE summary
        print(f"\n      AWE across all bands (awe_sum diff per band):")
        print(f"      {'opt':<8} {'C':>1}", end="")
        for b in range(P):
            print(f"  Band{b:>1}", end="")
        print("  | TOTAL")

        for oi in range(n_opts):
            marker = "*" if oi == correct_idx else " "
            total = 0.0
            print(f"      [{oi}]{options[oi]:<4} {marker}", end="")
            for b in range(P):
                ch = b * K + 35  # awe_sum
                val = opt_t[oi, ch].item()
                total += val
                print(f" {val:>+6.3f}", end="")
            print(f"  | {total:>+7.3f}")

        # Raw AWE detail for correct answer vs top wrong
        print(f"\n      Raw AWE breakdown (pre-normalization):")
        ctx_act = dict(wm._ctx_activation)

        correct_raw = get_raw_awe_for_option(wm, options[correct_idx].split()[0], ctx_act)
        print(f"      CORRECT [{correct_idx}] '{correct_raw['token']}': "
              f"id={correct_raw['id']} nbs={correct_raw['n_neighbors']} "
              f"act_nbs={correct_raw['n_activated_neighbors']} "
              f"raw_awe={correct_raw['raw_awe']:.4f} raw_awp={correct_raw['raw_awp']:.4f}")
        for e in correct_raw["edges_to_context"][:5]:
            print(f"        → '{e['nb_token']}' (id={e['nb_id']} act={e['nb_act']:.2f} "
                  f"ew={e['edge_wt']:.3f} d={e['edge_dist']:.1f} "
                  f"awe+={e['awe_contrib']:.4f})")

        # Find highest-scoring wrong option by raw AWE
        wrong_raws = []
        for oi in range(n_opts):
            if oi == correct_idx:
                continue
            wr = get_raw_awe_for_option(wm, options[oi].split()[0], ctx_act)
            wrong_raws.append((wr["raw_awe"], oi, wr))
        wrong_raws.sort(reverse=True)

        if wrong_raws:
            _, wi, wrong_raw = wrong_raws[0]
            print(f"      TOP WRONG [{wi}] '{wrong_raw['token']}': "
                  f"id={wrong_raw['id']} nbs={wrong_raw['n_neighbors']} "
                  f"act_nbs={wrong_raw['n_activated_neighbors']} "
                  f"raw_awe={wrong_raw['raw_awe']:.4f} raw_awp={wrong_raw['raw_awp']:.4f}")
            for e in wrong_raw["edges_to_context"][:5]:
                print(f"        → '{e['nb_token']}' (id={e['nb_id']} act={e['nb_act']:.2f} "
                      f"ew={e['edge_wt']:.3f} d={e['edge_dist']:.1f} "
                      f"awe+={e['awe_contrib']:.4f})")

        # Delta
        if correct_raw["in_wm"] and wrong_raws:
            delta = correct_raw["raw_awe"] - wrong_raws[0][2]["raw_awe"]
            print(f"      Δ(correct - top_wrong) raw_awe = {delta:+.4f}")

print(f"\nDone.")
