#!/usr/bin/env python3
"""Sweep context activation decay values and test recency-weighted variants.

For each decay value, re-activates context, then tests VA (recency-weighted
ctx_only_awe) and VU (recency-weighted minus inactive edge avg) on all 5 domains.

Usage: python3 -u scripts/diag_decay_sweep.py
"""

import sys, os, random, torch, time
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

DOMAINS = [
    ("Sequence", SequenceCompletionEnv, 1),
    ("Category", CategoryMembershipEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

DECAY_VALUES = [0.99999, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3]

VARIANT_NAMES = ["V2:CtxOnly", "VA:RecWt", "VU:Rec-Inact"]
N_V = len(VARIANT_NAMES)

print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
print(f"Current decay: {wm._ctx_activation_decay}")
print()

# Pre-generate all questions so they're identical across decay values
all_questions = {}
for domain_name, env_cls, diff in DOMAINS:
    try:
        env = env_cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = env_cls(difficulty=diff)
        except TypeError:
            env = env_cls()
    env.set_tools(wm)

    questions = []
    random.seed(42)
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
        questions.append((ctx_tokens, options, correct_idx))
    all_questions[domain_name] = questions


def compute_scores(wm, opt_token, ctx_activation, direct_ctx_ids):
    opt_id = wm.vocab.get(opt_token, -1)
    if opt_id < 0:
        return [0.0] * N_V

    nbs = wm._neighbors.get(opt_id, set())

    v2 = 0.0  # ctx_only (no recency weight)
    va = 0.0  # recency-weighted
    inactive_ew_sum = 0.0
    inactive_ct = 0

    for nb_id in nbs:
        edge = wm._edges.get((opt_id, nb_id)) or wm._edges.get((nb_id, nb_id))
        if not edge:
            edge = wm._edges.get((nb_id, opt_id))
            if not edge:
                continue
        w = edge[_E_W]
        nb_act = ctx_activation.get(nb_id, 0.0)

        if nb_act > 0 and nb_id in direct_ctx_ids:
            v2 += w * 1.0 * nb_act
            va += w * nb_act * nb_act  # squared act for stronger recency
        elif nb_act <= 0:
            inactive_ew_sum += w
            inactive_ct += 1

    inactive_avg = inactive_ew_sum / max(inactive_ct, 1)
    vu = va - inactive_avg

    return [v2, va, vu]


# Sweep
print(f"{'Decay':>8} |", end="")
for dn, _, _ in DOMAINS:
    for vn in VARIANT_NAMES:
        print(f" {dn[:4]}_{vn.split(':')[1]:>7}", end="")
print()
print("-" * 8 + " |" + "-" * (len(DOMAINS) * N_V * 13))

for decay in DECAY_VALUES:
    wm._ctx_activation_decay = decay

    results = {}

    for domain_name, _, _ in DOMAINS:
        questions = all_questions[domain_name]
        rank1 = [0] * N_V
        valid = 0

        for ctx_tokens, options, correct_idx in questions:
            # Build direct_ctx_ids from raw tokens (before activation)
            direct_ctx_ids = set()
            for t in ctx_tokens:
                tid = wm.vocab.get(t, -1)
                if tid >= 0:
                    direct_ctx_ids.add(tid)

            wm.clear_context_activation()
            wm.activate_context(ctx_tokens)

            ctx_act = dict(wm._ctx_activation)
            n_opts = len(options)
            valid += 1

            variant_scores = [[] for _ in range(N_V)]
            for oi in range(n_opts):
                opt_tok = options[oi].split()[0]
                scores = compute_scores(wm, opt_tok, ctx_act, direct_ctx_ids)
                for v in range(N_V):
                    variant_scores[v].append(scores[v])

            for v in range(N_V):
                sc = variant_scores[v]
                correct_sc = sc[correct_idx]
                rank = sum(1 for s in sc if s >= correct_sc)
                if rank == 1:
                    rank1[v] += 1

        results[domain_name] = [(r, valid) for r in rank1]

    # Print row
    print(f"{decay:>8.5f} |", end="")
    for domain_name, _, _ in DOMAINS:
        for v in range(N_V):
            r1, tot = results[domain_name][v]
            pct = r1 / tot * 100 if tot > 0 else 0
            print(f" {pct:>11.0f}%", end="")
    print()

    # Show activation profile for Sequence at this decay
    if decay in [0.99999, 0.8, 0.5, 0.3]:
        # Show what activations look like for a sample question
        sample_ctx = all_questions["Sequence"][0][0] if all_questions["Sequence"] else []
        wm.clear_context_activation()
        wm.activate_context(sample_ctx)
        acts = []
        for t in sample_ctx:
            tid = wm.vocab.get(t, -1)
            if tid >= 0:
                acts.append(f"{t}={wm._ctx_activation.get(tid, 0):.3f}")
        print(f"         | profile: {' '.join(acts)}")

# Restore
wm._ctx_activation_decay = 0.99999
print(f"\nRestored decay to {wm._ctx_activation_decay}")
print("Done.")
