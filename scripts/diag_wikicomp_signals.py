#!/usr/bin/env python3
"""Diagnose WikiComp signal discrimination.

Generates 30 WikiComp questions, activates WM context, computes
per-channel values for correct vs wrong options. Reports which
channels discriminate and which are flat/anti-correlated.
"""

import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.wiki_completion import WikiCompletionEnv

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
print(f"WM loaded: {len(wm.vocab)} nodes, {len(wm._edges)} edges")

env = WikiCompletionEnv(difficulty=1, max_rounds=1)
env.set_tools(wm)

N_QUESTIONS = 30
NUM_DATA_CH = 32  # channels 0-31

# Accumulators: per-channel correct vs wrong
correct_sums = [0.0] * NUM_DATA_CH
wrong_sums = [0.0] * NUM_DATA_CH
correct_counts = 0
wrong_counts = 0
rank1_hits = [0] * NUM_DATA_CH  # how often correct has highest value

for q in range(N_QUESTIONS):
    env._on_reset()
    context = env.context_tokens
    options, correct_idx = env._get_content_options()

    if not options or all(o == "error" for o in options):
        print(f"  Q{q}: skipped (no valid question)")
        continue

    # Activate WM with context (excluding the gap token)
    ctx_tokens = [t for t in context if t != "___"]
    wm.clear_context_activation()
    wm.activate_context(ctx_tokens)

    # Get WM signals for options
    opt_tokens = [[t] for t in options]
    ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)

    if opt_t is None or opt_t.numel() == 0:
        print(f"  Q{q}: skipped (no opt_t)")
        continue

    correct_answer = options[correct_idx]
    n_opts = len(options)

    # Print sample
    if q < 3:
        gap_pos = context.index("___") if "___" in context else -1
        ctx_around = context[max(0,gap_pos-3):gap_pos+4] if gap_pos >= 0 else context[:8]
        print(f"\n  Q{q}: ...{' '.join(ctx_around)}...")
        print(f"    Options: {options}")
        print(f"    Correct: [{correct_idx}] {correct_answer}")

    for ch in range(NUM_DATA_CH):
        vals = opt_t[:, ch].tolist()
        correct_val = vals[correct_idx]
        wrong_vals = [vals[i] for i in range(n_opts) if i != correct_idx]

        correct_sums[ch] += correct_val
        wrong_sums[ch] += sum(wrong_vals)

        # Rank1: does correct have highest value?
        if correct_val >= max(vals):
            rank1_hits[ch] += 1

    correct_counts += 1
    wrong_counts += (n_opts - 1)

if correct_counts == 0:
    print("No valid questions generated!")
    sys.exit(1)

# Channel names
CH_NAMES = [
    "act_edge_sum", "act_overlap", "act_edge_rec", "pairwise_cooc",
    "emb_cosine", "seq_cooc", "opt_activation", "max_nb_act",
    "node_freq", "node_rec", "node_stab", "familiarity",
    "act_count", "opt_coverage", "nb_ratio", "act_edge_cnt",
    "seq_cooc_fwd", "seq_cooc_bwd", "seq_chain_match", "harmonic_ovlp",
    "edge_distance", "pivot_aff", "wt_per_ct", "pair_converge",
    "act_exclusion", "peak_fwd", "peak_bwd", "signed_dir", "ctx_member",
    "rank_pair_conv", "ctx_exclusivity", "anti_familiar",
]

print(f"\n{'='*70}")
print(f"WikiComp D1 Signal Audit — {correct_counts} questions, {len(env._get_content_options()[0])} options each")
print(f"{'='*70}")
print(f"{'Channel':<20} {'Correct':>8} {'Wrong':>8} {'Delta':>8} {'Dir':>5} {'Rank1':>7}")
print(f"{'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*5} {'-'*7}")

results = []
for ch in range(NUM_DATA_CH):
    c_mean = correct_sums[ch] / correct_counts
    w_mean = wrong_sums[ch] / wrong_counts if wrong_counts > 0 else 0
    delta = c_mean - w_mean
    direction = "PRO" if delta > 0.005 else ("ANTI" if delta < -0.005 else "FLAT")
    rank1 = rank1_hits[ch]
    results.append((ch, CH_NAMES[ch], c_mean, w_mean, delta, direction, rank1))

# Sort by absolute delta
results.sort(key=lambda x: abs(x[4]), reverse=True)
for ch, name, c_mean, w_mean, delta, direction, rank1 in results:
    marker = "***" if rank1 >= 20 else ("**" if rank1 >= 15 else ("*" if rank1 >= 10 else ""))
    print(f"{name:<20} {c_mean:>8.4f} {w_mean:>8.4f} {delta:>+8.4f} {direction:>5} {rank1:>3}/{correct_counts} {marker}")

# Summary
pro = sum(1 for r in results if r[5] == "PRO")
anti = sum(1 for r in results if r[5] == "ANTI")
flat = sum(1 for r in results if r[5] == "FLAT")
strong = sum(1 for r in results if r[6] >= 15)
print(f"\nSummary: {pro} PRO, {anti} ANTI, {flat} FLAT. {strong} channels with rank1 >= 15/{correct_counts}")
