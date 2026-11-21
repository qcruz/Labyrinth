#!/usr/bin/env python3
"""Diagnostic: do context activations identify domains?

For each domain, generates N questions, activates WM with context tokens,
grabs the 304-dim baseline fingerprint, and measures:
  1. Within-domain cosine similarity (do same-domain questions cluster?)
  2. Between-domain cosine similarity (are different domains separable?)
  3. Per-band activation density (which bands fire for which domains?)
  4. Top discriminative channels (which of the 304 channels vary most between domains?)

Usage: python3 -u scripts/diag_context_identity.py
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
N_QUESTIONS = 30
P = 8
K = 38

DOMAINS = [
    ("Category", CategoryMembershipEnv, 1),
    ("Sequence", SequenceCompletionEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
    ("WikiComp", WikiCompletionEnv, 1),
]

# Load WM
print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
print(f"Fingerprint: {P} bands x {K} stats = {P*K} channels\n")

def cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / (na * nb)

# Collect fingerprints per domain
domain_fps = {}

for domain_name, env_cls, diff in DOMAINS:
    print(f"Generating {domain_name} contexts...")

    try:
        env = env_cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = env_cls(difficulty=diff)
        except TypeError:
            env = env_cls()
    env.set_tools(wm)

    fps = []
    ctx_samples = []
    for q in range(N_QUESTIONS):
        try:
            env._on_reset()
        except Exception:
            break

        context = env.context_tokens
        ctx_tokens = [t for t in context if t]
        if not ctx_tokens:
            continue

        wm.clear_context_activation()
        wm.activate_context(ctx_tokens)

        # Get baseline fingerprint (304-dim context vector)
        ctx_tensor, _ = wm.get_compact_state_activated()
        fp = ctx_tensor.tolist()
        fps.append(fp)
        if len(ctx_samples) < 3:
            ctx_samples.append(ctx_tokens[:15])

    domain_fps[domain_name] = fps
    print(f"  {len(fps)} fingerprints collected")
    for i, s in enumerate(ctx_samples):
        print(f"  sample {i}: {' '.join(s[:10])}...")

print(f"\n{'='*80}")
print("1. WITHIN-DOMAIN COSINE SIMILARITY")
print(f"{'='*80}")
print(f"  (How similar are fingerprints from the same domain?)")
print(f"  1.0 = identical, 0.0 = orthogonal\n")

within_sims = {}
for name, fps in domain_fps.items():
    if len(fps) < 2:
        print(f"  {name}: not enough samples")
        continue
    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(cosine_sim(fps[i], fps[j]))
    avg = sum(sims) / len(sims)
    mn = min(sims)
    mx = max(sims)
    within_sims[name] = avg
    print(f"  {name:<12} avg={avg:.4f}  min={mn:.4f}  max={mx:.4f}  (n={len(sims)} pairs)")

print(f"\n{'='*80}")
print("2. BETWEEN-DOMAIN COSINE SIMILARITY")
print(f"{'='*80}")
print(f"  (How similar are fingerprints from different domains?)")
print(f"  Lower = better domain separation\n")

domain_names = list(domain_fps.keys())
between_sims = {}
for i in range(len(domain_names)):
    for j in range(i + 1, len(domain_names)):
        n1, n2 = domain_names[i], domain_names[j]
        fps1, fps2 = domain_fps[n1], domain_fps[n2]
        if not fps1 or not fps2:
            continue
        sims = []
        for a in fps1:
            for b in fps2:
                sims.append(cosine_sim(a, b))
        avg = sum(sims) / len(sims)
        between_sims[(n1, n2)] = avg
        print(f"  {n1:<10} vs {n2:<10}  avg={avg:.4f}  (n={len(sims)} pairs)")

# Summary: within vs between gap
print(f"\n  Domain separation summary:")
for name in domain_names:
    if name not in within_sims:
        continue
    others = [v for (n1, n2), v in between_sims.items() if n1 == name or n2 == name]
    if others:
        avg_between = sum(others) / len(others)
        gap = within_sims[name] - avg_between
        marker = "GOOD" if gap > 0.05 else ("WEAK" if gap > 0.01 else "NONE")
        print(f"  {name:<12} within={within_sims[name]:.4f}  avg_between={avg_between:.4f}  gap={gap:+.4f}  [{marker}]")

print(f"\n{'='*80}")
print("3. PER-BAND ACTIVATION DENSITY")
print(f"{'='*80}")
print(f"  (Which bands have non-zero signal for each domain?)\n")

print(f"  {'Domain':<12}", end="")
for b in range(P):
    print(f" Band{b:>2}", end="")
print("  | total_nonzero")
print(f"  {'-'*12}", end="")
for b in range(P):
    print(f" {'-'*6}", end="")
print(f"  | {'-'*13}")

for name in domain_names:
    fps = domain_fps[name]
    if not fps:
        continue
    band_density = [0.0] * P
    for fp in fps:
        for b in range(P):
            start = b * K
            end = start + K
            band_vals = fp[start:end]
            nonzero = sum(1 for v in band_vals if abs(v) > 1e-6)
            band_density[b] += nonzero / K
    # Average over questions
    for b in range(P):
        band_density[b] /= len(fps)

    total_nz = sum(1 for v in fps[0] if abs(v) > 1e-6) if fps else 0
    print(f"  {name:<12}", end="")
    for b in range(P):
        pct = band_density[b] * 100
        print(f" {pct:5.1f}%", end="")
    print(f"  | {total_nz}/{P*K}")

print(f"\n{'='*80}")
print("4. TOP DISCRIMINATIVE CHANNELS")
print(f"{'='*80}")
print(f"  (Which channels vary most between domains? High F-ratio = domain-identifying)\n")

# For each channel, compute between-domain variance / within-domain variance (F-ratio)
n_channels = P * K
domain_means = {}
for name, fps in domain_fps.items():
    if not fps:
        continue
    means = [0.0] * n_channels
    for fp in fps:
        for c in range(n_channels):
            means[c] += fp[c]
    for c in range(n_channels):
        means[c] /= len(fps)
    domain_means[name] = means

# Grand mean
active_domains = [n for n in domain_names if n in domain_means]
grand_mean = [0.0] * n_channels
for name in active_domains:
    for c in range(n_channels):
        grand_mean[c] += domain_means[name][c]
for c in range(n_channels):
    grand_mean[c] /= len(active_domains)

# Between-group variance
between_var = [0.0] * n_channels
for name in active_domains:
    n_k = len(domain_fps[name])
    for c in range(n_channels):
        between_var[c] += n_k * (domain_means[name][c] - grand_mean[c]) ** 2

# Within-group variance
within_var = [0.0] * n_channels
for name in active_domains:
    for fp in domain_fps[name]:
        for c in range(n_channels):
            within_var[c] += (fp[c] - domain_means[name][c]) ** 2

# F-ratio
f_ratios = []
for c in range(n_channels):
    df_between = len(active_domains) - 1
    df_within = sum(len(domain_fps[n]) for n in active_domains) - len(active_domains)
    if within_var[c] < 1e-12:
        if between_var[c] > 1e-12:
            f = 999.0
        else:
            f = 0.0
    else:
        f = (between_var[c] / max(df_between, 1)) / (within_var[c] / max(df_within, 1))
    band = c // K
    stat = c % K
    f_ratios.append((f, c, band, stat))

f_ratios.sort(reverse=True)

# Stat names
STAT_NAMES = [
    "act_frac", "mean_act_idx",
    "act_mean", "act_min", "act_max", "act_sum",
    "freq_mean", "freq_min", "freq_max", "freq_sum",
    "rec_mean", "rec_min", "rec_max", "rec_sum",
    "stab_mean", "stab_min", "stab_max",
    "fam_mean", "fam_min", "fam_max",
    "seq_mean", "seq_min", "seq_max",
    "ew_mean", "ew_min", "ew_max", "ew_sum",
    "ed_mean", "ed_min", "ed_max",
    "erec_mean",
    "act_nb_count",
    "max_chain", "chain_count", "interior_frac",
    "awe_sum", "awp_sum", "awf_mean",
]

print(f"  Top 20 channels by F-ratio (between/within domain variance):\n")
print(f"  {'Rank':>4} {'Ch':>4} {'Band':>4} {'Stat':<16} {'F-ratio':>8} | per-domain means")
print(f"  {'-'*4} {'-'*4} {'-'*4} {'-'*16} {'-'*8} | {'-'*50}")
for rank, (f, c, band, stat) in enumerate(f_ratios[:20]):
    sname = STAT_NAMES[stat] if stat < len(STAT_NAMES) else f"stat{stat}"
    means_str = "  ".join(f"{n[:6]}={domain_means[n][c]:+.3f}" for n in active_domains)
    print(f"  {rank+1:>4} {c:>4} {band:>4} {sname:<16} {f:>8.1f} | {means_str}")

print(f"\n  Bottom 10 (least discriminative):")
for rank, (f, c, band, stat) in enumerate(f_ratios[-10:]):
    sname = STAT_NAMES[stat] if stat < len(STAT_NAMES) else f"stat{stat}"
    print(f"  {rank+1:>4} {c:>4} {band:>4} {sname:<16} {f:>8.3f}")

# 5. Per-domain Band 0 detail
print(f"\n{'='*80}")
print("5. BAND 0 DETAIL — Per-domain average values")
print(f"{'='*80}")
print(f"  (Band 0 holds all common tokens. What does each domain look like here?)\n")

print(f"  {'Stat':<16}", end="")
for name in active_domains:
    print(f" {name:>10}", end="")
print(f"  | {'StdDev':>8}")
print(f"  {'-'*16}", end="")
for _ in active_domains:
    print(f" {'-'*10}", end="")
print(f"  | {'-'*8}")

for s in range(K):
    sname = STAT_NAMES[s] if s < len(STAT_NAMES) else f"stat{s}"
    vals = [domain_means[n][s] for n in active_domains]
    std = (sum((v - sum(vals)/len(vals))**2 for v in vals) / len(vals)) ** 0.5
    print(f"  {sname:<16}", end="")
    for v in vals:
        print(f" {v:>10.4f}", end="")
    marker = " <--" if std > 0.01 else ""
    print(f"  | {std:>8.4f}{marker}")

print(f"\nDone.")
