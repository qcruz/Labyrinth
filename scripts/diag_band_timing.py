#!/usr/bin/env python3
"""Timing comparison: hash-based vs contiguous band partitioning.

Measures wall-clock time for:
  1. _build_band_partitions (partition construction)
  2. _compute_activation_fingerprint (baseline fingerprint)
  3. get_compact_state_activated with options (full option scoring)

Tests on the current WM with realistic questions from multiple domains.

Usage: python3 -u scripts/diag_band_timing.py
"""

import sys, os, time, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.sequence_completion import SequenceCompletionEnv
from src.environments.equivalence_proof import EquivalenceProofEnv
from src.environments.advanced_math import AdvancedMathEnv

random.seed(42)
torch.manual_seed(42)

CKPT_PATH = "checkpoints/incremental_v43_ctx_only.pt"
N_ROUNDS = 20  # questions per domain

print(f"Loading {CKPT_PATH}...")
ckpt = torch.load(CKPT_PATH, weights_only=False)
wm = TokenGraphWorldModel()
wm.load_state_dict(ckpt["wm_state"])
diag = wm.get_diagnostics()
print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges\n")

DOMAINS = [
    ("Sequence", SequenceCompletionEnv, 1),
    ("Equiv", EquivalenceProofEnv, 1),
    ("AdvMath", AdvancedMathEnv, 1),
]

# Prepare questions
questions = []
for domain_name, env_cls, diff in DOMAINS:
    try:
        env = env_cls(difficulty=diff, max_rounds=1)
    except TypeError:
        try:
            env = env_cls(difficulty=diff)
        except TypeError:
            env = env_cls()
    env.set_tools(wm)

    for q in range(N_ROUNDS):
        try:
            env._on_reset()
        except Exception:
            break
        context = env.context_tokens
        ctx_tokens = [t for t in context if t]
        if not ctx_tokens:
            continue
        try:
            options, correct_idx = env._get_content_options()
        except Exception:
            continue
        if not options or len(options) < 2:
            continue
        opt_tokens = [[o.split()[0]] for o in options]
        questions.append((domain_name, ctx_tokens, opt_tokens))

print(f"Prepared {len(questions)} questions across {len(DOMAINS)} domains\n")

# --- HASH-BASED (current) ---
print("=" * 60)
print("HASH-BASED BANDS (current)")
print("=" * 60)

# Partition construction timing
t0 = time.perf_counter()
for _ in range(100):
    bands = wm._build_band_partitions()
t_partition_hash = (time.perf_counter() - t0) / 100
print(f"  _build_band_partitions: {t_partition_hash*1000:.2f} ms")

# Full question timing
times_hash = []
for domain_name, ctx_tokens, opt_tokens in questions:
    wm.clear_context_activation()
    wm.activate_context(ctx_tokens)
    t0 = time.perf_counter()
    ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)
    elapsed = time.perf_counter() - t0
    times_hash.append(elapsed)

avg_hash = sum(times_hash) / len(times_hash)
max_hash = max(times_hash)
total_hash = sum(times_hash)
print(f"  get_compact_state_activated ({len(questions)} calls):")
print(f"    avg: {avg_hash*1000:.1f} ms   max: {max_hash*1000:.1f} ms   total: {total_hash:.2f} s")

# --- CONTIGUOUS (old) ---
print(f"\n{'='*60}")
print("CONTIGUOUS BANDS (old method)")
print("=" * 60)

# Monkey-patch to contiguous
def _build_contiguous(self):
    P = self._FINGERPRINT_P
    total_nodes = self.next_id
    band_size = max(total_nodes // P, 1)
    bands = []
    for b in range(P):
        start = b * band_size
        end = total_nodes if b == P - 1 else (b + 1) * band_size
        bands.append(range(start, end))
    return bands

original_method = wm._build_band_partitions
wm._build_band_partitions = lambda: _build_contiguous(wm)

t0 = time.perf_counter()
for _ in range(100):
    bands = wm._build_band_partitions()
t_partition_contig = (time.perf_counter() - t0) / 100
print(f"  _build_band_partitions: {t_partition_contig*1000:.2f} ms")

times_contig = []
for domain_name, ctx_tokens, opt_tokens in questions:
    wm.clear_context_activation()
    wm.activate_context(ctx_tokens)
    t0 = time.perf_counter()
    ctx_t, opt_t = wm.get_compact_state_activated(opt_tokens)
    elapsed = time.perf_counter() - t0
    times_contig.append(elapsed)

avg_contig = sum(times_contig) / len(times_contig)
max_contig = max(times_contig)
total_contig = sum(times_contig)
print(f"  get_compact_state_activated ({len(questions)} calls):")
print(f"    avg: {avg_contig*1000:.1f} ms   max: {max_contig*1000:.1f} ms   total: {total_contig:.2f} s")

# Restore
wm._build_band_partitions = original_method

# --- COMPARISON ---
print(f"\n{'='*60}")
print("COMPARISON")
print("=" * 60)
ratio = avg_hash / avg_contig if avg_contig > 0 else float('inf')
print(f"  Partition build:  hash={t_partition_hash*1000:.2f}ms  contig={t_partition_contig*1000:.2f}ms  ratio={t_partition_hash/t_partition_contig:.1f}x")
print(f"  Full scoring:     hash={avg_hash*1000:.1f}ms  contig={avg_contig*1000:.1f}ms  ratio={ratio:.2f}x")
print(f"  Total ({len(questions)} calls): hash={total_hash:.2f}s  contig={total_contig:.2f}s")

# Estimate training impact
eps_per_epoch = 30  # rough
steps_per_ep = 6
calls_per_step = 1
total_calls = eps_per_epoch * steps_per_ep * calls_per_step
overhead_per_epoch = total_calls * (avg_hash - avg_contig)
print(f"\n  Estimated overhead per epoch ({total_calls} scoring calls):")
print(f"    {overhead_per_epoch:.1f}s extra per epoch")
print(f"    For 50 epochs: {overhead_per_epoch*50:.0f}s = {overhead_per_epoch*50/60:.1f} min extra")

print("\nDone.")
