#!/usr/bin/env python3
"""Test incremental embedding sums + sleepstate consolidation.

Builds a moderate WM (~5K nodes) from corpus data, then benchmarks:
1. observe_sequence speed (old full-iteration vs new incremental)
2. Embedding quality (incremental sums match ground truth)
3. Sleepstate consolidation (transitive edge creation)
"""

import sys, os, time, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.world_model.token_graph_world_model import TokenGraphWorldModel


def build_moderate_wm(target_nodes=5000):
    """Build a WM with ~5K nodes from corpus data."""
    wm = TokenGraphWorldModel()

    corpus_path = "data/text_corpus/corpus.json"
    if os.path.exists(corpus_path):
        import json
        with open(corpus_path) as f:
            corpus = json.load(f)
        sequences = corpus.get("sequences", [])
        random.shuffle(sequences)
        print(f"  Corpus: {len(sequences)} sequences available")

        for seq in sequences:
            tokens = seq.get("tokens", seq) if isinstance(seq, dict) else seq
            if isinstance(tokens, list) and len(tokens) > 1:
                wm.observe_sequence(tokens, bulk=True)
            if len(wm.vocab) >= target_nodes:
                break

        wm.finalize_bulk(embedding_passes=3)
    else:
        # Fallback: generate synthetic sequences
        print("  No corpus found, generating synthetic data...")
        vocab_pool = [f"tok_{i}" for i in range(target_nodes)]
        for _ in range(target_nodes * 2):
            seq_len = random.randint(3, 15)
            seq = random.choices(vocab_pool, k=seq_len)
            wm.observe_sequence(seq, bulk=True)
            if len(wm.vocab) >= target_nodes:
                break
        wm.finalize_bulk(embedding_passes=3)

    diag = wm.get_diagnostics()
    print(f"  Moderate WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    return wm


def verify_incremental_sums(wm):
    """Verify that incremental sums match ground truth from full iteration."""
    n_nodes = len(wm._node_embedding)
    mismatches = 0
    max_error = 0.0

    for node_id in random.sample(range(n_nodes), min(200, n_nodes)):
        neighbors = wm._neighbors.get(node_id, set())
        if not neighbors:
            continue

        # Ground truth: iterate all neighbors
        gt_sum = torch.zeros(wm.node_dim)
        gt_weight = 0.0
        for nb_id in neighbors:
            w = 0.0
            e1 = wm._edges.get((node_id, nb_id))
            if e1:
                w += e1[0]  # weight
            e2 = wm._edges.get((nb_id, node_id))
            if e2:
                w += e2[0]  # weight
            if w > 0:
                gt_sum += wm._node_embedding[nb_id] * w
                gt_weight += w

        # Compare with incremental
        inc_sum = wm._nb_embedding_sum[node_id]
        inc_weight = wm._nb_total_weight[node_id]

        weight_err = abs(gt_weight - inc_weight) / max(gt_weight, 1e-8)
        if gt_weight > 0:
            sum_err = (gt_sum - inc_sum).norm().item() / max(gt_sum.norm().item(), 1e-8)
        else:
            sum_err = 0.0

        if weight_err > 0.01 or sum_err > 0.01:
            mismatches += 1
            max_error = max(max_error, weight_err, sum_err)

    return mismatches, max_error


def benchmark_observe(wm, n_observations=100):
    """Benchmark observe_sequence speed."""
    # Generate random sequences using existing vocab
    vocab_list = list(wm.vocab.keys())
    sequences = []
    for _ in range(n_observations):
        seq_len = random.randint(5, 20)
        seq = random.choices(vocab_list, k=seq_len)
        sequences.append(seq)

    # Benchmark
    t0 = time.time()
    for seq in sequences:
        wm.observe_sequence(seq)
    elapsed = time.time() - t0

    return elapsed, elapsed / n_observations * 1000  # total, per-call ms


def test_sleepstate(wm):
    """Test sleepstate consolidation."""
    diag_before = wm.get_diagnostics()
    t0 = time.time()
    result = wm.sleepstate_consolidate(
        max_new_edges=500,
        discount=0.3,
        min_edge_weight=0.5,
        max_neighbors_sample=50,
    )
    elapsed = time.time() - t0
    diag_after = wm.get_diagnostics()

    print(f"  Sleepstate: {result['new_edges_created']} new edges, "
          f"{result['edges_strengthened']} strengthened, "
          f"{result['pivots_examined']} pivots examined")
    print(f"  Edges: {diag_before['total_edges']} -> {diag_after['total_edges']}")
    print(f"  Time: {elapsed:.2f}s")
    return result


def main():
    random.seed(42)
    torch.manual_seed(42)

    print("=== Building moderate WM ===")
    wm = build_moderate_wm(target_nodes=5000)

    print("\n=== Verifying incremental sums (post-bulk) ===")
    mismatches, max_err = verify_incremental_sums(wm)
    print(f"  Mismatches: {mismatches}/200, max error: {max_err:.6f}")

    print("\n=== Benchmarking observe_sequence (100 calls) ===")
    total, per_call = benchmark_observe(wm, n_observations=100)
    print(f"  Total: {total:.2f}s, per call: {per_call:.1f}ms")

    print("\n=== Verifying incremental sums (post-observe) ===")
    mismatches2, max_err2 = verify_incremental_sums(wm)
    print(f"  Mismatches: {mismatches2}/200, max error: {max_err2:.6f}")

    print("\n=== Testing sleepstate consolidation ===")
    test_sleepstate(wm)

    print("\n=== Verifying incremental sums (post-sleepstate) ===")
    mismatches3, max_err3 = verify_incremental_sums(wm)
    print(f"  Mismatches: {mismatches3}/200, max error: {max_err3:.6f}")

    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    diag = wm.get_diagnostics()
    print(f"  Final WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"  observe_sequence: {per_call:.1f}ms per call")
    print(f"  Sum accuracy post-bulk: {mismatches}/200 mismatches")
    print(f"  Sum accuracy post-observe: {mismatches2}/200 mismatches")
    print(f"  Sum accuracy post-sleepstate: {mismatches3}/200 mismatches")
    ok = mismatches == 0 and mismatches2 == 0 and mismatches3 == 0
    print(f"  Status: {'PASS' if ok else 'NEEDS INVESTIGATION'}")


if __name__ == "__main__":
    main()
