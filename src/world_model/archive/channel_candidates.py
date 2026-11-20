"""
Channel Signal Automation — Candidate Generator & A/B Test Harness

Generates candidate channel signals from combinations of atomic WM features
(A-J). Each candidate is a function that produces one float per option.

Atomic features (computed per-option in get_compact_state_structured):
    A: edge_distance           — mean distance (inverted: close = high)
    B: edge_count              — total co-fire count
    C: node_frequency          — observation frequency (normalized)
    D: node_recency            — token recency (1.0 = just seen)
    E: node_stability          — representation stability
    F: weight_per_count        — avg edge strength per co-occurrence
    G: embedding_cosine        — semantic similarity to context
    H: recency_weighted_affinity — weight * recency product
    I: distance_filtered_affinity — weight for close co-occurrences only
    J: neighbor_count_ratio    — hub vs leaf signal

Channel indices for atomic features: A=15, B=16, C=17, D=18, E=19,
F=20, G=21, H=22, I=23, J=24. Candidate slot = 25.
"""

import random
import itertools

# Map feature letter → channel index in option_tensor
FEATURE_INDEX = {
    "A": 15, "B": 16, "C": 17, "D": 18, "E": 19,
    "F": 20, "G": 21, "H": 22, "I": 23, "J": 24,
}

# Also include original channels for combinations
ORIGINAL_INDEX = {
    "aff": 3,    # edge_affinity
    "nb": 5,     # neighbor_overlap
    "rec": 6,    # edge_recency
    "mhr": 7,    # multihop_recency
    "piv": 8,    # pivot_affinity
    "cov": 9,    # option_coverage
    "abs": 10,   # absolute_affinity
    "fam": 11,   # familiarity
    "seq": 12,   # sequence_cooccurrence
    "fwd": 13,   # sliding_window_forward
    "bwd": 14,   # sliding_window_backward
}

ALL_FEATURES = {**ORIGINAL_INDEX, **FEATURE_INDEX}


def _make_sum(f1, f2):
    """Create a candidate: f1 + f2."""
    i1, i2 = ALL_FEATURES[f1], ALL_FEATURES[f2]
    label = f"{f1}+{f2}"
    def fn(wm, ctx, opts, cw):
        # Compute from atomic methods to avoid depending on tensor state
        v1 = _get_atomic(wm, f1, ctx, opts, cw)
        v2 = _get_atomic(wm, f2, ctx, opts, cw)
        return [a + b for a, b in zip(v1, v2)]
    return label, fn


def _make_product(f1, f2):
    """Create a candidate: f1 * f2."""
    label = f"{f1}*{f2}"
    def fn(wm, ctx, opts, cw):
        v1 = _get_atomic(wm, f1, ctx, opts, cw)
        v2 = _get_atomic(wm, f2, ctx, opts, cw)
        return [a * b for a, b in zip(v1, v2)]
    return label, fn


def _make_ratio(f1, f2):
    """Create a candidate: f1 / (f2 + eps)."""
    label = f"{f1}/{f2}"
    def fn(wm, ctx, opts, cw):
        v1 = _get_atomic(wm, f1, ctx, opts, cw)
        v2 = _get_atomic(wm, f2, ctx, opts, cw)
        return [a / (b + 1e-6) for a, b in zip(v1, v2)]
    return label, fn


def _make_avg_ratio(f1, f2, f3):
    """Create a candidate: avg(f1, f2) / (f3 + eps)."""
    label = f"avg({f1},{f2})/{f3}"
    def fn(wm, ctx, opts, cw):
        v1 = _get_atomic(wm, f1, ctx, opts, cw)
        v2 = _get_atomic(wm, f2, ctx, opts, cw)
        v3 = _get_atomic(wm, f3, ctx, opts, cw)
        return [(a + b) / 2.0 / (c + 1e-6) for a, b, c in zip(v1, v2, v3)]
    return label, fn


def _make_diff(f1, f2):
    """Create a candidate: |f1 - f2|."""
    label = f"|{f1}-{f2}|"
    def fn(wm, ctx, opts, cw):
        v1 = _get_atomic(wm, f1, ctx, opts, cw)
        v2 = _get_atomic(wm, f2, ctx, opts, cw)
        return [abs(a - b) for a, b in zip(v1, v2)]
    return label, fn


def _get_atomic(wm, feature_key, ctx, opts, cw):
    """Get atomic feature values from WM methods."""
    # New atomic features (A-J)
    dispatch = {
        "A": lambda: wm.compute_edge_distance(ctx, opts, cw),
        "B": lambda: wm.compute_edge_count(ctx, opts, cw),
        "C": lambda: wm.compute_node_frequency(opts),
        "D": lambda: wm.compute_node_recency(opts),
        "E": lambda: wm.compute_node_stability(opts),
        "F": lambda: wm.compute_weight_per_count(ctx, opts, cw),
        "G": lambda: wm.compute_embedding_cosine(ctx, opts, cw),
        "H": lambda: wm.compute_recency_weighted_affinity(ctx, opts, cw),
        "I": lambda: wm.compute_distance_filtered_affinity(ctx, opts, cw),
        "J": lambda: wm.compute_neighbor_count_ratio(opts),
        # Original channels — compute via existing methods
        "aff": lambda: wm.compute_edge_affinity(ctx, opts, context_weights=cw),
        "nb": lambda: wm.compute_neighbor_overlap(ctx, opts, context_weights=cw),
        "rec": lambda: wm.compute_edge_recency(ctx, opts, context_weights=cw),
        "mhr": lambda: wm.compute_multihop_edge_recency(ctx, opts, context_weights=cw),
        "piv": lambda: wm.compute_pivot_affinity(ctx, opts, context_weights=cw),
        "cov": lambda: wm.compute_option_coverage(opts),
        "abs": lambda: wm.compute_absolute_affinity(ctx, opts, context_weights=cw),
        "fam": lambda: wm.compute_option_familiarity(opts),
        "seq": lambda: wm.compute_sequence_cooccurrence(ctx, opts),
    }
    if feature_key in dispatch:
        return dispatch[feature_key]()
    return [0.0] * len(opts)


def generate_candidates(max_candidates: int = 50,
                        seed: int | None = None) -> list[tuple[str, callable]]:
    """Generate a pool of candidate channel combinations.

    Returns list of (label, fn) tuples. Each fn has signature:
        fn(wm, context_tokens, option_tokens, context_weights) → list[float]
    """
    if seed is not None:
        random.seed(seed)

    candidates = []
    new_features = list(FEATURE_INDEX.keys())  # A-J
    all_keys = list(ALL_FEATURES.keys())

    # Pairwise combinations of new atomic features
    for f1, f2 in itertools.combinations(new_features, 2):
        candidates.append(_make_product(f1, f2))
        candidates.append(_make_ratio(f1, f2))
        candidates.append(_make_ratio(f2, f1))

    # Cross-combinations: new feature × original channel
    orig_keys = list(ORIGINAL_INDEX.keys())
    for nf in new_features:
        for ok in random.sample(orig_keys, min(3, len(orig_keys))):
            candidates.append(_make_product(nf, ok))
            candidates.append(_make_ratio(nf, ok))

    # Triple combinations: avg(A,B)/C
    for f1, f2, f3 in random.sample(
            list(itertools.combinations(new_features, 3)),
            min(15, len(list(itertools.combinations(new_features, 3))))):
        candidates.append(_make_avg_ratio(f1, f2, f3))

    # Difference candidates
    for f1, f2 in random.sample(
            list(itertools.combinations(new_features, 2)),
            min(10, len(list(itertools.combinations(new_features, 2))))):
        candidates.append(_make_diff(f1, f2))

    random.shuffle(candidates)
    return candidates[:max_candidates]


def pick_next_candidate(tested: set[str] | None = None,
                        seed: int | None = None) -> tuple[str, callable] | None:
    """Pick the next untested candidate combination.

    Args:
        tested: set of labels already tested (to avoid repeats)
        seed: random seed for reproducibility

    Returns:
        (label, fn) or None if all candidates exhausted
    """
    tested = tested or set()
    candidates = generate_candidates(max_candidates=100, seed=seed)
    for label, fn in candidates:
        if label not in tested:
            return label, fn
    return None
