"""
Modular WM Prototype — Speed test.

Approach:
  1. Build a moderate WM (2K-10K nodes)
  2. Detect natural graph communities via edge weight boundaries
  3. Split into modules (no shared vocab — each token belongs to one module)
  4. Test: query speed with full WM vs loading only relevant modules
  5. Validate: accuracy preserved when querying via modules

Module detection: tokens are grouped by strongly connected subgraphs.
Weak edges between groups define module boundaries. Uses simple
greedy community detection (no external deps).

~2-5 min runtime.
"""

import os
import random
import sys
import time
import torch
import torch.nn.functional as F
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.token_math import TokenMathEnv
from src.environments.facts_qa import FactsQAEnv
from src.tools.text_corpus import load_corpus
from src.training.checkpoint import load_checkpoint


def log(msg):
    print(msg, flush=True)


# ── Community detection ──

def detect_communities(wm, min_module_size=10, n_clusters=None):
    """Detect communities via k-means on learned node embeddings.

    Uses the WM's existing node embeddings (32d) for semantic clustering.
    Much better balanced than label propagation on dense graphs.
    """
    n_nodes = len(wm.vocab)
    if n_clusters is None:
        # Target ~200-500 nodes per module
        n_clusters = max(3, n_nodes // 300)

    # Stack all node embeddings into a matrix
    emb_matrix = torch.stack(wm._node_embedding[:n_nodes])  # [N, 32]
    emb_matrix = F.normalize(emb_matrix, dim=-1)  # normalize for cosine-like distance

    # K-means clustering (simple implementation, no external deps)
    # Initialize centroids via k-means++
    centroids = [emb_matrix[random.randint(0, n_nodes - 1)]]
    for _ in range(n_clusters - 1):
        # Distance to nearest centroid
        dists = torch.stack([((emb_matrix - c.unsqueeze(0)) ** 2).sum(dim=-1)
                             for c in centroids], dim=1).min(dim=1).values
        # Sample proportional to distance squared
        probs = dists / dists.sum()
        idx = torch.multinomial(probs, 1).item()
        centroids.append(emb_matrix[idx])
    centroids = torch.stack(centroids)  # [K, 32]

    # Iterate
    labels = [0] * n_nodes
    for iteration in range(20):
        # Assign each node to nearest centroid
        # [N, K] distance matrix
        dists = torch.cdist(emb_matrix.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)
        assignments = dists.argmin(dim=1).tolist()

        changes = sum(1 for i in range(n_nodes) if assignments[i] != labels[i])
        labels = assignments

        # Update centroids
        new_centroids = []
        for k in range(n_clusters):
            members = [i for i in range(n_nodes) if labels[i] == k]
            if members:
                new_centroids.append(emb_matrix[members].mean(dim=0))
            else:
                # Empty cluster — reinitialize randomly
                new_centroids.append(emb_matrix[random.randint(0, n_nodes - 1)])
        centroids = torch.stack(new_centroids)
        centroids = F.normalize(centroids, dim=-1)

        if changes == 0:
            break

    # Collect communities
    communities: dict[int, list[int]] = defaultdict(list)
    for node_id, label in enumerate(labels):
        communities[label].append(node_id)

    # Merge tiny communities into nearest large one (by centroid distance)
    large = {k: v for k, v in communities.items() if len(v) >= min_module_size}
    small = {k: v for k, v in communities.items() if len(v) < min_module_size}

    for label, nodes in small.items():
        if not large:
            large[label] = nodes
            continue
        # Find nearest large community by centroid distance
        small_centroid = emb_matrix[nodes].mean(dim=0)
        best_target = None
        best_dist = float('inf')
        for lg_label, lg_nodes in large.items():
            lg_centroid = emb_matrix[lg_nodes].mean(dim=0)
            d = ((small_centroid - lg_centroid) ** 2).sum().item()
            if d < best_dist:
                best_dist = d
                best_target = lg_label
        large[best_target].extend(nodes)
        for n in nodes:
            labels[n] = best_target

    return labels, large


def build_module_wm(wm, node_ids: list[int]) -> TokenGraphWorldModel:
    """Build a sub-WM containing only the specified nodes and their edges."""
    module = TokenGraphWorldModel(node_dim=wm.node_dim, max_window_nodes=wm.max_window_nodes)

    # Map old IDs to new IDs
    id_set = set(node_ids)
    old_to_new = {}

    for old_id in node_ids:
        token = wm.reverse_vocab.get(old_id)
        if token is None:
            continue
        new_id = module.next_id
        module.vocab[token] = new_id
        module.reverse_vocab[new_id] = token
        module._node_embedding.append(wm._node_embedding[old_id].clone())
        module._node_frequency.append(wm._node_frequency[old_id])
        module._node_recency.append(wm._node_recency[old_id])
        module._node_stability.append(wm._node_stability[old_id])
        module._edge_weight_ema.append(wm._edge_weight_ema[old_id])
        old_to_new[old_id] = new_id
        module.next_id += 1

    # Copy edges within the module
    for (a, b), edge in wm._edges.items():
        if a in old_to_new and b in old_to_new:
            new_a, new_b = old_to_new[a], old_to_new[b]
            module._edges[(new_a, new_b)] = dict(edge)

    # Rebuild neighbors index
    module._neighbors = defaultdict(set)
    for src, dst in module._edges:
        module._neighbors[src].add(dst)
        module._neighbors[dst].add(src)

    # Copy sequence indices (only sequences involving module tokens)
    relevant_seqs = set()
    for old_id in node_ids:
        relevant_seqs |= wm._token_sequences.get(old_id, set())

    for old_id, new_id in old_to_new.items():
        old_seqs = wm._token_sequences.get(old_id, set())
        module._token_sequences[new_id] = old_seqs & relevant_seqs

        # Positional sequences
        for pos in range(30):
            old_pos_seqs = wm._token_pos_sequences.get((old_id, pos), set())
            if old_pos_seqs:
                module._token_pos_sequences[(new_id, pos)] = old_pos_seqs & relevant_seqs

    module._sequence_counter = wm._sequence_counter
    module._timestamp = wm._timestamp

    return module


def select_modules(wm, context_tokens: list[str], labels: list[int],
                   communities: dict[int, list[int]], top_k_neighbors=10) -> list[int]:
    """Given context tokens, return which module labels are relevant.

    Strategy: find modules for context tokens AND their strongest
    edge neighbors. This ensures relational chains (France-has_capital-Paris)
    are loaded even when split across modules by embedding clustering.
    """
    relevant = set()
    seed_ids = []
    for token in context_tokens:
        if token in wm.vocab:
            tid = wm.vocab[token]
            if tid < len(labels):
                relevant.add(labels[tid])
                seed_ids.append(tid)

    # Add modules for top-k strongest neighbors of seed tokens
    for sid in seed_ids:
        nb_set = wm._neighbors.get(sid, set())
        if not nb_set:
            continue
        # Rank neighbors by edge strength
        scored = []
        for nb_id in nb_set:
            if nb_id >= len(labels):
                continue
            e = wm._edges.get((sid, nb_id)) or wm._edges.get((nb_id, sid))
            w = (e["weight"] * e["count"]) if e else 0.0
            scored.append((nb_id, w))
        scored.sort(key=lambda x: -x[1])
        for nb_id, _ in scored[:top_k_neighbors]:
            relevant.add(labels[nb_id])

    return list(relevant)


def merge_modules(modules: list[TokenGraphWorldModel]) -> TokenGraphWorldModel:
    """Merge multiple module WMs into a single query WM."""
    if len(modules) == 1:
        return modules[0]

    merged = TokenGraphWorldModel(
        node_dim=modules[0].node_dim,
        max_window_nodes=modules[0].max_window_nodes)

    for mod in modules:
        for token, old_id in mod.vocab.items():
            if token in merged.vocab:
                continue  # no shared vocab — shouldn't happen
            new_id = merged.next_id
            merged.vocab[token] = new_id
            merged.reverse_vocab[new_id] = token
            merged._node_embedding.append(mod._node_embedding[old_id].clone())
            merged._node_frequency.append(mod._node_frequency[old_id])
            merged._node_recency.append(mod._node_recency[old_id])
            merged._node_stability.append(mod._node_stability[old_id])
            merged._edge_weight_ema.append(mod._edge_weight_ema[old_id])
            merged.next_id += 1

    # Copy edges (remap IDs)
    for mod in modules:
        for (a, b), edge in mod._edges.items():
            tok_a = mod.reverse_vocab.get(a)
            tok_b = mod.reverse_vocab.get(b)
            if tok_a and tok_b and tok_a in merged.vocab and tok_b in merged.vocab:
                new_a = merged.vocab[tok_a]
                new_b = merged.vocab[tok_b]
                merged._edges[(new_a, new_b)] = dict(edge)

    # Rebuild neighbor index
    merged._neighbors = defaultdict(set)
    for src, dst in merged._edges:
        merged._neighbors[src].add(dst)
        merged._neighbors[dst].add(src)

    # Copy sequence indices
    for mod in modules:
        for old_id, seqs in mod._token_sequences.items():
            tok = mod.reverse_vocab.get(old_id)
            if tok and tok in merged.vocab:
                new_id = merged.vocab[tok]
                merged._token_sequences[new_id] |= seqs
        for (old_id, pos), seqs in mod._token_pos_sequences.items():
            tok = mod.reverse_vocab.get(old_id)
            if tok and tok in merged.vocab:
                new_id = merged.vocab[tok]
                merged._token_pos_sequences[(new_id, pos)] |= seqs

    merged._sequence_counter = max(m._sequence_counter for m in modules)
    merged._timestamp = max(m._timestamp for m in modules)

    return merged


# ── Speed benchmarking ──

def time_queries(wm, contexts, n_trials=20):
    """Time compact state queries on a WM."""
    options = [["Paris"], ["Berlin"], ["Rome"], ["Tokyo"], ["Madrid"]]
    times = []
    for ctx in contexts[:n_trials]:
        wm.reset_memory()
        wm.observe_tokens(ctx, read_only=True)
        t0 = time.perf_counter()
        wm.get_compact_state_structured(options, context_tokens=ctx)
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times) if times else 0.0


def eval_accuracy(wm, an, env_cls, env_kw, eval_eps=20):
    """Quick accuracy eval."""
    env = env_cls(**env_kw)
    env.set_tools(wm, an=an)
    env._enabled_controls = {"optionState", "retrieve"}
    correct = total = 0
    for _ in range(eval_eps):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tokens = env.get_problem_tokens()
            if tokens:
                wm.observe_tokens(tokens, read_only=True)
            ctx_t, opt_t = wm.get_compact_state_structured(
                env.get_option_tokens(), context_tokens=env.get_context_tokens())
            with torch.no_grad():
                logits, _ = an((ctx_t, opt_t))
                action = F.softmax(logits, dim=-1).argmax().item()
            obs, reward, done, info = env.step(action)
            if done:
                if info.get("correct", False):
                    correct += 1
                total += 1
    return correct / max(total, 1)


def main():
    log("=" * 65)
    log("  MODULAR WM — SPEED & ACCURACY TEST")
    log("  Community detection → module split → selective loading")
    log("=" * 65)

    random.seed(42); torch.manual_seed(42)

    # Load corpus and build WMs at different scales
    log("\nLoading corpus...")
    corpus = load_corpus()
    corpus_seqs = [s for s in corpus.get("sequences", []) if len(s) >= 10]
    random.shuffle(corpus_seqs)

    # Load AN from checkpoint
    result = load_checkpoint("checkpoints/leading_model.pt")
    an = result["an"]
    an.eval()

    scales = [
        # ("2K", 200),
        # ("5K", 600),
        ("10K", 1500),
        ("45K", None),  # Use leading WM directly
    ]

    for scale_name, n_corpus in scales:
        log(f"\n{'─' * 65}")
        log(f"  SCALE: {scale_name}")
        log(f"{'─' * 65}")

        if n_corpus is None:
            # Load the leading WM directly
            leading_path = "checkpoints/leading_wm.pt"
            if not os.path.exists(leading_path):
                log("  Skipping — no leading WM checkpoint found")
                continue
            wm_data = torch.load(leading_path, map_location="cpu", weights_only=False)
            wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
            wm.load_state_dict(wm_data["world_model"])
        else:
            # Build full WM
            wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
            data = list(starter_library("standard")) + list(facts_starter_library("standard"))
            random.shuffle(data)
            wm.pre_teach(data, verbose=False)
            for seq in corpus_seqs[:n_corpus]:
                wm.observe_sequence(seq[:30])
        wm.register_control_tokens(["retrieve", "optionState", "generate",
                                     "review", "submit", "absorb", "skip"])
        diag = wm.get_diagnostics()
        log(f"  Full WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

        # Detect communities
        t0 = time.time()
        labels, communities = detect_communities(wm, min_module_size=5)
        detect_time = time.time() - t0
        log(f"  Communities detected: {len(communities)} modules ({detect_time:.2f}s)")

        # Show module sizes
        sizes = sorted([len(v) for v in communities.values()], reverse=True)
        log(f"  Module sizes: {sizes[:10]}{'...' if len(sizes) > 10 else ''}")

        # Build module WMs
        t0 = time.time()
        module_wms = {}
        for label, node_ids in communities.items():
            module_wms[label] = build_module_wm(wm, node_ids)
        build_time = time.time() - t0
        log(f"  Module WMs built: {build_time:.2f}s")

        # Speed test: full WM vs modular queries
        test_contexts = [
            ["France", "has_capital", "?"],
            ["3", "+", "5", "=", "?"],
            ["the", "quick", "brown"],
            ["dog", "is_a", "?"],
            ["7", "*", "3", "=", "?"],
        ] * 4

        # Full WM query speed
        avg_full = time_queries(wm, test_contexts)
        log(f"\n  Query speed (avg over {len(test_contexts)} queries):")
        log(f"    Full WM:     {avg_full*1000:.2f}ms per query")

        # Modular query speed
        modular_times = []
        for ctx in test_contexts[:20]:
            wm.reset_memory()  # use full WM just for module selection
            relevant_labels = select_modules(wm, ctx, labels, communities)
            relevant_mods = [module_wms[l] for l in relevant_labels if l in module_wms]

            if not relevant_mods:
                modular_times.append(avg_full)  # fallback to full
                continue

            t0 = time.perf_counter()
            query_wm = merge_modules(relevant_mods)
            query_wm.register_control_tokens(["retrieve", "optionState", "generate",
                                               "review", "submit", "absorb", "skip"])
            query_wm.reset_memory()
            query_wm.observe_tokens(ctx, read_only=True)
            options = [["Paris"], ["Berlin"], ["Rome"], ["Tokyo"], ["Madrid"]]
            query_wm.get_compact_state_structured(options, context_tokens=ctx)
            modular_times.append(time.perf_counter() - t0)

        avg_mod = sum(modular_times) / len(modular_times)
        speedup = avg_full / avg_mod if avg_mod > 0 else 0
        log(f"    Modular:     {avg_mod*1000:.2f}ms per query")
        log(f"    Speedup:     {speedup:.1f}x")

        # Module selection stats
        mod_sizes_selected = []
        for ctx in test_contexts[:20]:
            rel = select_modules(wm, ctx, labels, communities)
            total_nodes = sum(len(communities[l]) for l in rel if l in communities)
            mod_sizes_selected.append(total_nodes)
        avg_selected = sum(mod_sizes_selected) / len(mod_sizes_selected)
        log(f"    Avg nodes loaded: {avg_selected:.0f} / {diag['total_nodes']} "
            f"({avg_selected/diag['total_nodes']*100:.0f}%)")

        # Accuracy check: full WM vs modular on TokenMath and FactsQA
        log(f"\n  Accuracy check (20 eps each):")
        for env_name, env_cls, env_kw in [
            ("TokenMath", TokenMathEnv, {}),
            ("FactsQA", FactsQAEnv, {"difficulty": 1}),
        ]:
            acc_full = eval_accuracy(wm, an, env_cls, env_kw, eval_eps=20)

            # Build modular query WM for this domain
            # Collect all tokens this domain might use
            env_test = env_cls(**env_kw)
            env_test.set_tools(wm, an=an)
            env_test._enabled_controls = {"optionState", "retrieve"}
            sample_tokens = set()
            for _ in range(30):
                env_test.reset()
                ctx = env_test.get_context_tokens()
                if ctx:
                    sample_tokens.update(ctx)
                opts = env_test.get_option_tokens()
                for o in opts:
                    if o:
                        sample_tokens.update(o)

            # Select modules covering these tokens + their strong neighbors
            all_labels = set()
            for rel_labels in [select_modules(wm, list(sample_tokens), labels, communities)]:
                all_labels.update(rel_labels)
            relevant_mods = [module_wms[l] for l in all_labels if l in module_wms]

            if relevant_mods:
                query_wm = merge_modules(relevant_mods)
                query_wm.register_control_tokens(["retrieve", "optionState", "generate",
                                                   "review", "submit", "absorb", "skip"])
                mod_diag = query_wm.get_diagnostics()
                acc_mod = eval_accuracy(query_wm, an, env_cls, env_kw, eval_eps=20)
                log(f"    {env_name:>10}: full={acc_full:.0%}  "
                    f"modular={acc_mod:.0%} ({mod_diag['total_nodes']} nodes)")
            else:
                log(f"    {env_name:>10}: full={acc_full:.0%}  modular=N/A (no modules)")

    log(f"\n{'=' * 65}")
    log("  DONE")
    log(f"{'=' * 65}")


if __name__ == "__main__":
    main()
