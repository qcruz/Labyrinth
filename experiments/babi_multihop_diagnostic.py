"""
bAbI Multi-Hop Diagnostic

Tests whether multi-hop edge recency can solve bAbI tasks 2-3.

For task 2 ("where is the football?"):
  Hop 0: football → who? (highest recency neighbor = the person who last had it)
  Hop 1: person → where? (highest recency neighbor among locations = where they were)

This tests whether the WM's edge graph naturally supports multi-hop
episodic reasoning through recency chains.

Usage:
    python3 -m experiments.babi_multihop_diagnostic --task 2
"""

import argparse
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.environments.babi import (
    BabiEnv, parse_babi_file, generate_teaching_sequences, _task_file,
)


LOCATIONS = {"bathroom", "bedroom", "garden", "hallway", "kitchen", "office"}
PERSONS = {"mary", "john", "sandra", "daniel"}
OBJECTS = {"football", "milk", "apple"}


def get_top_recency_neighbors(wm, token: str, filter_set: set = None,
                               top_k: int = 5) -> list[tuple[str, float]]:
    """Find tokens most recently associated with the given token via edges."""
    if token not in wm.vocab:
        return []

    node_id = wm.vocab[token]
    neighbors = wm._neighbors.get(node_id, set())

    scored = []
    for nb_id in neighbors:
        nb_token = wm.reverse_vocab.get(nb_id, "?")
        if filter_set and nb_token not in filter_set:
            continue

        # Check both edge directions
        max_rec = 0.0
        e1 = wm._edges.get((node_id, nb_id))
        if e1:
            max_rec = max(max_rec, e1.get("recency", 0.0))
        e2 = wm._edges.get((nb_id, node_id))
        if e2:
            max_rec = max(max_rec, e2.get("recency", 0.0))
        scored.append((nb_token, max_rec))

    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


def diagnose_multihop(task_id: int, num_stories: int = 50, seed: int = 42):
    random.seed(seed)

    train_path = _task_file(task_id, "train")
    train_stories = parse_babi_file(train_path)
    teaching_seqs = generate_teaching_sequences(train_stories)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(teaching_seqs, verbose=False)
    diag = wm.get_diagnostics()
    print(f"WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    env = BabiEnv(task_id=task_id, split="train", max_rounds=1)

    # Track multi-hop accuracy
    hop0_correct = 0  # Direct edge recency picks correct answer
    hop1_correct = 0  # 2-hop chain picks correct answer
    hop2_correct = 0  # 3-hop chain picks correct answer
    total = 0

    for trial in range(num_stories):
        wm.reset_memory()
        env.reset()

        # Observe story statements
        for stmt in env.get_statement_tokens():
            wm.observe_sequence(stmt)

        answer = env.options[env.correct_idx]
        question = env.context_tokens
        options = env.options

        # Extract subject of the question
        # Task 1-3: "where is <subject>" or "where is the <subject>"
        subject_tokens = [t for t in question
                          if t not in {"where", "is", "the", "was", "before"}]

        if trial < 5:
            print(f"\n--- Story {trial + 1} ---")
            print(f"  Question: {question}")
            print(f"  Subject: {subject_tokens}")
            print(f"  Answer: {answer}")
            print(f"  Options: {options}")

        # === Hop 0: Direct recency from subject to locations ===
        hop0_scores = {}
        for opt in options:
            max_rec = 0.0
            for subj in subject_tokens:
                neighbors = get_top_recency_neighbors(wm, subj, {opt})
                if neighbors:
                    max_rec = max(max_rec, neighbors[0][1])
            hop0_scores[opt] = max_rec

        hop0_pick = max(hop0_scores, key=hop0_scores.get)
        if hop0_pick == answer:
            hop0_correct += 1

        # === Hop 1: Subject → intermediary → location ===
        # Find what's most recently connected to the subject
        # (could be a person, object, or action word)
        intermediaries = []
        for subj in subject_tokens:
            top_neighbors = get_top_recency_neighbors(wm, subj, top_k=10)
            intermediaries.extend(top_neighbors)

        # Filter for meaningful intermediaries (persons, objects)
        meaningful = [(t, r) for t, r in intermediaries
                      if t in PERSONS | OBJECTS and t not in set(subject_tokens)]
        meaningful.sort(key=lambda x: -x[1])

        hop1_scores = {}
        if meaningful:
            pivot = meaningful[0][0]
            # From pivot, find locations by recency
            for opt in options:
                rec = 0.0
                neighbors = get_top_recency_neighbors(wm, pivot, {opt})
                if neighbors:
                    rec = neighbors[0][1]
                hop1_scores[opt] = rec

            hop1_pick = max(hop1_scores, key=hop1_scores.get) if hop1_scores else ""
            if hop1_pick == answer:
                hop1_correct += 1

            # === Hop 2: Subject → intermediary1 → intermediary2 → location ===
            # For task 3, we might need another hop
            inter2_neighbors = get_top_recency_neighbors(wm, pivot, top_k=10)
            meaningful2 = [(t, r) for t, r in inter2_neighbors
                           if t in PERSONS | OBJECTS
                           and t not in set(subject_tokens) | {pivot}]
            meaningful2.sort(key=lambda x: -x[1])

            hop2_scores = {}
            if meaningful2:
                pivot2 = meaningful2[0][0]
                for opt in options:
                    rec = 0.0
                    neighbors = get_top_recency_neighbors(wm, pivot2, {opt})
                    if neighbors:
                        rec = neighbors[0][1]
                    hop2_scores[opt] = rec

                hop2_pick = max(hop2_scores, key=hop2_scores.get) if hop2_scores else ""
                if hop2_pick == answer:
                    hop2_correct += 1
        else:
            pivot = "?"

        if trial < 5:
            print(f"  Hop 0 (direct): {hop0_scores} → {hop0_pick} {'OK' if hop0_pick == answer else 'WRONG'}")
            if meaningful:
                print(f"  Pivot: {pivot} (recency {meaningful[0][1]:.3f})")
                print(f"  Hop 1 (via {pivot}): {hop1_scores} → {hop1_pick} {'OK' if hop1_pick == answer else 'WRONG'}")
            else:
                print(f"  No meaningful pivot found")

        total += 1

    print(f"\n{'=' * 60}")
    print(f"  MULTI-HOP DIAGNOSTIC — Task {task_id} ({num_stories} stories)")
    print(f"{'=' * 60}")
    print(f"  {'Method':<30} {'Accuracy':>10} {'Random':>10}")
    print(f"  {'─' * 52}")
    print(f"  {'Hop 0 (direct recency)':<30} {hop0_correct/total:>9.1%} {'20%':>10}")
    print(f"  {'Hop 1 (2-hop chain)':<30} {hop1_correct/total:>9.1%} {'20%':>10}")
    print(f"  {'Hop 2 (3-hop chain)':<30} {hop2_correct/total:>9.1%} {'20%':>10}")
    print(f"  {'Best of hop 0 or 1':<30} {max(hop0_correct, hop1_correct)/total:>9.1%} {'20%':>10}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=2)
    parser.add_argument("--stories", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    diagnose_multihop(args.task, args.stories, args.seed)
