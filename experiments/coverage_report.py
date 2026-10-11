"""
WM Coverage Report — Analyze what the WM knows and where it has gaps.

Scans the WM graph to report:
  1. Domain coverage: which fact domains have strong/weak representation
  2. Vocabulary presence: tokens that exist vs are missing
  3. Relation density: how well-connected different knowledge areas are
  4. Conversation coverage: what queries the chat can handle

Usage:
    python3 -m experiments.coverage_report
    python3 -m experiments.coverage_report --chat  # test chat coverage
"""

import argparse
import random
import sys
import os
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators import starter_library
from src.data_generators.facts_generator import (
    facts_starter_library, CAPITALS, ELEMENTS, CATEGORIES, DAYS, MONTHS,
    CONTINENTS,
)
from src.data_generators.text_generator import text_starter_library
from src.data_generators.conversation_generator import conversation_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library


def vocab_coverage(wm, token_sets: dict[str, list[str]]) -> dict:
    """Check which tokens from each domain are in the WM vocab."""
    results = {}
    for domain, tokens in token_sets.items():
        present = [t for t in tokens if t in wm.vocab]
        missing = [t for t in tokens if t not in wm.vocab]
        results[domain] = {
            "total": len(tokens),
            "present": len(present),
            "missing": missing,
            "coverage": len(present) / max(len(tokens), 1),
        }
    return results


def relation_density(wm, relations: list[tuple[str, str, str]]) -> dict:
    """Check how many relations have co-occurring sequences in the WM."""
    found = 0
    missing_pairs = []
    for subj, rel, obj in relations:
        subj_id = wm.vocab.get(subj)
        obj_id = wm.vocab.get(obj)
        if subj_id is None or obj_id is None:
            missing_pairs.append((subj, rel, obj))
            continue

        # Check if subj and obj share any sequences
        subj_seqs = set()
        obj_seqs = set()
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if tid == subj_id:
                subj_seqs |= seq_set
            if tid == obj_id:
                obj_seqs |= seq_set

        if subj_seqs & obj_seqs:
            found += 1
        else:
            missing_pairs.append((subj, rel, obj))

    total = len(relations)
    return {
        "total": total,
        "found": found,
        "coverage": found / max(total, 1),
        "missing": missing_pairs[:10],  # show first 10
    }


def conversation_coverage(wm) -> dict:
    """Check what percentage of REPLY sequences exist in the WM."""
    reply_id = wm.vocab.get("REPLY")
    if reply_id is None:
        return {"reply_sequences": 0, "has_reply_token": False}

    reply_seqs = set()
    for (tid, pos), seq_set in wm._token_pos_sequences.items():
        if tid == reply_id:
            reply_seqs |= seq_set

    return {
        "reply_sequences": len(reply_seqs),
        "has_reply_token": True,
    }


def chat_test(wm, queries: list[list[str]]) -> dict:
    """Test which queries find REPLY-delimited responses."""
    from chat import find_reply_sequences, find_relevant_tokens

    results = {"total": len(queries), "reply_match": 0, "token_match": 0,
               "no_match": 0, "details": []}

    for query in queries:
        reply_resps = find_reply_sequences(wm, query)
        if reply_resps:
            results["reply_match"] += 1
            results["details"].append({
                "query": " ".join(query),
                "type": "reply",
                "response": " ".join(reply_resps[0]),
            })
        else:
            relevant = find_relevant_tokens(wm, query, n=5)
            if relevant:
                results["token_match"] += 1
                results["details"].append({
                    "query": " ".join(query),
                    "type": "token_fallback",
                    "response": relevant[0][0],
                })
            else:
                results["no_match"] += 1
                results["details"].append({
                    "query": " ".join(query),
                    "type": "no_match",
                    "response": None,
                })

    return results


def run_report(args):
    print("=" * 60)
    print("  WM COVERAGE REPORT")
    print("=" * 60)

    random.seed(42)

    # Build WM with all data
    print("\n  Loading data...")
    all_data = (list(starter_library("standard")) +
                list(facts_starter_library("standard")) +
                list(text_starter_library("standard")) +
                list(conversation_starter_library("standard")) +
                list(topic_continuation_starter_library("standard")) +
                list(text_generation_starter_library("comprehensive")))
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"  Teaching sequences: {len(all_data)}")

    # ── Vocabulary Coverage ──
    print("\n  VOCABULARY COVERAGE")
    print("  " + "─" * 55)

    token_sets = {
        "Countries": list(CAPITALS.keys()),
        "Capitals": list(CAPITALS.values()),
        "Elements": list(ELEMENTS.keys()),
        "Symbols": [p["symbol"] for p in ELEMENTS.values()],
        "Animals": [m for members in CATEGORIES.values()
                    for m in members if CATEGORIES.get("mammal")],
        "Days": DAYS,
        "Months": MONTHS,
        "Continents": list(CONTINENTS.keys()),
    }

    vc = vocab_coverage(wm, token_sets)
    for domain, info in sorted(vc.items(), key=lambda x: x[1]["coverage"]):
        bar = "█" * int(info["coverage"] * 20) + "░" * (20 - int(info["coverage"] * 20))
        print(f"  {domain:<15} {bar} {info['present']}/{info['total']} "
              f"({info['coverage']:.0%})")
        if info["missing"]:
            print(f"  {'':15} missing: {', '.join(info['missing'][:5])}")

    # ── Relation Density ──
    print("\n  RELATION DENSITY")
    print("  " + "─" * 55)

    relations = []
    for country, capital in CAPITALS.items():
        relations.append((country, "has_capital", capital))
    for category, members in CATEGORIES.items():
        for member in members:
            relations.append((member, "is_a", category))
    for element, props in ELEMENTS.items():
        relations.append((element, "has_symbol", props["symbol"]))
    for i, day in enumerate(DAYS[:-1]):
        relations.append((day, "followed_by", DAYS[i + 1]))

    rd = relation_density(wm, relations)
    print(f"  Relations checked: {rd['total']}")
    print(f"  Found in WM:       {rd['found']} ({rd['coverage']:.0%})")
    if rd["missing"]:
        print(f"  Missing (first 5):")
        for subj, rel, obj in rd["missing"][:5]:
            print(f"    {subj} {rel} {obj}")

    # ── Conversation Coverage ──
    print("\n  CONVERSATION COVERAGE")
    print("  " + "─" * 55)

    cc = conversation_coverage(wm)
    print(f"  REPLY token in vocab: {cc['has_reply_token']}")
    print(f"  REPLY sequences:      {cc['reply_sequences']}")

    # ── Chat Coverage Test ──
    if args.chat:
        print("\n  CHAT QUERY TEST")
        print("  " + "─" * 55)

        from chat import tokenize
        raw_queries = [
            # Geography (should work)
            "what capital France",
            "where Japan",
            "tell about Brazil",
            # Taxonomy (should work)
            "cat is_a",
            "what are mammals",
            "tell about eagle",
            # Science (should work)
            "symbol gold",
            "state carbon",
            # Temporal (should work)
            "what after Monday",
            "Friday followed_by",
            # Greetings (should work)
            "hello",
            "help",
            # Unknown topics (should fail gracefully)
            "what is quantum physics",
            "who invented the telephone",
            "how does photosynthesis work",
            "what is the meaning of life",
            # Multi-word natural queries
            "what animals are mammals",
            "tell me about the element iron",
            "what day comes after Wednesday",
        ]
        test_queries = [tokenize(q) for q in raw_queries]

        ct = chat_test(wm, test_queries)
        print(f"  Total queries:   {ct['total']}")
        print(f"  REPLY match:     {ct['reply_match']} "
              f"({ct['reply_match']/ct['total']:.0%})")
        print(f"  Token fallback:  {ct['token_match']} "
              f"({ct['token_match']/ct['total']:.0%})")
        print(f"  No match:        {ct['no_match']} "
              f"({ct['no_match']/ct['total']:.0%})")

        print(f"\n  Details:")
        for d in ct["details"]:
            icon = "✓" if d["type"] == "reply" else ("~" if d["type"] == "token_fallback" else "✗")
            resp = d["response"] or "—"
            if len(resp) > 45:
                resp = resp[:42] + "..."
            print(f"  {icon} {d['query']:<35s} → {resp}")

    # ── Summary ──
    print("\n" + "=" * 60)
    all_coverage = [info["coverage"] for info in vc.values()]
    avg_vocab = sum(all_coverage) / len(all_coverage)
    print(f"  Avg vocab coverage:  {avg_vocab:.0%}")
    print(f"  Relation coverage:   {rd['coverage']:.0%}")
    print(f"  REPLY sequences:     {cc['reply_sequences']}")
    if args.chat:
        print(f"  Chat REPLY rate:     {ct['reply_match']}/{ct['total']} "
              f"({ct['reply_match']/ct['total']:.0%})")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WM Coverage Report")
    parser.add_argument("--chat", action="store_true",
                        help="Include chat query coverage test")
    args = parser.parse_args()
    run_report(args)
