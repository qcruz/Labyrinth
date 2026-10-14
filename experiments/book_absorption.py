"""
Book Absorption Pipeline — P5/P11 Training Data Expansion.

Downloads open-access books from Project Gutenberg, tokenizes them,
absorbs into WM, and measures graph growth, dilution, and retrieval.
Then runs a sandbox observation to see if richer WM content changes
agent behavior.

Catalog covers diverse genres: fiction, philosophy, science, adventure.
All texts are public domain.

Usage:
    python3 -u -m experiments.book_absorption
    python3 -u -m experiments.book_absorption --books 5 --reps 2
"""

import argparse
import os
import random
import re
import sys
import subprocess
import torch
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library


# ── Book catalog (Project Gutenberg, all public domain) ──

BOOK_CATALOG = [
    {
        "key": "alice",
        "title": "Alice's Adventures in Wonderland",
        "author": "Lewis Carroll",
        "genre": "fiction",
        "url": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    },
    {
        "key": "grimm",
        "title": "Grimms' Fairy Tales",
        "author": "Brothers Grimm",
        "genre": "fairy_tales",
        "url": "https://www.gutenberg.org/cache/epub/2591/pg2591.txt",
    },
    {
        "key": "sherlock",
        "title": "The Adventures of Sherlock Holmes",
        "author": "Arthur Conan Doyle",
        "genre": "detective",
        "url": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
    },
    {
        "key": "frankenstein",
        "title": "Frankenstein",
        "author": "Mary Shelley",
        "genre": "gothic",
        "url": "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    },
    {
        "key": "pride",
        "title": "Pride and Prejudice",
        "author": "Jane Austen",
        "genre": "romance",
        "url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    },
    {
        "key": "odyssey",
        "title": "The Odyssey",
        "author": "Homer (Butler translation)",
        "genre": "epic",
        "url": "https://www.gutenberg.org/cache/epub/1727/pg1727.txt",
    },
    {
        "key": "darwin",
        "title": "On the Origin of Species",
        "author": "Charles Darwin",
        "genre": "science",
        "url": "https://www.gutenberg.org/cache/epub/1228/pg1228.txt",
    },
    {
        "key": "moby",
        "title": "Moby Dick",
        "author": "Herman Melville",
        "genre": "adventure",
        "url": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    },
    {
        "key": "war_of_worlds",
        "title": "The War of the Worlds",
        "author": "H.G. Wells",
        "genre": "scifi",
        "url": "https://www.gutenberg.org/cache/epub/36/pg36.txt",
    },
    {
        "key": "dracula",
        "title": "Dracula",
        "author": "Bram Stoker",
        "genre": "gothic",
        "url": "https://www.gutenberg.org/cache/epub/345/pg345.txt",
    },
]


def download_book(book: dict, cache_dir: str = "/tmp") -> str:
    """Download book text, cache locally."""
    cache_path = os.path.join(cache_dir, f"gutenberg_{book['key']}.txt")

    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return f.read()

    url = book["url"]
    try:
        result = subprocess.run(
            ["curl", "-s", "-L", url],
            capture_output=True, text=True, timeout=60)
        text = result.stdout
    except Exception as e:
        print(f"    Download failed: {e}", flush=True)
        return ""

    if text:
        with open(cache_path, "w") as f:
            f.write(text)

    return text


def extract_body(raw_text: str) -> str:
    """Strip Gutenberg header/footer."""
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    # Also try alternate marker
    alt_start = "*** START OF THIS PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    alt_end = "*** END OF THIS PROJECT GUTENBERG EBOOK"

    start = raw_text.find(start_marker)
    if start == -1:
        start = raw_text.find(alt_start)
    if start != -1:
        start = raw_text.index("\n", start) + 1
    else:
        start = 0

    end = raw_text.find(end_marker)
    if end == -1:
        end = raw_text.find(alt_end)
    if end == -1:
        end = len(raw_text)

    return raw_text[start:end].strip()


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer. Lowercase, strip punctuation."""
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)
    tokens = [t.strip("'") for t in text.split() if t.strip("'")]
    return tokens


def build_sequences(tokens: list[str], source_tag: str,
                    window_size: int = 10, stride: int = 5,
                    max_sequences: int = 2000) -> list[list[str]]:
    """Build WM absorption sequences from token stream.

    Creates:
    1. Sliding windows over raw text
    2. Source-tagged sequences for provenance
    """
    sequences = []

    # Sliding windows
    for i in range(0, len(tokens) - window_size + 1, stride):
        window = tokens[i:i + window_size]
        sequences.append(window)
        if len(sequences) >= max_sequences:
            break

    # Source-tagged samples (every 20th window)
    for i in range(0, len(tokens) - window_size + 1, stride * 4):
        window = tokens[i:i + window_size - 1]
        sequences.append([source_tag] + window)
        if len(sequences) >= max_sequences * 1.2:
            break

    return sequences


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  BOOK ABSORPTION PIPELINE — P5/P11")
    log("  Expanding WM with open-access literature")
    log("=" * 65)

    # Select books
    books = BOOK_CATALOG[:args.books]
    log(f"\n  Books to absorb: {len(books)}")
    for b in books:
        log(f"    {b['title']} ({b['author']}) — {b['genre']}")

    # ── Build baseline WM ──
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    seqs = facts_starter_library()
    wm.pre_teach(seqs * 3, verbose=False)
    diag_base = wm.get_diagnostics()
    log(f"\n  Baseline WM: {diag_base['total_nodes']} nodes, {diag_base['total_edges']} edges")

    # Baseline fact check
    fact_queries = [
        (["France", "has_capital"], "Paris"),
        (["Japan", "is_in"], "Asia"),
        (["cat", "is_a"], "mammal"),
        (["oxygen", "has_symbol"], "O"),
    ]

    def check_facts(wm_instance):
        correct = 0
        for context, expected in fact_queries:
            wm_instance.reset_memory()
            wm_instance.observe_tokens(context + ["?"], read_only=True)
            pivots = wm_instance.find_pivot_candidates(context, k=5)
            top = pivots[0][0] if pivots else "(none)"
            if top == expected:
                correct += 1
        return correct, len(fact_queries)

    base_correct, base_total = check_facts(wm)
    log(f"  Baseline facts: {base_correct}/{base_total}")

    # ── Download and absorb each book ──
    all_book_stats = []

    for book in books:
        log(f"\n{'─' * 65}")
        log(f"  ABSORBING: {book['title']}")
        log(f"{'─' * 65}")

        raw = download_book(book)
        if not raw:
            log(f"    Skipped (download failed)")
            continue

        body = extract_body(raw)
        tokens = tokenize(body)
        log(f"    Raw tokens: {len(tokens)}")
        log(f"    Unique tokens: {len(set(tokens))}")

        # Build sequences (cap at 2000 to keep it fast)
        sequences = build_sequences(
            tokens, source_tag=book["key"],
            max_sequences=args.max_seqs)
        log(f"    Sequences: {len(sequences)}")

        # Absorb
        diag_pre = wm.get_diagnostics()
        for rep in range(args.reps):
            batch = list(sequences)
            random.shuffle(batch)
            for seq in batch:
                wm.observe_sequence(seq)

        diag_post = wm.get_diagnostics()
        nodes_added = diag_post['total_nodes'] - diag_pre['total_nodes']
        edges_added = diag_post['total_edges'] - diag_pre['total_edges']
        log(f"    Nodes: +{nodes_added} ({diag_post['total_nodes']} total)")
        log(f"    Edges: +{edges_added} ({diag_post['total_edges']} total)")

        # Quick retrieval test — can we find book-specific content?
        sample_tokens = tokens[100:103] if len(tokens) > 103 else tokens[:3]
        wm.reset_memory()
        wm.observe_tokens(sample_tokens + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(sample_tokens, k=5)
        pivot_str = ", ".join(f"{t}" for t, _ in pivots[:5])
        log(f"    Retrieval test: {' '.join(sample_tokens)} → [{pivot_str}]")

        # Dilution check
        fact_correct, fact_total = check_facts(wm)
        dilution = "NONE" if fact_correct == fact_total else f"-{fact_total - fact_correct}"
        log(f"    Fact dilution: {dilution} ({fact_correct}/{fact_total})")

        all_book_stats.append({
            "title": book["title"],
            "genre": book["genre"],
            "raw_tokens": len(tokens),
            "unique_tokens": len(set(tokens)),
            "sequences": len(sequences),
            "nodes_added": nodes_added,
            "edges_added": edges_added,
            "fact_correct": fact_correct,
        })

    # ── Summary ──
    diag_final = wm.get_diagnostics()

    log(f"\n{'=' * 65}")
    log("  ABSORPTION SUMMARY")
    log(f"{'=' * 65}")

    log(f"\n  {'Book':<35} {'Tokens':>8} {'Nodes':>7} {'Edges':>8} {'Dilution':>8}")
    log(f"  {'─' * 68}")
    for s in all_book_stats:
        dilution = "NONE" if s["fact_correct"] == len(fact_queries) else f"-{len(fact_queries) - s['fact_correct']}"
        log(f"  {s['title']:<35} {s['raw_tokens']:>8,} {'+' + str(s['nodes_added']):>7}"
            f" {'+' + str(s['edges_added']):>8} {dilution:>8}")

    total_tokens = sum(s["raw_tokens"] for s in all_book_stats)
    total_nodes = diag_final['total_nodes'] - diag_base['total_nodes']
    total_edges = diag_final['total_edges'] - diag_base['total_edges']

    log(f"\n  Total tokens absorbed: {total_tokens:,}")
    log(f"  WM growth: +{total_nodes} nodes, +{total_edges} edges")
    log(f"  Final WM: {diag_final['total_nodes']} nodes, {diag_final['total_edges']} edges")
    log(f"  Final fact check: {check_facts(wm)[0]}/{len(fact_queries)}")

    # ── Genre coverage ──
    genres = set(s["genre"] for s in all_book_stats)
    log(f"\n  Genres covered: {', '.join(sorted(genres))}")

    # ── Cross-book retrieval ──
    log(f"\n  Cross-book retrieval samples:")
    cross_queries = [
        (["alice", "rabbit"], "Alice in Wonderland"),
        (["holmes", "watson"], "Sherlock Holmes"),
        (["monster", "creature"], "Frankenstein"),
        (["whale", "sea"], "Moby Dick"),
        (["species", "natural"], "Origin of Species"),
    ]
    for query, source in cross_queries:
        known = all(t in wm.vocab for t in query)
        if not known:
            log(f"    {' '.join(query):20s} — tokens not in WM (book not absorbed)")
            continue
        wm.reset_memory()
        wm.observe_tokens(query + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(query, k=5)
        pivot_str = ", ".join(f"{t}" for t, _ in pivots[:3])
        log(f"    {' '.join(query):20s} → [{pivot_str}]  ({source})")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_books.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"books_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_books.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--books", type=int, default=5,
                        help="Number of books to absorb (from catalog)")
    parser.add_argument("--reps", type=int, default=2,
                        help="Absorption repetitions per book")
    parser.add_argument("--max-seqs", type=int, default=2000,
                        help="Max sequences per book")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
