"""
Add Gutenberg book library chapters to the TextGen corpus.

Reads chapter-segmented books from data/book_library/ and adds them
as overlapping windowed sequences to data/text_corpus/corpus.json.

Each chapter is split into overlapping windows (default 25 tokens,
stride 8) matching the existing corpus format.

Usage:
    python3 scripts/add_books_to_corpus.py
    python3 scripts/add_books_to_corpus.py --dry-run     # show what would be added
    python3 scripts/add_books_to_corpus.py --window 30 --stride 10
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tools.text_corpus import load_corpus, save_corpus, corpus_stats

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "book_library")


def load_books() -> list[dict]:
    books = []
    if not os.path.isdir(LIBRARY_DIR):
        return books
    for fname in sorted(os.listdir(LIBRARY_DIR)):
        if fname.endswith(".json"):
            with open(os.path.join(LIBRARY_DIR, fname)) as f:
                books.append(json.load(f))
    return books


def add_book_to_corpus(book: dict, corpus: dict,
                       window_size: int = 25, stride: int = 8) -> int:
    """Add a book's chapters to the corpus. Returns number of sequences added."""
    source_key = f"gutenberg_{book['id']}"

    # Skip if already added
    if source_key in corpus.get("sources", {}):
        return 0

    new_seqs = 0
    for chapter in book.get("chapters", []):
        tokens = chapter["tokens"]
        if len(tokens) < 10:
            continue

        # Sliding window
        if len(tokens) <= window_size:
            corpus["sequences"].append(tokens)
            corpus["total_tokens"] += len(tokens)
            new_seqs += 1
        else:
            for i in range(0, len(tokens) - window_size + 1, stride):
                window = tokens[i:i + window_size]
                corpus["sequences"].append(window)
                corpus["total_tokens"] += len(window)
                new_seqs += 1
            # Include tail
            tail = tokens[-window_size:]
            if len(tail) >= 10:
                corpus["sequences"].append(tail)
                corpus["total_tokens"] += len(tail)
                new_seqs += 1

    if "sources" not in corpus:
        corpus["sources"] = {}
    corpus["sources"][source_key] = new_seqs
    return new_seqs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Show what would be added")
    parser.add_argument("--window", type=int, default=25, help="Window size (default 25)")
    parser.add_argument("--stride", type=int, default=8, help="Stride (default 8)")
    args = parser.parse_args()

    books = load_books()
    if not books:
        print("No books found in data/book_library/")
        sys.exit(1)

    print(f"Found {len(books)} books in library", flush=True)

    corpus = load_corpus()
    before = corpus_stats(corpus)
    print(f"Corpus before: {before['sequences']} seqs, {before['total_tokens']} tokens", flush=True)

    total_added = 0
    for book in books:
        source_key = f"gutenberg_{book['id']}"
        if source_key in corpus.get("sources", {}):
            print(f"  Skip (already added): {book['title']}", flush=True)
            continue

        if args.dry_run:
            # Estimate sequences
            total_ch_tokens = sum(len(c["tokens"]) for c in book.get("chapters", []))
            est_seqs = total_ch_tokens // args.stride
            print(f"  Would add: {book['title']} (~{est_seqs} seqs, {total_ch_tokens} tokens)", flush=True)
            total_added += est_seqs
        else:
            added = add_book_to_corpus(book, corpus, args.window, args.stride)
            total_added += added
            print(f"  Added: {book['title']} ({added} seqs)", flush=True)

    if args.dry_run:
        print(f"\nDry run: would add ~{total_added} sequences")
        return

    if total_added > 0:
        save_corpus(corpus)
        after = corpus_stats(corpus)
        print(f"\nCorpus after: {after['sequences']} seqs, {after['total_tokens']} tokens", flush=True)
        print(f"Added: {total_added} sequences from {len(books)} books", flush=True)
    else:
        print("\nNo new books to add (all already in corpus)")


if __name__ == "__main__":
    main()
