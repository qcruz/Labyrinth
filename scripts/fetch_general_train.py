#!/usr/bin/env python3
"""
Fetch diverse text passages and generate questions for GenTrain.

Sources:
  - Wikipedia random articles (primary — reliable, diverse, no auth)
  - Cached corpus passages (fallback when offline)
  - Book library passages

Maintains a persistent question database at data/gentrain_db.json.
Questions are pre-generated cloze items with per-question stats.
Old/mastered/broken questions are retired. New passages fetched to replace them.

Usage:
  python3 scripts/fetch_general_train.py              # Fetch 50 passages, generate Qs
  python3 scripts/fetch_general_train.py --count 200  # Fetch 200
  python3 scripts/fetch_general_train.py --status     # Show DB stats
  python3 scripts/fetch_general_train.py --rotate     # Retire stale, fetch replacements
"""

import argparse
import json
import os
import random
import re
import ssl
import sys
import time
import urllib.request
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generators.gentrain_db import GenTrainDB

# Handle SSL cert issues on macOS
try:
    _SSL_CTX = ssl.create_default_context()
except Exception:
    _SSL_CTX = ssl._create_unverified_context()

try:
    urllib.request.urlopen("https://en.wikipedia.org", timeout=5, context=_SSL_CTX)
except Exception:
    _SSL_CTX = ssl._create_unverified_context()

MIN_PASSAGE_TOKENS = 15
MAX_PASSAGE_TOKENS = 200

# Topics for targeted Wikipedia fetches
TOPIC_SEEDS = [
    "mathematics", "physics", "chemistry", "biology", "astronomy",
    "history", "geography", "philosophy", "psychology", "economics",
    "literature", "poetry", "music", "art", "architecture",
    "computer science", "engineering", "medicine", "ecology", "geology",
    "linguistics", "sociology", "anthropology", "law", "politics",
    "mythology", "religion", "sports", "cooking", "technology",
    "ocean", "forest", "climate", "evolution", "genetics",
    "quantum mechanics", "relativity", "calculus", "statistics",
    "democracy", "renaissance", "industrial revolution", "space exploration",
]


def tokenize_simple(text: str) -> list[str]:
    """Simple whitespace tokenizer. Preserves punctuation — the model
    needs to learn punctuation patterns just like any other token."""
    tokens = []
    for word in text.split():
        if word:
            tokens.append(word.lower())
    return tokens


def clean_wiki_text(text: str) -> str:
    """Clean Wikipedia extract text."""
    text = re.sub(r'\([^)]*\)', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'={2,}[^=]+=+', '', text)
    return text.strip()


def fetch_wikipedia_random(count: int = 10) -> list[dict]:
    """Fetch random Wikipedia article extracts."""
    entries = []
    url = (f"https://en.wikipedia.org/w/api.php?"
           f"action=query&generator=random&grnnamespace=0&grnlimit={min(count, 20)}"
           f"&prop=extracts&exintro=1&explaintext=1&exlimit={min(count, 20)}"
           f"&format=json")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode())

        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            title = page.get("title", "")
            extract = page.get("extract", "")
            if not extract or len(extract) < 50:
                continue

            extract = clean_wiki_text(extract)
            sentences = re.split(r'(?<=[.!?])\s+', extract)
            passage = ""
            for sent in sentences:
                if len(tokenize_simple(passage + " " + sent)) > MAX_PASSAGE_TOKENS:
                    break
                passage = (passage + " " + sent).strip()

            tokens = tokenize_simple(passage)
            if len(tokens) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "wikipedia",
                    "topic": title.lower(),
                    "text": passage,
                    "tokens": tokens,
                    "fetched_at": int(time.time()),
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  Wikipedia random fetch error: {e}")

    return entries


def fetch_wikipedia_topic(topic: str) -> list[dict]:
    """Fetch Wikipedia article for a specific topic."""
    entries = []
    url = (f"https://en.wikipedia.org/w/api.php?"
           f"action=query&titles={urllib.request.quote(topic)}"
           f"&prop=extracts&exintro=0&explaintext=1&exlimit=1"
           f"&format=json")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode())

        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                continue
            title = page.get("title", topic)
            extract = page.get("extract", "")
            if not extract or len(extract) < 100:
                continue

            extract = clean_wiki_text(extract)
            sentences = re.split(r'(?<=[.!?])\s+', extract)

            passage = ""
            for sent in sentences:
                candidate = (passage + " " + sent).strip()
                if len(tokenize_simple(candidate)) > MAX_PASSAGE_TOKENS:
                    tokens = tokenize_simple(passage)
                    if len(tokens) >= MIN_PASSAGE_TOKENS:
                        entries.append({
                            "source": "wikipedia",
                            "topic": title.lower(),
                            "text": passage,
                            "tokens": tokens,
                            "fetched_at": int(time.time()),
                        })
                    passage = sent
                else:
                    passage = candidate

            tokens = tokenize_simple(passage)
            if len(tokens) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "wikipedia",
                    "topic": title.lower(),
                    "text": passage,
                    "tokens": tokens,
                    "fetched_at": int(time.time()),
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  Wikipedia topic fetch error ({topic}): {e}")

    return entries


def extract_corpus_passages(count: int = 50) -> list[dict]:
    """Extract passages from the existing text corpus."""
    corpus_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "data", "text_corpus", "corpus.json")
    if not os.path.exists(corpus_path):
        return []

    with open(corpus_path) as f:
        corpus = json.load(f)

    sequences = corpus.get("sequences", [])
    if not sequences:
        return []

    entries = []
    random.shuffle(sequences)
    for seq in sequences[:count * 3]:
        tokens = seq if isinstance(seq, list) else seq.get("tokens", [])
        if len(tokens) < MIN_PASSAGE_TOKENS:
            continue
        tokens = [str(t).lower() for t in tokens[:MAX_PASSAGE_TOKENS]]
        topic_tokens = [t for t in tokens[:10] if t not in
                        {"the", "a", "an", "of", "in", "to", "and", "is", "was"}]
        topic = " ".join(topic_tokens[:3]) if topic_tokens else "corpus"
        entries.append({
            "source": "corpus",
            "topic": topic,
            "text": " ".join(tokens),
            "tokens": tokens,
            "fetched_at": int(time.time()),
        })
        if len(entries) >= count:
            break

    return entries


def extract_book_passages(count: int = 50) -> list[dict]:
    """Extract passages from book library."""
    lib_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "book_library")
    if not os.path.isdir(lib_dir):
        return []

    entries = []
    for fname in os.listdir(lib_dir):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(lib_dir, fname)) as f:
                book = json.load(f)
        except Exception:
            continue

        title = book.get("title", fname)
        chapters = book.get("chapters", [])
        for ch in chapters:
            tokens = ch.get("tokens", [])
            if len(tokens) < 30:
                continue
            start = random.randint(0, max(0, len(tokens) - MAX_PASSAGE_TOKENS))
            window = [str(t).lower() for t in tokens[start:start + MAX_PASSAGE_TOKENS]]
            if len(window) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "book",
                    "topic": title.lower(),
                    "text": " ".join(window),
                    "tokens": window,
                    "fetched_at": int(time.time()),
                })
        if len(entries) >= count:
            break

    random.shuffle(entries)
    return entries[:count]


def fetch_simple_wikipedia(count: int = 10) -> list[dict]:
    """Fetch from Simple English Wikipedia — simpler language, broader accessibility."""
    entries = []
    url = (f"https://simple.wikipedia.org/w/api.php?"
           f"action=query&generator=random&grnnamespace=0&grnlimit={min(count, 20)}"
           f"&prop=extracts&exintro=1&explaintext=1&exlimit={min(count, 20)}"
           f"&format=json")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode())
        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            title = page.get("title", "")
            extract = page.get("extract", "")
            if not extract or len(extract) < 50:
                continue
            extract = clean_wiki_text(extract)
            sentences = re.split(r'(?<=[.!?])\s+', extract)
            passage = ""
            for sent in sentences:
                if len(tokenize_simple(passage + " " + sent)) > MAX_PASSAGE_TOKENS:
                    break
                passage = (passage + " " + sent).strip()
            tokens = tokenize_simple(passage)
            if len(tokens) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "simple_wikipedia",
                    "topic": title.lower(),
                    "text": passage,
                    "tokens": tokens,
                    "fetched_at": int(time.time()),
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  Simple Wikipedia fetch error: {e}")
    return entries


def fetch_wikiquote_random(count: int = 10) -> list[dict]:
    """Fetch random quotes from Wikiquote — diverse perspectives and phrasings."""
    entries = []
    url = (f"https://en.wikiquote.org/w/api.php?"
           f"action=query&generator=random&grnnamespace=0&grnlimit={min(count, 20)}"
           f"&prop=extracts&exintro=1&explaintext=1&exlimit={min(count, 20)}"
           f"&format=json")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode())
        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            title = page.get("title", "")
            extract = page.get("extract", "")
            if not extract or len(extract) < 50:
                continue
            extract = clean_wiki_text(extract)
            sentences = re.split(r'(?<=[.!?])\s+', extract)
            passage = ""
            for sent in sentences:
                if len(tokenize_simple(passage + " " + sent)) > MAX_PASSAGE_TOKENS:
                    break
                passage = (passage + " " + sent).strip()
            tokens = tokenize_simple(passage)
            if len(tokens) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "wikiquote",
                    "topic": title.lower(),
                    "text": passage,
                    "tokens": tokens,
                    "fetched_at": int(time.time()),
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  Wikiquote fetch error: {e}")
    return entries


def fetch_wiktionary_random(count: int = 10) -> list[dict]:
    """Fetch word definitions from Wiktionary — vocabulary and usage patterns."""
    entries = []
    url = (f"https://en.wiktionary.org/w/api.php?"
           f"action=query&generator=random&grnnamespace=0&grnlimit={min(count, 20)}"
           f"&prop=extracts&explaintext=1&exlimit={min(count, 20)}"
           f"&format=json")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthBot/1.0"})
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode())
        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            title = page.get("title", "")
            extract = page.get("extract", "")
            if not extract or len(extract) < 50:
                continue
            extract = clean_wiki_text(extract)
            # Take first few sentences (definitions)
            sentences = re.split(r'(?<=[.!?])\s+', extract)
            passage = ""
            for sent in sentences[:5]:
                candidate = (passage + " " + sent).strip()
                if len(tokenize_simple(candidate)) > MAX_PASSAGE_TOKENS:
                    break
                passage = candidate
            tokens = tokenize_simple(passage)
            if len(tokens) >= MIN_PASSAGE_TOKENS:
                entries.append({
                    "source": "wiktionary",
                    "topic": title.lower(),
                    "text": passage,
                    "tokens": tokens,
                    "fetched_at": int(time.time()),
                })
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  Wiktionary fetch error: {e}")
    return entries


# Source weights for balanced fetching
SOURCES = [
    ("wikipedia_random", fetch_wikipedia_random, 0.30),
    ("wikipedia_topic", None, 0.25),  # handled separately
    ("simple_wikipedia", fetch_simple_wikipedia, 0.15),
    ("wikiquote", fetch_wikiquote_random, 0.10),
    ("wiktionary", fetch_wiktionary_random, 0.10),
    ("corpus", extract_corpus_passages, 0.05),
    ("books", extract_book_passages, 0.05),
]


def fetch_batch(count: int = 50, verbose: bool = True) -> list[dict]:
    """Fetch a batch of passages from diverse sources with balanced sampling."""
    all_entries = []

    # Allocate counts per source
    wiki_random_n = int(count * 0.30)
    wiki_topic_n = int(count * 0.25)
    simple_n = int(count * 0.15)
    quote_n = int(count * 0.10)
    wikt_n = int(count * 0.10)

    if verbose:
        print(f"Fetching from diverse sources (target {count} passages)...")

    # Wikipedia random (batches of 20)
    for _ in range(0, wiki_random_n, 20):
        batch = fetch_wikipedia_random(min(20, wiki_random_n))
        all_entries.extend(batch)
        if verbose:
            print(f"  Wikipedia random: +{len(batch)} ({len(all_entries)} total)")
        time.sleep(0.5)

    # Wikipedia topics
    topics = random.sample(TOPIC_SEEDS, min(wiki_topic_n, len(TOPIC_SEEDS)))
    for topic in topics:
        batch = fetch_wikipedia_topic(topic)
        all_entries.extend(batch)
        if verbose and batch:
            print(f"  Wikipedia '{topic}': +{len(batch)} ({len(all_entries)} total)")
        time.sleep(0.5)

    # Simple Wikipedia
    batch = fetch_simple_wikipedia(simple_n)
    all_entries.extend(batch)
    if verbose:
        print(f"  Simple Wikipedia: +{len(batch)} ({len(all_entries)} total)")
    time.sleep(0.5)

    # Wikiquote
    batch = fetch_wikiquote_random(quote_n)
    all_entries.extend(batch)
    if verbose:
        print(f"  Wikiquote: +{len(batch)} ({len(all_entries)} total)")
    time.sleep(0.5)

    # Wiktionary
    batch = fetch_wiktionary_random(wikt_n)
    all_entries.extend(batch)
    if verbose:
        print(f"  Wiktionary: +{len(batch)} ({len(all_entries)} total)")

    # Fallback to local sources if web fetch was poor
    if len(all_entries) < count // 2:
        if verbose:
            print("  Web fetch insufficient, adding local sources...")
        corpus_entries = extract_corpus_passages(count // 3)
        all_entries.extend(corpus_entries)
        if verbose:
            print(f"  Corpus: +{len(corpus_entries)} ({len(all_entries)} total)")
        book_entries = extract_book_passages(count // 3)
        all_entries.extend(book_entries)
        if verbose:
            print(f"  Books: +{len(book_entries)} ({len(all_entries)} total)")

    return all_entries


def main():
    parser = argparse.ArgumentParser(description="Fetch text for GenTrain")
    parser.add_argument("--count", type=int, default=50, help="Passages to fetch")
    parser.add_argument("--status", action="store_true", help="Show DB stats")
    parser.add_argument("--rotate", action="store_true",
                        help="Retire stale data, fetch replacements")
    parser.add_argument("--stale-days", type=int, default=30,
                        help="Age in days to consider passages stale")
    args = parser.parse_args()

    db = GenTrainDB()
    db.load()

    if args.status:
        s = db.summary()
        if s["total_questions"] == 0:
            print("DB is empty.")
            return
        print(f"Questions: {s['total_questions']} (active: {s['active']}, retired: {s['retired']})")
        print(f"Passages: {s['passages']}")
        print(f"Total attempts: {s['total_attempts']}")
        print(f"Domains: {s['domains']}")
        print(f"Tiers: {dict(sorted(s['tiers'].items()))}")
        return

    if args.rotate:
        print(f"Rotating stale data (>{args.stale_days} days)...")
        retired = db.rotate_stale(args.stale_days)
        print(f"  Retired {retired} questions from stale passages")

        # Check how many active questions remain
        active = len(db.active_questions())
        print(f"  Active questions remaining: {active}")

        # Keep a small trickle of diverse passages while the source pool is healthy.
        needed = max(args.count, (2000 - active) // 5) if active < 1000 else min(10, args.count)
        if needed > 0:
            print(f"  Fetching {needed} replacement passages...")
            new_passages = fetch_batch(needed)
            added = db.add_passages(new_passages)
            print(f"  Generated {added} new questions")

        db.save()
        s = db.summary()
        print(f"Final: {s['active']} active questions, {s['passages']} passages")
        return

    # Default: fetch and add passages
    s = db.summary()
    print(f"Current DB: {s['active']} active questions, {s['passages']} passages")

    new_passages = fetch_batch(args.count)
    if new_passages:
        added = db.add_passages(new_passages)
        db.save()
        s = db.summary()
        print(f"Added {len(new_passages)} passages → {added} new questions")
        print(f"DB now: {s['active']} active questions, {s['passages']} passages")
        print(f"Domains: {s['domains']}")
    else:
        print("No new passages fetched (network issue?)")


if __name__ == "__main__":
    main()
