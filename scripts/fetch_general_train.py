#!/usr/bin/env python3
"""
Fetch diverse text passages for GeneralTrain environment.

Sources:
  - Wikipedia random articles (primary — reliable, diverse, no auth)
  - Cached corpus passages (fallback when offline)

Maintains a rolling cache at data/general_train_cache.json with a size cap.
Oldest entries are evicted when the cache exceeds MAX_ENTRIES.

Usage:
  python3 scripts/fetch_general_train.py              # Fetch 50 passages
  python3 scripts/fetch_general_train.py --count 200  # Fetch 200
  python3 scripts/fetch_general_train.py --status      # Show cache stats
"""

import argparse
import json
import os
import random
import re
import ssl
import time
import urllib.request
import urllib.error

# Handle SSL cert issues on macOS
try:
    _SSL_CTX = ssl.create_default_context()
except Exception:
    _SSL_CTX = ssl._create_unverified_context()

try:
    urllib.request.urlopen("https://en.wikipedia.org", timeout=5, context=_SSL_CTX)
except Exception:
    _SSL_CTX = ssl._create_unverified_context()

CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                           "data", "general_train_cache.json")
MAX_ENTRIES = 2000  # Rolling cap — oldest evicted first
MIN_PASSAGE_TOKENS = 15
MAX_PASSAGE_TOKENS = 200

# Topics for targeted Wikipedia fetches (supplements random articles)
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


def load_cache() -> list[dict]:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return []


def save_cache(entries: list[dict]):
    # Enforce rolling cap — keep newest
    if len(entries) > MAX_ENTRIES:
        entries = entries[-MAX_ENTRIES:]
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(entries, f)


def tokenize_simple(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    # Split on whitespace, then separate trailing punctuation
    tokens = []
    for word in text.split():
        # Strip and preserve punctuation
        clean = word.strip(".,;:!?\"'()[]{}—–-…")
        if clean:
            tokens.append(clean.lower())
    return tokens


def clean_wiki_text(text: str) -> str:
    """Clean Wikipedia extract text."""
    # Remove parenthetical references
    text = re.sub(r'\([^)]*\)', '', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove section headers that leaked through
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
            # Split into sentence-ish passages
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
            # Split into multiple passages from different parts of the article
            sentences = re.split(r'(?<=[.!?])\s+', extract)

            passage = ""
            for sent in sentences:
                candidate = (passage + " " + sent).strip()
                if len(tokenize_simple(candidate)) > MAX_PASSAGE_TOKENS:
                    # Save current passage if long enough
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

            # Don't forget the last passage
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
    """Extract passages from the existing text corpus as fallback."""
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
    for seq in sequences[:count * 3]:  # oversample, then filter
        tokens = seq if isinstance(seq, list) else seq.get("tokens", [])
        if len(tokens) < MIN_PASSAGE_TOKENS:
            continue
        # Truncate to max length
        tokens = [str(t).lower() for t in tokens[:MAX_PASSAGE_TOKENS]]
        # Determine a rough topic from first few significant tokens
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
            # Extract a random window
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


def fetch_batch(count: int = 50, verbose: bool = True) -> list[dict]:
    """Fetch a batch of passages from mixed sources."""
    all_entries = []

    # 60% random Wikipedia, 40% targeted topics
    random_count = int(count * 0.6)
    topic_count = count - random_count

    if verbose:
        print(f"Fetching {random_count} random + {topic_count} topic passages...")

    # Random articles (batches of 20)
    for _ in range(0, random_count, 20):
        batch = fetch_wikipedia_random(min(20, random_count - len(all_entries)))
        all_entries.extend(batch)
        if verbose:
            print(f"  Random: +{len(batch)} passages ({len(all_entries)} total)")
        time.sleep(0.5)  # Rate limit

    # Targeted topics
    topics = random.sample(TOPIC_SEEDS, min(topic_count, len(TOPIC_SEEDS)))
    for topic in topics:
        batch = fetch_wikipedia_topic(topic)
        all_entries.extend(batch)
        if verbose:
            print(f"  Topic '{topic}': +{len(batch)} passages ({len(all_entries)} total)")
        time.sleep(0.5)  # Rate limit

    # If web fetch failed, use local sources
    if len(all_entries) < count // 2:
        if verbose:
            print("  Web fetch insufficient, adding local corpus/book passages...")
        corpus_entries = extract_corpus_passages(count // 2)
        all_entries.extend(corpus_entries)
        if verbose:
            print(f"  Corpus: +{len(corpus_entries)} passages ({len(all_entries)} total)")
        book_entries = extract_book_passages(count // 2)
        all_entries.extend(book_entries)
        if verbose:
            print(f"  Books: +{len(book_entries)} passages ({len(all_entries)} total)")

    return all_entries


def main():
    parser = argparse.ArgumentParser(description="Fetch text for GeneralTrain")
    parser.add_argument("--count", type=int, default=50, help="Passages to fetch")
    parser.add_argument("--status", action="store_true", help="Show cache stats")
    args = parser.parse_args()

    if args.status:
        cache = load_cache()
        if not cache:
            print("Cache is empty.")
            return
        sources = {}
        for e in cache:
            s = e.get("source", "unknown")
            sources[s] = sources.get(s, 0) + 1
        total_tokens = sum(len(e.get("tokens", [])) for e in cache)
        print(f"Cache: {len(cache)} entries, {total_tokens} total tokens")
        print(f"  Max: {MAX_ENTRIES} entries (rolling)")
        for s, c in sorted(sources.items()):
            print(f"  {s}: {c}")
        # Topic diversity
        topics = set(e.get("topic", "") for e in cache)
        print(f"  Unique topics: {len(topics)}")
        return

    cache = load_cache()
    print(f"Current cache: {len(cache)} entries (max {MAX_ENTRIES})")

    new_entries = fetch_batch(args.count)
    if new_entries:
        cache.extend(new_entries)
        save_cache(cache)
        print(f"Added {len(new_entries)} passages. Cache now: {min(len(cache), MAX_ENTRIES)} entries")
    else:
        print("No new passages fetched (network issue?)")


if __name__ == "__main__":
    main()
