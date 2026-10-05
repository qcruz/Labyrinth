"""
Wikipedia Crawler — Fetches article text and tokenizes for WM pre-teaching.

Uses the Wikipedia API to get plaintext article content, then splits into
overlapping token sequences suitable for observe_sequence().

Usage:
    from src.data_generators.wiki_crawler import fetch_and_tokenize, SEED_ARTICLES

    sequences = fetch_and_tokenize(SEED_ARTICLES[:10])
    wm.pre_teach(sequences)

    # Or continuous feeding:
    for batch in crawl_continuous(batch_size=5):
        wm.pre_teach(batch)
"""

import json
import re
import ssl
import time
import urllib.request
import urllib.parse
from typing import Iterator

# Build an SSL context that doesn't verify certs (for environments
# where the system cert store isn't configured for Python)
_ssl_ctx = ssl.create_default_context()
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE


API_URL = "https://en.wikipedia.org/w/api.php"

# Seed articles spanning multiple domains for diverse WM training
SEED_ARTICLES = [
    # Science
    "Photosynthesis", "DNA", "Gravity", "Evolution", "Atom",
    "Speed_of_light", "Periodic_table", "Cell_(biology)", "Thermodynamics",
    "Quantum_mechanics",
    # Geography
    "Pacific_Ocean", "Amazon_rainforest", "Sahara", "Mount_Everest",
    "Great_Barrier_Reef", "Nile", "Antarctica", "Mediterranean_Sea",
    # History
    "Ancient_Egypt", "Roman_Empire", "World_War_II", "Renaissance",
    "Industrial_Revolution", "French_Revolution", "Cold_War",
    # Mathematics
    "Prime_number", "Pythagorean_theorem", "Pi", "Fibonacci_number",
    "Algebra", "Calculus", "Geometry", "Probability",
    # Technology
    "Computer", "Internet", "Artificial_intelligence", "Electricity",
    "Telescope", "Steam_engine",
    # Biology
    "Human_brain", "Ecosystem", "Bacteria", "Virus",
    "Mammal", "Reptile", "Insect",
    # Arts & Culture
    "Music", "Literature", "Architecture", "Philosophy",
]


def fetch_article(title: str, max_chars: int = 10000) -> str | None:
    """
    Fetch plaintext content of a Wikipedia article.

    Args:
        title: Article title (use underscores for spaces)
        max_chars: Maximum characters to retrieve

    Returns:
        Plaintext article content, or None if fetch failed.
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": "true",
        "exlimit": "1",
        "exchars": str(max_chars),
        "format": "json",
    }

    url = f"{API_URL}?{urllib.parse.urlencode(params)}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthWM/1.0"})
        with urllib.request.urlopen(req, timeout=10, context=_ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                return None
            return page.get("extract", "")

    except Exception:
        return None


def tokenize_text(text: str, window_size: int = 6, stride: int = 3) -> list[list[str]]:
    """
    Convert plaintext into overlapping token sequences for WM training.

    Tokenization:
    - Lowercase
    - Split on whitespace and punctuation
    - Remove very short tokens (single chars except common ones)
    - Sliding window with overlap for context continuity

    Args:
        text: Raw plaintext
        window_size: Tokens per sequence
        stride: Step between windows (< window_size = overlap)

    Returns:
        List of token sequences ready for wm.pre_teach()
    """
    # Clean and normalize
    text = text.lower()

    # Replace common punctuation with space (preserving sentence structure info)
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)

    # Split into tokens
    raw_tokens = text.split()

    # Filter tokens
    keep_short = {"a", "i", ".", "is", "in", "on", "of", "to", "or", "an",
                  "no", "so", "do", "if", "as", "at", "by", "up", "it", "he",
                  "we", "be", "my"}
    tokens = []
    for t in raw_tokens:
        # Remove non-alphanumeric (except period)
        t = re.sub(r'[^a-z0-9.]', '', t)
        if not t:
            continue
        if len(t) == 1 and t not in keep_short:
            continue
        tokens.append(t)

    # Sliding window sequences
    sequences = []
    for i in range(0, max(1, len(tokens) - window_size + 1), stride):
        window = tokens[i:i + window_size]
        if len(window) >= 3:  # minimum useful sequence length
            sequences.append(window)

    return sequences


def fetch_and_tokenize(titles: list[str], window_size: int = 6,
                       stride: int = 3, max_chars: int = 10000,
                       verbose: bool = False,
                       delay: float = 0.1) -> list[list[str]]:
    """
    Fetch multiple Wikipedia articles and tokenize them all.

    Args:
        titles: List of article titles
        window_size: Tokens per sequence
        stride: Step between windows
        max_chars: Max chars per article
        verbose: Print progress
        delay: Seconds between API requests (be nice to Wikipedia)

    Returns:
        Combined list of token sequences from all articles.
    """
    all_sequences = []

    for i, title in enumerate(titles):
        text = fetch_article(title, max_chars=max_chars)
        if text:
            seqs = tokenize_text(text, window_size=window_size, stride=stride)
            all_sequences.extend(seqs)
            if verbose:
                print(f"  [{i+1}/{len(titles)}] {title}: {len(seqs)} sequences")
        else:
            if verbose:
                print(f"  [{i+1}/{len(titles)}] {title}: FAILED")

        if delay > 0 and i < len(titles) - 1:
            time.sleep(delay)

    return all_sequences


def crawl_continuous(batch_size: int = 5, window_size: int = 6,
                     stride: int = 3, max_chars: int = 10000,
                     delay: float = 0.5) -> Iterator[list[list[str]]]:
    """
    Continuous crawler that yields batches of sequences from Wikipedia.

    Starts with seed articles, then follows links to discover new articles.
    Each yield is a batch of sequences ready for wm.pre_teach().
    """
    # Start with seed articles
    pending = list(SEED_ARTICLES)
    visited = set()

    while pending:
        batch_titles = []
        while pending and len(batch_titles) < batch_size:
            title = pending.pop(0)
            if title not in visited:
                visited.add(title)
                batch_titles.append(title)

        if not batch_titles:
            break

        sequences = fetch_and_tokenize(
            batch_titles,
            window_size=window_size,
            stride=stride,
            max_chars=max_chars,
            delay=delay,
        )

        if sequences:
            yield sequences

        # Discover new articles from the ones we just fetched
        for title in batch_titles:
            links = _get_article_links(title, limit=5)
            for link in links:
                if link not in visited:
                    pending.append(link)

            if delay > 0:
                time.sleep(delay)


def _get_article_links(title: str, limit: int = 5) -> list[str]:
    """Get links from an article to discover new articles to crawl."""
    params = {
        "action": "query",
        "titles": title,
        "prop": "links",
        "pllimit": str(limit),
        "plnamespace": "0",  # main namespace only
        "format": "json",
    }

    url = f"{API_URL}?{urllib.parse.urlencode(params)}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabyrinthWM/1.0"})
        with urllib.request.urlopen(req, timeout=10, context=_ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        pages = data.get("query", {}).get("pages", {})
        links = []
        for page in pages.values():
            for link in page.get("links", []):
                link_title = link.get("title", "").replace(" ", "_")
                if link_title and not link_title.startswith("Wikipedia:"):
                    links.append(link_title)
        return links

    except Exception:
        return []
