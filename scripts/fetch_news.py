"""
Fetch news and world info, write to data/news_bulletin.json.

Sources: Wikipedia "Current events" portal, public RSS feeds.
Run periodically (cron, manual, or before sandbox sessions) to
keep the agent's home page fresh with real-world information.

Usage:
    python scripts/fetch_news.py
"""

import json
import os
import re
import ssl
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime

# macOS often lacks certs for urllib — use unverified context as fallback
_ssl_ctx = ssl._create_unverified_context()

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT = os.path.join(DATA_DIR, "news_bulletin.json")

# Public RSS feeds (no auth required)
FEEDS = [
    ("world", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
]

# Wikipedia featured article (changes daily)
WIKI_FA = "https://en.wikipedia.org/w/api.php?action=featuredfeed&feed=featured&feedformat=atom"


def fetch_feed(url: str, timeout: int = 10) -> list[str]:
    """Fetch RSS feed, return list of title strings."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Labyrinth/1.0"})
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx) as resp:
            data = resp.read()
        root = ET.fromstring(data)
        # RSS 2.0
        titles = []
        for item in root.iter("item"):
            title = item.find("title")
            if title is not None and title.text:
                titles.append(title.text.strip())
        return titles[:5]
    except Exception as e:
        print(f"  Feed {url}: {e}")
        return []


def title_to_tokens(title: str) -> list[str]:
    """Convert a headline string to clean tokens."""
    # Remove special chars, keep alphanumeric and basic punctuation
    cleaned = re.sub(r"[^\w\s\-']", "", title)
    return cleaned.split()


def fetch_wikipedia_snippet(timeout: int = 10) -> dict | None:
    """Fetch a snippet from Wikipedia's main page."""
    url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
           "&exintro&explaintext&titles=Main_Page&format=json")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Labyrinth/1.0"})
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx) as resp:
            data = json.loads(resp.read())
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if extract:
                tokens = extract.split()[:20]
                return {"topic": "encyclopedia", "tokens": tokens}
    except Exception as e:
        print(f"  Wikipedia: {e}")
    return None


def build_bulletin() -> list[dict]:
    """Build a news bulletin from all sources."""
    bulletin = []

    # Date marker
    now = datetime.now()
    bulletin.append({
        "topic": "date",
        "tokens": ["Today", "is", now.strftime("%A"),
                    now.strftime("%B"), str(now.day), str(now.year)],
    })

    # RSS feeds
    for topic, url in FEEDS:
        print(f"Fetching {topic}...")
        titles = fetch_feed(url)
        for title in titles[:2]:  # 2 headlines per feed
            tokens = title_to_tokens(title)
            if len(tokens) >= 3:
                bulletin.append({"topic": topic, "tokens": tokens})

    # Wikipedia
    print("Fetching Wikipedia...")
    wiki = fetch_wikipedia_snippet()
    if wiki:
        bulletin.append(wiki)

    if len(bulletin) < 3:
        print("Warning: few items fetched, keeping existing bulletin")
        return []

    return bulletin


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    bulletin = build_bulletin()
    if not bulletin:
        print("No new items. Keeping existing bulletin.")
        return

    with open(OUTPUT, "w") as f:
        json.dump(bulletin, f, indent=2)
    print(f"Wrote {len(bulletin)} items to {OUTPUT}")


if __name__ == "__main__":
    main()
