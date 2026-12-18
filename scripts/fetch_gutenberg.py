"""
Fetch Project Gutenberg books and store as chapter-segmented JSON.

Each book stored as:
{
  "id": 1342,
  "title": "Pride and Prejudice",
  "author": "Jane Austen",
  "year": 1813,
  "genre": "romance",
  "chapters": [
    {"number": 1, "title": "Chapter 1", "tokens": ["it", "is", "a", "truth", ...]},
    ...
  ],
  "total_tokens": 123456
}

Usage:
    python3 scripts/fetch_gutenberg.py
    python3 scripts/fetch_gutenberg.py --list    # show available books
    python3 scripts/fetch_gutenberg.py --id 1342 # fetch specific book
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "book_library")

# Curated fiction list — diverse eras, styles, genres
# (gutenberg_id, title, author, year, genre)
BOOK_CATALOG = [
    # Classic/Literary
    (1342, "Pride and Prejudice", "Jane Austen", 1813, "classic"),
    (11, "Alice's Adventures in Wonderland", "Lewis Carroll", 1865, "fantasy"),
    (1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle", 1892, "mystery"),
    (84, "Frankenstein", "Mary Shelley", 1818, "gothic"),
    (1232, "The Prince", "Niccolo Machiavelli", 1532, "philosophy"),
    (174, "The Picture of Dorian Gray", "Oscar Wilde", 1890, "gothic"),
    (2701, "Moby Dick", "Herman Melville", 1851, "adventure"),
    (1400, "Great Expectations", "Charles Dickens", 1861, "classic"),
    (98, "A Tale of Two Cities", "Charles Dickens", 1859, "historical"),
    (1952, "The Yellow Wallpaper", "Charlotte Perkins Gilman", 1892, "psychological"),
    # Adventure/Action
    (120, "Treasure Island", "Robert Louis Stevenson", 1883, "adventure"),
    (35, "The Time Machine", "H.G. Wells", 1895, "sci-fi"),
    (36, "The War of the Worlds", "H.G. Wells", 1898, "sci-fi"),
    (345, "Dracula", "Bram Stoker", 1897, "gothic"),
    (1184, "The Count of Monte Cristo", "Alexandre Dumas", 1844, "adventure"),
    # Fable/Myth/Short
    (17208, "A Christmas Carol", "Charles Dickens", 1843, "fable"),
    (244, "A Study in Scarlet", "Arthur Conan Doyle", 1887, "mystery"),
    (2852, "The Hound of the Baskervilles", "Arthur Conan Doyle", 1902, "mystery"),
    (74, "The Adventures of Tom Sawyer", "Mark Twain", 1876, "humor"),
    (76, "Adventures of Huckleberry Finn", "Mark Twain", 1884, "humor"),
    # Diverse voices
    (514, "Little Women", "Louisa May Alcott", 1868, "classic"),
    (768, "Wuthering Heights", "Emily Bronte", 1847, "romance"),
    (1260, "Jane Eyre", "Charlotte Bronte", 1847, "romance"),
    (158, "Emma", "Jane Austen", 1815, "classic"),
    (55, "The Wonderful Wizard of Oz", "L. Frank Baum", 1900, "fantasy"),
    # Poetry
    (1322, "Leaves of Grass", "Walt Whitman", 1855, "poetry"),
    (1321, "Paradise Lost", "John Milton", 1667, "poetry"),
    (100, "The Complete Works of Shakespeare", "William Shakespeare", 1623, "poetry"),
    (10607, "The Waste Land and Other Poems", "T.S. Eliot", 1922, "poetry"),
    (1058, "The Rime of the Ancient Mariner", "Samuel Taylor Coleridge", 1798, "poetry"),
    (4800, "The Collected Poems of W.B. Yeats", "W.B. Yeats", 1933, "poetry"),
    (1934, "Songs of Innocence and Experience", "William Blake", 1789, "poetry"),
    (1112, "The Sonnets", "William Shakespeare", 1609, "poetry"),
    (22120, "Poems by Emily Dickinson", "Emily Dickinson", 1890, "poetry"),
    (564, "The Raven and Other Poems", "Edgar Allan Poe", 1845, "poetry"),
]


def fetch_book_text(gutenberg_id: int) -> str | None:
    """Fetch plain text from Project Gutenberg mirrors using curl."""
    urls = [
        f"https://www.gutenberg.org/cache/epub/{gutenberg_id}/pg{gutenberg_id}.txt",
        f"https://www.gutenberg.org/files/{gutenberg_id}/{gutenberg_id}-0.txt",
    ]
    for url in urls:
        try:
            result = subprocess.run(
                ["curl", "-sL", "--max-time", "30", "-H", "User-Agent: Labyrinth/1.0", url],
                capture_output=True, text=True, timeout=35,
            )
            if result.returncode == 0 and len(result.stdout) > 1000:
                return result.stdout
        except subprocess.TimeoutExpired:
            continue
    return None


def strip_gutenberg_header_footer(text: str) -> str:
    """Remove Project Gutenberg header and footer boilerplate."""
    # Find start of actual text
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG",
        "*** START OF THIS PROJECT GUTENBERG",
        "***START OF THE PROJECT GUTENBERG",
    ]
    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            # Skip past the marker line
            nl = text.find("\n", idx)
            if nl != -1:
                text = text[nl + 1:]
            break

    # Find end of actual text
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG",
        "*** END OF THIS PROJECT GUTENBERG",
        "***END OF THE PROJECT GUTENBERG",
        "End of the Project Gutenberg",
        "End of Project Gutenberg",
    ]
    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
            break

    return text.strip()


def segment_chapters(text: str) -> list[dict]:
    """Split text into chapters. Returns list of {number, title, tokens}."""
    # Common chapter heading patterns
    chapter_pattern = re.compile(
        r'^(?:CHAPTER|Chapter|BOOK|Book|PART|Part|ACT|Act)\s+'
        r'(?:[IVXLCDM]+|[0-9]+|[A-Z][a-z]+)\.?\s*[—–\-:]?\s*(.*)$',
        re.MULTILINE
    )

    matches = list(chapter_pattern.finditer(text))

    if len(matches) < 2:
        # No chapter structure found — split into ~2000 token chunks
        tokens = tokenize(text)
        chunks = []
        chunk_size = 2000
        for i in range(0, len(tokens), chunk_size):
            chunk = tokens[i:i + chunk_size]
            if chunk:
                chunks.append({
                    "number": len(chunks) + 1,
                    "title": f"Section {len(chunks) + 1}",
                    "tokens": chunk,
                })
        return chunks

    chapters = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chapter_text = text[start:end].strip()
        tokens = tokenize(chapter_text)

        if len(tokens) < 20:
            continue

        title_suffix = match.group(1).strip() if match.group(1) else ""
        chapter_title = match.group(0).strip()
        if len(chapter_title) > 80:
            chapter_title = chapter_title[:80]

        chapters.append({
            "number": len(chapters) + 1,
            "title": chapter_title,
            "tokens": tokens,
        })

    return chapters


def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenization, lowercased."""
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Split on spaces, keep punctuation as separate tokens
    tokens = []
    for word in text.lower().split():
        # Strip leading/trailing punctuation into separate tokens
        while word and word[0] in '([{"\'':
            tokens.append(word[0])
            word = word[1:]
        trail = []
        while word and word[-1] in '.!?,;:)]\'"—–-':
            trail.append(word[-1])
            word = word[:-1]
        if word:
            tokens.append(word)
        tokens.extend(reversed(trail))
    return [t for t in tokens if t]


def process_book(entry: tuple) -> dict | None:
    """Fetch and process a single book."""
    gid, title, author, year, genre = entry

    out_path = os.path.join(LIBRARY_DIR, f"{gid}.json")
    if os.path.exists(out_path):
        print(f"  Already exists: {title}", flush=True)
        with open(out_path) as f:
            return json.load(f)

    print(f"  Fetching: {title} (ID {gid})...", end="", flush=True)
    raw = fetch_book_text(gid)
    if not raw:
        print(" FAILED", flush=True)
        return None

    clean = strip_gutenberg_header_footer(raw)
    chapters = segment_chapters(clean)
    total_tokens = sum(len(c["tokens"]) for c in chapters)

    book = {
        "id": gid,
        "title": title,
        "author": author,
        "year": year,
        "genre": genre,
        "chapters": chapters,
        "total_tokens": total_tokens,
    }

    os.makedirs(LIBRARY_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(book, f)

    print(f" {len(chapters)} chapters, {total_tokens} tokens", flush=True)
    return book


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="List available books")
    parser.add_argument("--id", type=int, help="Fetch specific book by Gutenberg ID")
    parser.add_argument("--all", action="store_true", help="Fetch all books in catalog")
    args = parser.parse_args()

    if args.list:
        print(f"{'ID':>6}  {'Year':>4}  {'Genre':<12} {'Author':<25} {'Title'}")
        print(f"{'─' * 90}")
        for gid, title, author, year, genre in BOOK_CATALOG:
            exists = os.path.exists(os.path.join(LIBRARY_DIR, f"{gid}.json"))
            marker = " *" if exists else ""
            print(f"{gid:>6}  {year:>4}  {genre:<12} {author:<25} {title}{marker}")
        print(f"\n* = already downloaded")
        return

    if args.id:
        entry = next((e for e in BOOK_CATALOG if e[0] == args.id), None)
        if not entry:
            print(f"Book ID {args.id} not in catalog. Use --list to see available.")
            sys.exit(1)
        book = process_book(entry)
        if book:
            print(f"\nSaved: {book['title']} — {book['total_tokens']} tokens, "
                  f"{len(book['chapters'])} chapters")
        return

    # Default: fetch all
    print(f"Fetching {len(BOOK_CATALOG)} books from Project Gutenberg...\n", flush=True)
    total_tokens = 0
    total_chapters = 0
    fetched = 0

    for entry in BOOK_CATALOG:
        book = process_book(entry)
        if book:
            total_tokens += book["total_tokens"]
            total_chapters += len(book["chapters"])
            fetched += 1
        time.sleep(1)  # Be polite to Gutenberg servers

    print(f"\nDone: {fetched}/{len(BOOK_CATALOG)} books, "
          f"{total_chapters} chapters, {total_tokens:,} tokens")


if __name__ == "__main__":
    main()
