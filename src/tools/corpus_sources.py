"""Use the existing question database as the backing store for corpus excerpts."""
from pathlib import Path
import json

DATA = Path(__file__).resolve().parents[2] / "data"


def passages():
    from src.utils.run_io import read_json_retry
    return read_json_retry(DATA / "gentrain_db.json")["passages"]


def sequences(corpus):
    if not corpus.get("inventory_only"):
        return corpus["sequences"]
    return [list(row["tokens"]) for row in passages() if row.get("tokens")]


def excerpt_books():
    catalog = DATA / "text_corpus" / "inventory.json"
    if not catalog.exists():
        return []
    books = {b["title"].casefold(): dict(b, chapters=[])
             for b in json.loads(catalog.read_text())["books"]}
    for row in passages():
        book = books.get(row.get("topic", "").casefold())
        if book and row.get("source") == "book" and row.get("tokens"):
            n = len(book["chapters"]) + 1
            book["chapters"].append(dict(number=n, title=f"Excerpt {n}", tokens=list(row["tokens"])))
    return [b for b in books.values() if b["chapters"]]
