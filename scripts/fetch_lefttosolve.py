#!/usr/bin/env python3
"""Fetch structured math statements from lefttosolve.com API.

Paginates through all 62K+ problems, extracts natural language excerpts
and theorem titles, saves to data/lefttosolve_raw.json.

Usage:
    python3 -u scripts/fetch_lefttosolve.py
    python3 -u scripts/fetch_lefttosolve.py --limit 500   # test with fewer
"""

import argparse
import json
import os
import subprocess
import sys
import time

API_BASE = "https://lefttosolve.com/api/problems"
DETAIL_BASE = "https://lefttosolve.com/api/problems"
PAGE_SIZE = 100  # max per request
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "data", "lefttosolve_raw.json")
PAUSE = 1.0  # seconds between requests (be gentle)


def fetch_url(url: str) -> dict:
    """Fetch JSON via curl (avoids Python SSL cert issues)."""
    result = subprocess.run(
        ["curl", "-sS", "--max-time", "30", "-H", "Accept: application/json", url],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"curl failed: {result.stderr}")
    return json.loads(result.stdout)


def fetch_page(offset: int, limit: int = PAGE_SIZE) -> dict:
    url = f"{API_BASE}?limit={limit}&offset={offset}&sort=easiest"
    return fetch_url(url)


def fetch_detail(item_id: str) -> dict:
    """Fetch full problem detail including Lean code."""
    url = f"{DETAIL_BASE}/{item_id}"
    return fetch_url(url)


def main():
    parser = argparse.ArgumentParser(description="Fetch lefttosolve math statements")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max items to fetch (0 = all)")
    parser.add_argument("--detail-sample", type=int, default=200,
                        help="Fetch full detail (incl Lean) for N items with excerpts")
    args = parser.parse_args()

    print(f"Fetching from {API_BASE}...")
    print(f"Output: {OUTPUT_PATH}")

    # First request to get total
    page = fetch_page(0)
    total = page.get("total", 0)
    if args.limit > 0:
        total = min(total, args.limit)
    print(f"Total problems available: {page.get('total', '?')}, fetching: {total}")

    all_items = []
    offset = 0
    skipped_no_text = 0

    while offset < total:
        batch_size = min(PAGE_SIZE, total - offset)
        try:
            page = fetch_page(offset, batch_size)
        except Exception as e:
            print(f"  Error at offset {offset}: {e} — retrying in 5s...")
            time.sleep(5)
            try:
                page = fetch_page(offset, batch_size)
            except Exception as e2:
                print(f"  Retry failed: {e2} — skipping batch")
                offset += batch_size
                continue

        items = page.get("items", [])
        if not items:
            print(f"  No items at offset {offset}, stopping.")
            break

        for item in items:
            title = item.get("title", "").strip()
            excerpt = item.get("excerpt", "").strip()
            fields = item.get("fields", [])
            source = item.get("source", "")
            difficulty = item.get("difficulty", 0)
            kind = item.get("kind", "")
            item_id = item.get("id", "")

            # Keep items that have natural language content
            if not excerpt and not title:
                skipped_no_text += 1
                continue

            all_items.append({
                "id": item_id,
                "title": title,
                "excerpt": excerpt,
                "fields": fields,
                "source": source,
                "difficulty": difficulty,
                "kind": kind,
            })

        offset += len(items)
        pct = offset * 100 / total
        print(f"  {offset}/{total} ({pct:.0f}%) — {len(all_items)} with text, {skipped_no_text} skipped",
              flush=True)
        time.sleep(PAUSE)

    # Fetch full detail (including Lean statement) for a sample of items with excerpts
    detail_candidates = [i for i in all_items if i["excerpt"]]
    n_detail = min(args.detail_sample, len(detail_candidates))
    if n_detail > 0:
        import random
        random.shuffle(detail_candidates)
        detail_candidates = detail_candidates[:n_detail]
        print(f"\nFetching full detail for {n_detail} items (Lean code + statements)...")
        detail_map = {}
        for idx, item in enumerate(detail_candidates):
            try:
                detail = fetch_detail(item["id"])
                detail_map[item["id"]] = {
                    "statement": detail.get("statement", ""),
                    "lean": detail.get("lean", ""),
                    "ref": detail.get("ref", ""),
                    "category": detail.get("category", ""),
                }
                if (idx + 1) % 20 == 0:
                    print(f"  Detail {idx+1}/{n_detail}", flush=True)
                time.sleep(0.5)
            except Exception as e:
                print(f"  Detail error for {item['id']}: {e}")
                continue
        # Merge detail into items
        for item in all_items:
            if item["id"] in detail_map:
                item.update(detail_map[item["id"]])
        print(f"  Got detail for {len(detail_map)} items")

    # Save
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output = {
        "source": "lefttosolve.com",
        "api": API_BASE,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_fetched": len(all_items),
        "skipped_no_text": skipped_no_text,
        "items": all_items,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nDone. Saved {len(all_items)} items to {OUTPUT_PATH}")
    print(f"Skipped {skipped_no_text} items with no text content")

    # Quick stats
    fields_count = {}
    sources_count = {}
    with_excerpt = sum(1 for i in all_items if i["excerpt"])
    with_lean = sum(1 for i in all_items if i.get("lean"))
    for item in all_items:
        for field in item["fields"]:
            fields_count[field] = fields_count.get(field, 0) + 1
        s = item["source"]
        sources_count[s] = sources_count.get(s, 0) + 1

    print(f"\nItems with excerpts: {with_excerpt}")
    print(f"Items with Lean code: {with_lean}")
    print(f"\nBy field:")
    for f, c in sorted(fields_count.items(), key=lambda x: -x[1]):
        print(f"  {f}: {c}")
    print(f"\nBy source:")
    for s, c in sorted(sources_count.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
