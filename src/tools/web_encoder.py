"""Bounded HTML source snapshots. No rendering, scripts or network in the learner."""
import hashlib
import json
import re
from pathlib import Path
from src.utils.run_io import atomic_output

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 4096
WINDOW = 32
SLOTS = 3


def encode(source):
    if isinstance(source, str):
        source = source.encode('utf-8')
    if not isinstance(source, bytes) or not source:
        raise ValueError("Expected nonempty HTML source")
    return source[:LIMIT]


def capture(slot, source, root=ROOT):
    if slot not in range(SLOTS):
        raise ValueError("Select a web slot from 0 to 2")
    with atomic_output(root / 'data/web' / f'page{slot}.html', 'wb') as stream:
        stream.write(encode(source))


def collection(root=ROOT, *, archive=None):
    """Yield local page bytes and host-only provenance. Never mix collections."""
    from src.utils.run_io import read_json_retry
    config = root / "dashboard/config.json"
    try:
        feeds = read_json_retry(config).get("wm_feed_sources", {}) if config.exists() else {}
    except (OSError, ValueError):
        return
    if archive is None:
        archive = feeds.get("web_archive", False)
    if archive:
        folder = root / "data/web/archive_v1"
        try:
            records = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
            for record in records[:8]:
                if not re.fullmatch("[a-z-]+", record["id"]):
                    continue
                with (folder / (record["id"] + ".bin")).open("rb") as f:
                    raw = f.read(LIMIT + 1)
                if (0 < len(raw) <= LIMIT and
                        hashlib.sha256(raw).hexdigest() == record["sha256"]):
                    yield raw, record["title"], record["url"]
                else:
                    print("Web excerpt failed verification", record["id"], flush=True)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"Web archive unavailable ({exc})", flush=True)
        return

    for slot in range(SLOTS):
        path = root / 'data/web' / f'page{slot}.html'
        try:
            with path.open('rb') as stream:
                yield encode(stream.read(LIMIT)), f"Local page {slot}", ""
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            print(f"Skipping web slot {slot} ({exc})",flush=True)


def pages(root=ROOT):
    for raw, _, _ in collection(root):
        yield raw


def seed(wm, root=ROOT):
    from src.utils.run_io import read_json_retry
    config = root/'dashboard/config.json'
    if not wm.byte_shutter or not config.is_file():
        return 0
    if not read_json_retry(config).get("wm_feed_sources",{}).get("web_pages",False):
        return 0
    count = 0
    for source in pages(root):
        wm.byte_shutter.learn(wm,source)
        count += len(source)
    return count
