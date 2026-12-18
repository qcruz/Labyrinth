"""Append a reproducible pack directly to TextProd between training blocks.

Run python3 -m scripts.add_advanced_math --seed 101 from the repository root.
"""
import argparse
import fcntl
import json
from pathlib import Path

from scripts.db_checkpoint import atomic_write, parse, snapshot
from src.data_generators.advanced_math import generate_advanced
from src.data_generators.textprod_db import DB_PATH



def append_pack(path, seed, generator=generate_advanced):
    # Wait for the running trainer to flush its in-memory DB before reading it.
    additions_bank = generator(seed=seed)
    lock_path = path.parent.parent / "checkpoints" / ".trainer.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = path.read_bytes()
        db = parse(raw)
        if db.get("version") != 2:
            raise ValueError("Unrecognized TextProd format")
        questions = db["questions"]
        seen = {tuple(q["context_tokens"]) for q in questions}
        additions = [q for q in additions_bank
                     if tuple(q["context_tokens"]) not in seen]
        if not additions:
            return 0
        questions.extend(additions)
        payload = json.dumps(db).encode()
        archive = snapshot("textprod", raw, "before_advanced")
        if path.read_bytes() != raw:
            raise RuntimeError("TextProd changed during generation. Retry against the latest file.")
        atomic_write(path, payload)
        if path.read_bytes() != payload:
            raise IOError("TextProd verification failed")
        print(f"Previous TextProd saved as {archive}")
        return len(additions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=101, type=int)
    parser.add_argument("--multiword", action="store_true", help="Add the multi-word pack instead")
    args = parser.parse_args()
    from src.data_generators.multiword import generate_multiword
    generator = generate_multiword if args.multiword else generate_advanced
    print(f"Added {append_pack(Path(DB_PATH), args.seed, generator)} questions")
