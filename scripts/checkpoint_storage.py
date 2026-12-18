"""Compact local dashboard copies. Leave archived state and cloud placeholders alone."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import stat
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "checkpoints"
NAME = re.compile(r"saved_ep\d+_(\d{8}_\d{6}_\d{6})\.pt")


def dashboard_link(entry, model):
    """Publish a relative reference so a moved project remains restorable."""
    entry.symlink_to(os.path.relpath(model, entry.parent))


def compact(folder=ROOT, *, apply=False):
    folder = Path(folder)
    saved = 0
    for entry in folder.glob("saved_ep*.pt"):
        match = NAME.fullmatch(entry.name)
        if not match or entry.is_symlink():
            continue
        model = folder / "archives" / match[1] / "checkpoints" / "incremental_v44_rewhead.pt"
        try:
            if any(d.is_symlink() for d in (model, model.parent, model.parent.parent, folder/"archives")):
                continue
            pair = (entry, model)
            before = [p.stat() for p in pair]
            if any(not stat.S_ISREG(s.st_mode) or not s.st_blocks or
                   getattr(s, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0)
                   for s in before):
                continue
            if before[0].st_nlink != 1 or not filecmp.cmp(entry, model, shallow=False):
                continue
            if apply:
                with tempfile.TemporaryDirectory(dir=folder) as stage:
                    ref = Path(stage)/"reference"
                    # The relative target must be correct at its final location.
                    ref.symlink_to(os.path.relpath(model, folder))
                    if any((s.st_ino, s.st_size, s.st_mtime_ns) !=
                           (old.st_ino, old.st_size, old.st_mtime_ns)
                           for s,old in zip((p.stat() for p in pair), before)):
                        continue
                    os.replace(ref, entry)
            saved += before[0].st_blocks * 512
            print("Linked" if apply else "Duplicate", entry.name, flush=True)
        except OSError as exc:
            print("Storage review skipped",entry.name,exc,flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply",action="store_true")
    args = parser.parse_args()
    print("Duplicate bytes", compact(apply=args.apply))
