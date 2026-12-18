"""Rebuild the TextProd image pilot and isolated benchmark from local MNIST IDX files."""
import gzip
import hashlib
import json
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tools.image_gen import encode
from src.utils.run_io import atomic_output

# Five-bit scan lines, top first. All translations stay inside the frame.
PATTERNS = {
    "orientation": {"horizontal":[31], "vertical":[1]*5},
    "shape": {"square":[31,17,17,17,31], "diamond":[4,10,17,10,4],
              "plus":[4,4,31,4,4], "triangle":[4,10,10,17,31]},
    "arrow": {"up":[4,14,21,4,4], "down":[4,4,21,14,4],
              "left":[4,8,31,8,4], "right":[4,2,31,2,4]},
    "letter": {"A":[14,17,31,17,17], "E":[31,16,30,16,31],
               "H":[17,17,31,17,17], "K":[17,18,28,18,17],
               "L":[16,16,16,16,31], "T":[31,4,4,4,4],
               "U":[17,17,17,17,14], "X":[17,10,4,10,17]}
}
TASKS = [*PATTERNS, "digit"]
PROMPTS = ["Line orientation", "Shape", "Arrow direction", "Capital letter", "Handwritten digit"]


def connected(rows):
    ink = {(x,y) for y,row in enumerate(rows) for x in range(8) if row & (1 << x)}
    if not 6 <= len(ink) <= 38:
        return False
    stack = [ink.pop()]
    while stack:
        x,y = stack.pop()
        nearby = {p for p in ink if abs(x-p[0]) <= 1 and abs(y-p[1]) <= 1}
        ink -= nearby
        stack.extend(nearby)
    return not ink


def digits(folder, split):
    with gzip.open(folder / f"{split}_images.gz") as f:
        magic, n, h, w = struct.unpack(">IIII", f.read(16))
        pixels = f.read()
    with gzip.open(folder / f"{split}_labels.gz") as f:
        header = struct.unpack(">II", f.read(8))
        labels = f.read()
    if ((magic,h,w) != (2051,28,28) or header != (2049,n)
            or len(pixels) != n*784 or len(labels) != n or max(labels)>9):
        raise ValueError("Invalid MNIST image/label pair")
    indices = list(range(n))
    random.Random(91).shuffle(indices)
    for i in indices:
        original = Image.frombytes("L", (28,28), pixels[784*i:784*(i+1)])
        # Preserve thin strokes on the small grid before the standard one-bit conversion.
        ink = original.point(lambda x: 255 if x >= 48 else 0).getbbox()
        if not ink:
            continue
        crop = original.crop(ink)
        small = ImageOps.pad(crop, (8,8), method=Image.Resampling.BOX).point(lambda x: 255 if x >= 110 else 0)
        rows = encode(small)
        if connected(rows):
            yield str(labels[i]), rows, i


def build(folder):
    rng = random.Random(91)
    panels = {"train": [], "test": []}
    seen = set()

    def add(split, task, answer, rows, index=None):
        if rows in seen:
            return False
        seen.add(rows)
        level = TASKS.index(task)+1
        uid = hashlib.sha256(rows).hexdigest()[:16]
        q = dict(id="vision_v1_"+uid, source="mnist_"+split if index is not None else "bitmap_v1",
                 image=list(rows), q_type="image_"+task, image_level=level,
                 context_tokens=(PROMPTS[level-1]+" =").split(), answer=answer,
                 difficulty_tier=level, attempts=0, correct_count=0, retired=False, distractors=[])
        if index is not None:
            q["mnist_index"] = index
        panels[split].append(q)
        return True

    for task, patterns in PATTERNS.items():
        for answer, glyph in patterns.items():
            offsets = [(x,y) for x in range(9-max(glyph).bit_length()) for y in range(9-len(glyph))]
            rng.shuffle(offsets)
            for split in panels:
                for _ in range(5):
                    x,y = offsets.pop()
                    rows = (bytes(y)+bytes(b << x for b in glyph)).ljust(8,b'\0')
                    if not add(split,task,answer,rows):
                        raise ValueError("Duplicate glyph")
    for split, questions in panels.items():
        counts = Counter()
        for digit, rows, index in digits(folder,split):
            if counts[digit]<5 and add(split,"digit",digit,rows,index):
                counts[digit] += 1
            if sum(counts.values()) == 50:
                break
        if len(questions)!=140:
            raise ValueError("Incomplete classification panel")
        rng.shuffle(questions)
    return panels


if __name__ == "__main__":
    panels = build(ROOT/"data/mnist")
    for split,path in [("test","benchmarks/image_v1.json"),("train","vision/pilot.json")]:
        with atomic_output(ROOT/"data"/path) as stream:
            json.dump(dict(split=split, questions=panels[split]),stream,indent=2)
        print(path,len(panels[split]))
