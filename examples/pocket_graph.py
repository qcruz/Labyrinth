"""One offline graph. Python 3.10+. Run: python3 pocket_graph.py ./pages"""
import argparse
import math
import random
import tempfile
from collections import Counter
from pathlib import Path

# Bytes are integers. Control names are distinct symbols in the same stream.
CONTROLS = ("search", "fetch", "read", "copy", "clear", "create")
SUFFIXES = {".txt", ".md", ".html", ".htm", ".wiki"}
CHUNK, FANOUT, MAX_NOTES = 128, 24, 8


class Graph:
    def __init__(self, width, limit, explore, rng):
        self.width, self.limit, self.explore, self.rng = width, limit, explore, rng
        self.tail, self.rows = (), {}
        self.seen, self.last = Counter(), {}
        self.tick = self.hits = self.trials = 0

    def contexts(self):
        for size in range(1, len(self.tail) + 1):
            yield self.tail[-size:]

    def scores(self):
        # Each suffix casts one reliability-weighted distribution of votes.
        votes, mass, pressure = Counter(), 1., 0.
        for key in self.contexts():
            if key not in self.rows:
                continue
            edges, credit = self.rows[key]
            total = sum(edges.values())
            weight = total / (total + 4) * (1 + credit / (1 + total))
            mass += weight
            for symbol, count in edges.items():
                votes[symbol] += weight * count / total
            best = max(edges, key=edges.get)
            pressure = max(pressure, total / (total + 4) * edges[best] / total
                           * (1 - self.novelty(best)))
        return {s: v / mass for s, v in votes.items()}, pressure

    def novelty(self, symbol):
        return 1 / math.sqrt(1 + self.seen[symbol])

    def observe(self, symbol, external=False):
        # Predict before learning. Only observations can pay discovery credit.
        if external:
            p, _ = self.scores()
            candidates = (s for s in p if isinstance(s, int))
            self.hits += max(candidates, key=p.get, default=None) == symbol
            self.trials += 1
        for key in self.contexts():
            edges, credit = self.rows.setdefault(key, [Counter(), 0.])
            if external and edges[symbol]:
                self.rows[key][1] = credit + (1 - p[symbol] + self.novelty(symbol)) / 2
            edges[symbol] += 1
            if len(edges) > FANOUT:
                del edges[min(edges, key=edges.get)]
        self.tick += 1
        self.seen[symbol] += 1
        self.last[symbol] = self.tick
        self.tail = (*self.tail, symbol)[-self.width:]
        if len(self.rows) > self.limit:
            def usefulness(key):
                edges, credit = self.rows[key]
                return (credit + max(edges.values())) / (4 + sum(edges.values()))
            for key in sorted(self.rows, key=usefulness)[:self.limit // 5]:
                del self.rows[key]

    def choose(self, controls):
        p, pressure = self.scores()
        r = self.explore

        def score(s):
            support = p.get(s, 0.)
            age = self.tick - self.last.get(s, -1000)
            return ((1 - r) * support + r * math.sqrt(support) * self.novelty(s)
                    ) * (1 - .5 * 2 ** (-age / 8))

        # A byte win waits. Random impulses let unseen controls enter the graph.
        scores = {s: score(s) for s in p if isinstance(s, int)}
        scores.update((s, score(s)) for s in controls)
        if self.rng.random() < r * (.25 + .75 * pressure):
            scores[self.rng.choice(controls)] += self.rng.random() * (1 + pressure)
        winner = max(scores, key=scores.get)
        return winner if winner in controls and scores[winner] > 0 else None


def run(args):
    rng = random.Random(args.seed)
    g = Graph(args.width, args.nodes, args.explore, rng)
    # Environment state. The model sees names and pages only as incoming bytes.
    files = sorted(p for p in args.folder.iterdir() if not p.name.startswith(".")
                   and p.suffix.lower() in SUFFIXES and not p.is_symlink() and p.is_file())
    if not files:
        raise SystemExit("Add .txt, .md, .wiki or HTML files to the selected folder.")
    matches, page, offset = files, None, 0
    buffer, visited, notes, output = bytearray(), Counter(), 0, None
    for step in range(1, args.steps + 1):
        choices = ["search", "fetch"]
        if page:
            choices.append("read")
        if any(isinstance(s, int) for s in g.tail) and len(buffer) < CHUNK:
            choices.append("copy")
        if buffer:
            choices.append("clear")
            if args.write and notes < MAX_NOTES:
                choices.append("create")
        action = g.choose(choices)
        if action is None:
            continue
        recent = g.tail
        g.observe(action)
        data = b""
        if action == "search":
            query = bytes(buffer).lower()
            matches = [p for p in files if query in p.name.encode(errors="replace").lower()]
            data = b"\n".join(p.name.encode(errors="replace") for p in matches[:16])[:512]
        elif action == "fetch":
            page, offset = rng.choice(matches or files), 0
            data = page.name.encode(errors="replace") + b"\n"
        elif action == "read":
            if page.is_symlink() or not page.is_file():
                page = None
                continue
            with page.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(CHUNK)
            offset += len(data)
            if data:  # Reporting only. Fetch always starts at byte zero.
                visited[page] = max(visited[page], offset)
            if len(data) < CHUNK:
                page = None
        elif action == "copy":
            byte = next(s for s in reversed(recent) if isinstance(s, int))
            buffer.append(byte)
            g.observe(byte)  # self-output never earns discovery credit
        elif action == "clear":
            buffer.clear()
        elif action == "create":
            if output is None:
                output = Path(tempfile.mkdtemp(prefix="notes-", dir=args.folder))
                print("Notes", repr(str(output)))
            with (output / f"{notes}.txt").open("xb") as stream:
                stream.write(buffer)
            notes += 1
            buffer.clear()
        for byte in data:
            g.observe(byte, external=True)
        if args.trace:
            print(step, action, repr(data[:40]), "buffer", repr(bytes(buffer[:24])))
    print(f"{len(visited)}/{len(files)} pages sampled, {sum(visited.values())} distinct file positions, {notes} notes, "
          f"{len(g.rows)} contexts, next byte {g.hits}/{g.trials} ({g.hits/max(1,g.trials):.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--nodes", type=int, default=12000)
    parser.add_argument("--explore", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--write", action="store_true", help="allow up to eight new notes")
    args = parser.parse_args()
    if not args.folder.is_dir() or not 1 <= args.width <= 32 or args.nodes < 5 * args.width:
        parser.error("choose a folder, width 1–32 and at least 5 × width nodes")
    if not 0 <= args.explore <= 1 or args.steps < 1:
        parser.error("exploration must be in [0, 1] and steps positive")
    run(args)
