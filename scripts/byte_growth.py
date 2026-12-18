"""Measure gross growth separately from pruning. Run with python3 -m scripts.byte_growth."""
import argparse
import io
import json
from pathlib import Path
import torch
from src.world_model.byte_graph import ByteGraph


def experiment(frames, passes, limit):
    model = ByteGraph()
    for epoch in range(1, passes+1):
        size = symbols = 0
        for frame in frames:
            size += len(frame)
            symbols += model.ingest(frame)
        stats = model.consolidate_bytes(limit)
        out = io.BytesIO()
        torch.save(model.state_dict(), out)
        yield dict(exposure=epoch, input_bytes=size, symbols=symbols,
                   bytes_per_symbol=round(size/max(1, symbols), 3),
                   nodes=len(model.vocab), edges=len(model._edges),
                   checkpoint_bytes=out.tell(), **stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--passes', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--file', type=Path, default=Path('data/coding/pilot.json'))
    args = parser.parse_args()
    raw = args.file.read_bytes()
    frames = [raw[i:i+512] for i in range(0, len(raw), 512)]
    for row in experiment(frames, args.passes, args.limit):
        print(json.dumps(row), flush=True)
