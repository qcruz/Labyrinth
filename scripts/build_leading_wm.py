"""
Build and save the leading World Model — the persistent, growing knowledge store.

The leading WM accumulates ALL available data:
  1. Starter library (math, text patterns)
  2. Facts library (capitals, categories, science)
  3. Domain vocabulary (games, sandbox, navigation)
  4. TextGen corpus (Llama paragraphs, Wikipedia articles)
  5. Llama response cache
  6. Any future data sources

This WM is saved to checkpoints/leading_wm.pt and loaded by the training
script and CLS measurement. It grows across sessions as new data is added.

Usage:
    python3 -u scripts/build_leading_wm.py
    python3 -u scripts/build_leading_wm.py --rebuild   # force rebuild from scratch
"""

import argparse
import json
import os
import random
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.environments.room_navigation import ROOMS
from src.environments.topic_continuation import topic_continuation_starter_library
from src.tools.text_corpus import load_corpus
from src.tools.audio_tool import AudioTool

WM_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "checkpoints", "leading_wm.pt")


def build_from_scratch():
    """Build a complete WM from all available data sources."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)

    # 1. Starter library (math patterns, text patterns)
    math_text_data = list(starter_library("standard"))
    print(f"  Starter library: {len(math_text_data)} sequences", flush=True)

    # 2. Facts library (capitals, categories, science, etc.)
    facts_data = list(facts_starter_library("standard"))
    print(f"  Facts library: {len(facts_data)} sequences", flush=True)

    # 3. Sequential ordering data (counting, alphabet, days, months)
    seq_order = []
    numbers = [str(i) for i in range(1, 26)]
    for win in range(3, 7):
        for start in range(len(numbers) - win + 1):
            seq_order.append(numbers[start:start + win])
    evens = [str(i) for i in range(2, 21, 2)]
    for win in range(3, 6):
        for start in range(len(evens) - win + 1):
            seq_order.append(evens[start:start + win])
    odds = [str(i) for i in range(1, 20, 2)]
    for win in range(3, 6):
        for start in range(len(odds) - win + 1):
            seq_order.append(odds[start:start + win])
    alphabet = [chr(c) for c in range(ord('a'), ord('z') + 1)]
    for win in range(3, 7):
        for start in range(len(alphabet) - win + 1):
            seq_order.append(alphabet[start:start + win])
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for win in range(3, 6):
        for start in range(len(days)):
            seq_order.append([days[(start + i) % len(days)] for i in range(win)])
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    for win in range(3, 6):
        for start in range(len(months)):
            seq_order.append([months[(start + i) % len(months)] for i in range(win)])
    print(f"  Sequential ordering: {len(seq_order)} sequences", flush=True)

    # 4. Pre-teach all structured data
    all_structured = math_text_data + facts_data + seq_order
    random.shuffle(all_structured)
    wm.pre_teach(all_structured, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  After pre-teach: {diag['total_nodes']} nodes, "
          f"{diag['total_edges']} edges", flush=True)

    # 4. Topic continuation teaching data
    topic_seqs = list(topic_continuation_starter_library("standard"))
    for seq in topic_seqs:
        wm.observe_sequence(seq)
    print(f"  After topic continuation: {wm.get_diagnostics()['total_nodes']} nodes", flush=True)

    # 5. Domain vocabulary (games, sandbox, navigation)
    vocab = [
        ["rps", "rock", "paper", "scissors", "opponent"],
        ["tictactoe", "x_center", "o_top_left", "x_top_right"],
        ["guess", "range_1", "to_100", "higher", "lower"],
        ["coin", "predict", "H", "T", "heads", "tails"],
        ["war", "your_card", "king", "queen", "jack", "ace"],
        ["play", "fold", "double", "peek", "swap"],
        ["win", "loss", "draw", "won", "lost", "tied"],
        ["sandbox", "home", "welcome", "choose"],
        ["reading", "absorb", "next_article", "go_home"],
        ["game", "answer", "converse", "writing"],
        ["go_home", "go_game", "go_reading", "go_converse"],
        ["solve", "x", "=", "equation", "answer"],
        ["percent", "of", "fraction", "equals"],
    ]
    for seq in vocab * 2:
        wm.observe_sequence(seq)
    for room_name, room_data in ROOMS.items():
        wm.observe_sequence([room_name] + room_data["tokens"])

    # 6. Review/confidence vocabulary
    for seq in [
        ["confidence:", "low"], ["confidence:", "medium"], ["confidence:", "high"],
        ["output:", "accept", "regenerate"],
    ]:
        wm.observe_sequence(seq)

    # 7. Audio vocabulary + training sequences
    audio_tool = AudioTool()
    for token in audio_tool.get_vocab_tokens():
        wm.observe_sequence([token])
    audio_seqs = audio_tool.generate_training_sequences(100)
    for seq in audio_seqs:
        wm.observe_sequence(seq)
    audio_vocab = [
        ["audio", "listen", "silence", "tone"],
        ["audio", "reproduce", "match", "pattern"],
        ["low", "high", "ascending", "descending"],
        ["loud", "soft", "steady", "beep"],
        ["simon", "repeat", "recall", "morse", "decode"],
        ["match", "pitch", "same", "different"],
    ]
    for seq in audio_vocab:
        wm.observe_sequence(seq)
    diag = wm.get_diagnostics()
    print(f"  After domain vocab + audio: {diag['total_nodes']} nodes", flush=True)

    # 8. TextGen corpus (books, Llama, Wikipedia, facts, math)
    #    Uses bulk mode — edges only, embeddings converge at the end
    corpus = load_corpus()
    sequences = corpus.get("sequences", [])
    if sequences:
        t_corpus = time.time()
        for i, seq in enumerate(sequences):
            wm.observe_sequence(seq, bulk=True)
            if (i + 1) % 5000 == 0:
                print(f"    corpus: {i+1}/{len(sequences)} "
                      f"({time.time()-t_corpus:.0f}s)", flush=True)
        diag = wm.get_diagnostics()
        print(f"  After corpus ({len(sequences)} seqs): "
              f"{diag['total_nodes']} nodes ({time.time()-t_corpus:.0f}s)", flush=True)
        print(f"  Running embedding convergence...", flush=True)
        t_embed = time.time()
        wm.finalize_bulk(embedding_passes=5)
        print(f"  Embeddings converged ({time.time()-t_embed:.0f}s)", flush=True)

    # 9. Llama response cache
    cache_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                              "data", "llama_response_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cache = json.load(f)
        for entry in cache:
            text = entry.get("response", "")
            tokens = text.lower().split()[:100]
            if tokens:
                wm.observe_sequence(tokens)
        diag = wm.get_diagnostics()
        print(f"  After Llama cache ({len(cache)} entries): "
              f"{diag['total_nodes']} nodes", flush=True)

    return wm


def save_wm(wm, path=WM_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "world_model": wm.state_dict(),
        "wm_config": {
            "node_dim": wm.node_dim,
            "max_window_nodes": wm.max_window_nodes,
        },
    }
    torch.save(state, path)


def load_wm(path=WM_PATH):
    if not os.path.exists(path):
        return None
    state = torch.load(path, weights_only=False, map_location="cpu")
    cfg = state["wm_config"]
    wm = TokenGraphWorldModel(
        node_dim=cfg["node_dim"],
        max_window_nodes=cfg["max_window_nodes"],
    )
    wm.load_state_dict(state["world_model"])
    return wm


def main(args):
    t0 = time.time()

    if not args.rebuild and os.path.exists(WM_PATH):
        print(f"Leading WM exists at {WM_PATH}", flush=True)
        wm = load_wm()
        diag = wm.get_diagnostics()
        print(f"  Current: {diag['total_nodes']} nodes, "
              f"{diag['total_edges']} edges", flush=True)
        print(f"  Use --rebuild to rebuild from scratch", flush=True)
        return

    print(f"Building leading WM from all data sources...", flush=True)
    random.seed(42)
    wm = build_from_scratch()

    diag = wm.get_diagnostics()
    print(f"\nFinal leading WM: {diag['total_nodes']} nodes, "
          f"{diag['total_edges']} edges", flush=True)

    save_wm(wm)
    print(f"Saved to {WM_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild from scratch")
    args = parser.parse_args()
    main(args)
