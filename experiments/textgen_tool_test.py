"""
TextGen Tool — Build corpus, train, evaluate.

Uses persistent corpus (data/text_corpus/corpus.json) that grows across sessions.
Each run adds more data from Llama and Wikipedia, then trains and evaluates.

Usage:
    python3 -u -m experiments.textgen_tool_test
    python3 -u -m experiments.textgen_tool_test --epochs 100 --add-llama 50
    python3 -u -m experiments.textgen_tool_test --epochs 200 --add-llama 0  # train only
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tools.text_gen import TextGenTool
from src.tools.text_corpus import (
    load_corpus, save_corpus, add_llama_batch, add_wiki_batch,
    corpus_stats
)
from src.data_generators.wiki_crawler import SEED_ARTICLES


def ask_llama(prompt, max_tokens=30):
    data = json.dumps({
        'model': 'llama3.1',
        'prompt': prompt,
        'stream': False,
        'options': {'temperature': 0.1, 'num_predict': max_tokens}
    }).encode()
    req = urllib.request.Request('http://localhost:11434/api/generate',
                                 data=data,
                                 headers={'Content-Type': 'application/json'})
    resp = urllib.request.urlopen(req, timeout=60)
    return json.loads(resp.read())['response'].strip()


def llama_grade_coherence(text):
    prompt = f'''Rate this text 1-5 for coherence, grammar, and natural language fluency.
1 = random words, no structure
2 = some words relate but not grammatical
3 = partially coherent, some grammatical phrases
4 = mostly coherent, minor issues
5 = fully coherent, natural English

Text: "{text}"

Respond with ONLY a single number 1-5.'''
    response = ask_llama(prompt, max_tokens=5)
    try:
        return int(response.strip()[0])
    except (ValueError, IndexError):
        return 0


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 65, flush=True)
    print("  TEXTGEN TOOL — TRAIN & EVALUATE", flush=True)
    print(f"  Epochs: {args.epochs} | Add Llama: {args.add_llama}"
          f" | Add Wiki: {args.add_wiki}", flush=True)
    print("=" * 65, flush=True)

    # Load existing corpus
    corpus = load_corpus()
    stats = corpus_stats(corpus)
    print(f"\n  Existing corpus: {stats['sequences']} seqs, "
          f"{stats['total_tokens']} tokens", flush=True)
    if stats['sources']:
        for src, count in stats['sources'].items():
            print(f"    {src}: {count} sequences", flush=True)

    # Add new data
    if args.add_llama > 0:
        print(f"\n  Adding {args.add_llama} Llama-generated texts...", flush=True)
        t0 = time.time()
        corpus = add_llama_batch(args.add_llama, corpus, verbose=True)
        print(f"  Done in {time.time()-t0:.1f}s", flush=True)

    if args.add_wiki > 0:
        print(f"\n  Adding {args.add_wiki} Wikipedia articles...", flush=True)
        t0 = time.time()
        corpus = add_wiki_batch(SEED_ARTICLES[:args.add_wiki], corpus, verbose=True)
        print(f"  Done in {time.time()-t0:.1f}s", flush=True)

    # Save updated corpus
    if args.add_llama > 0 or args.add_wiki > 0:
        save_corpus(corpus)
        stats = corpus_stats(corpus)
        print(f"\n  Updated corpus: {stats['sequences']} seqs, "
              f"{stats['total_tokens']} tokens, "
              f"{stats['unique_tokens']} unique", flush=True)

    sequences = corpus["sequences"]
    if not sequences:
        print("  ERROR: No training data. Run with --add-llama or --add-wiki",
              flush=True)
        return

    print(f"\n  Training sequences: {len(sequences)}", flush=True)

    # Build and train
    tool = TextGenTool(embed_dim=128, hidden_dim=256, num_layers=2)
    tool.build_vocab(sequences)
    print(f"  Vocab size: {len(tool.token_to_id)}", flush=True)

    print(f"\nTraining ({args.epochs} epochs)...", flush=True)
    t0 = time.time()
    train_stats = tool.train(sequences, epochs=args.epochs, lr=1e-3,
                             batch_size=64, max_seq_len=50, verbose=True)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s — loss={train_stats['final_loss']:.4f}",
          flush=True)

    # Perplexity
    held_out = sequences[-100:]
    ppl = tool.perplexity(held_out)
    print(f"  Perplexity (held-out): {ppl:.1f}", flush=True)

    # Generation
    gen_prompts = [
        ["the", "sun", "is"],
        ["water", "flows", "through"],
        ["in", "the", "beginning"],
        ["the", "human", "brain"],
        ["gravity", "is", "a"],
        ["plants", "need", "light"],
        ["the", "history", "of"],
        ["electrons", "move", "through"],
        ["ancient", "civilizations", "developed"],
        ["the", "ocean", "contains"],
    ]

    for temp in [0.5, 0.8]:
        print(f"\n{'─' * 65}", flush=True)
        print(f"  GENERATION (temperature={temp})", flush=True)
        print(f"{'─' * 65}", flush=True)
        for prompt in gen_prompts:
            gen = tool.generate(prompt, max_tokens=15, temperature=temp,
                                top_k=30, repetition_penalty=1.3)
            text = " ".join(gen)
            print(f"  \"{text}\"", flush=True)

    # Llama grading
    print(f"\n{'─' * 65}", flush=True)
    print("  LLAMA COHERENCE GRADING (temperature=0.8)", flush=True)
    print(f"{'─' * 65}", flush=True)

    scores = []
    for prompt in gen_prompts:
        gen = tool.generate(prompt, max_tokens=15, temperature=0.8,
                            top_k=30, repetition_penalty=1.3)
        text = " ".join(gen)
        score = llama_grade_coherence(text)
        scores.append(score)
        prompt_str = " ".join(prompt)
        print(f"  [{score}/5] \"{prompt_str}\" → \"{text}\"", flush=True)

    # Summary
    print(f"\n{'=' * 65}", flush=True)
    print("  RESULTS", flush=True)
    print(f"{'=' * 65}", flush=True)
    print(f"  Corpus:           {stats['sequences']} seqs, "
          f"{stats['total_tokens']} tokens", flush=True)
    print(f"  Vocab (filtered): {len(tool.token_to_id)}", flush=True)
    print(f"  Final loss:       {train_stats['final_loss']:.4f}", flush=True)
    print(f"  Perplexity:       {ppl:.1f}", flush=True)
    print(f"  Training time:    {elapsed:.1f}s", flush=True)
    avg = sum(scores) / len(scores) if scores else 0
    print(f"  Coherence avg:    {avg:.1f}/5", flush=True)
    print(f"{'=' * 65}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--add-llama", type=int, default=50,
                        help="Number of Llama texts to generate and add")
    parser.add_argument("--add-wiki", type=int, default=48,
                        help="Number of wiki articles to add")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
