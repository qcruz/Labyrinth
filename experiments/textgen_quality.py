"""
TextGen Quality Improvement — systematic exploration.

Tests three axes:
1. Corpus size: current (65K) vs expanded (with bulk Llama collection)
2. Architecture: LSTM (current) vs Transformer (grammar head)
3. Model scale: small vs medium vs large

Also tests training improvements:
- Longer max_seq_len (50 vs 100)
- More epochs
- Weight decay / learning rate schedules

Usage:
    python3 -u experiments/textgen_quality.py --collect 100
    python3 -u experiments/textgen_quality.py --sweep
    python3 -u experiments/textgen_quality.py --sweep --live-grade
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tools.text_gen import TextGenTool, LSTMLanguageModel
from src.tools.text_corpus import load_corpus, corpus_stats

LLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3.1"
CORPUS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "data", "text_corpus", "corpus.json")

# Diverse topics for bulk collection
BULK_TOPICS = [
    "Explain how photosynthesis works in detail",
    "Describe the structure and function of DNA",
    "How does the human immune system work",
    "Explain the theory of plate tectonics",
    "Describe how a computer CPU processes instructions",
    "How does electricity generation work in power plants",
    "Explain the water cycle and its importance",
    "Describe how neurons communicate in the brain",
    "How does natural selection drive evolution",
    "Explain the chemistry of how batteries work",
    "Describe how the heart pumps blood through the body",
    "How do bridges distribute weight and force",
    "Explain how the internet routes data packets",
    "Describe how telescopes work and what they reveal",
    "How does the human eye process visual information",
    "Explain the carbon cycle and climate change",
    "Describe how earthquakes are measured and predicted",
    "How do antibiotics kill bacteria",
    "Explain the physics of flight and airplane wings",
    "Describe how the periodic table is organized",
    "How does sound travel through different materials",
    "Explain how solar panels convert sunlight to electricity",
    "Describe the layers of the Earth and their properties",
    "How does the digestive system break down food",
    "Explain the principles of nuclear energy",
    "Describe how plants transport water from roots to leaves",
    "How do magnets work at the atomic level",
    "Explain the physics of light and the electromagnetic spectrum",
    "Describe how volcanoes form and erupt",
    "How does the respiratory system exchange gases",
    "Explain how radar and sonar detect objects",
    "Describe the life cycle of stars",
    "How does refrigeration work",
    "Explain how vaccines train the immune system",
    "Describe the physics of ocean waves and tides",
    "How do computers store and retrieve data from memory",
    "Explain how GPS navigation works",
    "Describe the nitrogen cycle in ecosystems",
    "How does the ozone layer protect Earth",
    "Explain how muscles contract and produce movement",
    "Describe the history of writing systems",
    "How do chemical reactions produce energy",
    "Explain how weather patterns form",
    "Describe the structure of atoms and subatomic particles",
    "How does fiber optic communication work",
    "Explain the principles of thermodynamics",
    "Describe how the human kidney filters blood",
    "How do electric motors convert electricity to motion",
    "Explain the mathematics of probability",
    "Describe how ecosystems recover after disruption",
]


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)
    tokens = [t for t in text.split() if len(t) > 0]
    return [re.sub(r'[^a-z0-9.]', '', t) for t in tokens
            if re.sub(r'[^a-z0-9.]', '', t)]


def call_llama(prompt: str, max_tokens: int = 200) -> str:
    try:
        data = json.dumps({
            'model': LLAMA_MODEL, 'prompt': prompt, 'stream': False,
            'options': {'temperature': 0.7, 'num_predict': max_tokens}
        }).encode()
        req = urllib.request.Request(
            LLAMA_URL, data=data,
            headers={'Content-Type': 'application/json'})
        resp = urllib.request.urlopen(req, timeout=30)
        return json.loads(resp.read())['response'].strip()
    except Exception:
        return ""


def llama_grade(text: str) -> int:
    prompt = (
        f"Rate this text 1-5 for coherence and natural language quality.\n"
        f"1=random words  2=some related words  3=partially coherent  "
        f"4=mostly coherent  5=fully natural\n\n"
        f'Text: "{text}"\n\n'
        f"Respond with ONLY a number 1-5."
    )
    resp = call_llama(prompt, max_tokens=5)
    for c in resp:
        if c.isdigit() and 1 <= int(c) <= 5:
            return int(c)
    return 2


# ── Bulk collection ──

def bulk_collect(n: int):
    """Collect n Llama responses on diverse topics, add to corpus."""
    corpus = {"sequences": [], "sources": {}, "total_tokens": 0}
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH) as f:
            corpus = json.load(f)

    before = corpus["total_tokens"]
    print(f"Corpus before: {len(corpus['sequences'])} seqs, {before} tokens")
    print(f"Collecting {n} Llama responses...")

    added = 0
    for i in range(n):
        topic = BULK_TOPICS[i % len(BULK_TOPICS)]
        # Vary the request to get diverse text
        if i % 3 == 0:
            prompt = topic
        elif i % 3 == 1:
            prompt = f"{topic}. Be specific and use examples."
        else:
            prompt = f"Write a detailed paragraph about: {topic}"

        msg = call_llama(prompt, max_tokens=200)
        if not msg:
            print(f"  [{i+1}] Llama unavailable, stopping")
            break

        tokens = _tokenize(msg)
        if len(tokens) < 10:
            continue

        corpus["sequences"].append(tokens)
        added += 1

        if (i + 1) % 10 == 0:
            total_now = sum(len(s) for s in corpus["sequences"])
            print(f"  [{i+1}/{n}] +{len(tokens)} tokens | "
                  f"corpus: {total_now} total")

    corpus["total_tokens"] = sum(len(s) for s in corpus["sequences"])
    src = corpus.get("sources", {})
    src["llama_bulk"] = src.get("llama_bulk", 0) + added
    corpus["sources"] = src

    with open(CORPUS_PATH, "w") as f:
        json.dump(corpus, f)

    print(f"\nCorpus after: {len(corpus['sequences'])} seqs, "
          f"{corpus['total_tokens']} tokens (+{corpus['total_tokens'] - before})")
    return corpus


# ── Transformer LM ──

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4,
                 num_layers=3, max_seq_len=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=d_model * 4, dropout=dropout,
            batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).clamp(max=self.max_seq_len-1)
        h = self.token_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        h = self.drop(h)
        mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
        mask = mask.float().masked_fill(mask, float('-inf'))
        h = self.transformer(h, mask=mask, is_causal=True)
        return self.head(h)


def train_and_eval(model_type, sequences, config, prompts, live_grade=False):
    """Train a model and evaluate generation quality."""
    random.seed(42)
    torch.manual_seed(42)

    # Split
    random.shuffle(sequences)
    split = int(len(sequences) * 0.9)
    train_seqs, test_seqs = sequences[:split], sequences[split:]

    # Build vocab
    freq = Counter()
    for seq in sequences:
        freq.update(seq)
    token_to_id = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
    for tok, cnt in freq.most_common():
        if cnt >= config.get("min_freq", 2) and tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)
    id_to_token = {v: k for k, v in token_to_id.items()}
    vocab_size = len(token_to_id)

    unk_id = token_to_id["<UNK>"]
    pad_id = token_to_id["<PAD>"]

    def encode(tokens):
        return [token_to_id.get(t, unk_id) for t in tokens]

    def decode(ids):
        return [id_to_token.get(i, "<UNK>") for i in ids]

    # Prepare training data
    max_len = config.get("max_seq_len", 50)
    encoded = []
    for seq in train_seqs:
        ids = encode(seq)
        if len(ids) < 3:
            continue
        if len(ids) > max_len:
            for start in range(0, len(ids) - max_len + 1, max_len // 2):
                encoded.append(ids[start:start + max_len])
        else:
            encoded.append(ids)

    # Build model
    if model_type == "lstm":
        embed = config.get("embed_dim", 128)
        hidden = config.get("hidden_dim", 256)
        layers = config.get("num_layers", 2)
        model = LSTMLanguageModel(vocab_size, embed, hidden, layers, dropout=0.1)
        name = f"LSTM({embed}e/{hidden}h/{layers}L)"
    else:
        d = config.get("d_model", 128)
        heads = config.get("num_heads", 4)
        layers = config.get("num_layers", 3)
        model = TransformerLM(vocab_size, d, heads, layers, max_len, dropout=0.1)
        name = f"TF({d}d/{heads}h/{layers}L)"

    params = sum(p.numel() for p in model.parameters())

    # Train
    epochs = config.get("epochs", 50)
    lr = config.get("lr", 1e-3 if model_type == "lstm" else 3e-4)
    batch_size = config.get("batch_size", 64)

    if model_type == "lstm":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    t0 = time.time()
    final_loss = 0.0

    for epoch in range(epochs):
        random.shuffle(encoded)
        epoch_loss, epoch_batches = 0.0, 0
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i:i + batch_size]
            ml = max(len(s) for s in batch)
            padded = [s + [pad_id] * (ml - len(s)) for s in batch]
            x = torch.tensor(padded, dtype=torch.long)
            inp, tgt = x[:, :-1], x[:, 1:]

            if model_type == "lstm":
                logits, _ = model(inp)
            else:
                logits = model(inp)

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size), tgt.reshape(-1),
                ignore_index=pad_id)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            epoch_batches += 1

        final_loss = epoch_loss / max(epoch_batches, 1)

    train_time = time.time() - t0

    # Perplexity
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for seq in test_seqs:
            ids = encode(seq)
            if len(ids) < 3:
                continue
            ids = ids[:max_len]
            x = torch.tensor([ids], dtype=torch.long)
            inp, tgt = x[:, :-1], x[:, 1:]
            if model_type == "lstm":
                logits, _ = model(inp)
            else:
                logits = model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size), tgt.reshape(-1),
                ignore_index=pad_id, reduction='sum')
            total_loss += loss.item()
            total_tokens += (tgt != pad_id).sum().item()
    ppl = math.exp(total_loss / max(total_tokens, 1))

    # Generate samples
    def generate(prompt_tokens, max_gen=15, temp=0.8, top_k=30):
        model.eval()
        ids = encode(prompt_tokens)
        generated = list(ids)
        if model_type == "lstm":
            hidden = None
            with torch.no_grad():
                pt = torch.tensor([ids], dtype=torch.long)
                _, hidden = model(pt, hidden)
            for _ in range(max_gen):
                inp = torch.tensor([[generated[-1]]], dtype=torch.long)
                with torch.no_grad():
                    logits, hidden = model(inp, hidden)
                lgt = logits[0, -1, :]
                lgt[pad_id] = float('-inf')
                lgt[unk_id] = float('-inf')
                for pid in set(generated[-8:]):
                    lgt[pid] /= 1.3
                lgt = lgt / temp
                if top_k > 0:
                    tk_v, tk_i = torch.topk(lgt, min(top_k, lgt.size(-1)))
                    m = torch.full_like(lgt, float('-inf'))
                    m.scatter_(0, tk_i, tk_v)
                    lgt = m
                probs = F.softmax(lgt, dim=-1)
                generated.append(torch.multinomial(probs, 1).item())
        else:
            for _ in range(max_gen):
                ctx = generated[-(max_len-1):]
                inp = torch.tensor([ctx], dtype=torch.long)
                with torch.no_grad():
                    logits = model(inp)
                lgt = logits[0, -1, :]
                lgt[pad_id] = float('-inf')
                lgt[unk_id] = float('-inf')
                for pid in set(generated[-8:]):
                    lgt[pid] /= 1.3
                lgt = lgt / temp
                if top_k > 0:
                    tk_v, tk_i = torch.topk(lgt, min(top_k, lgt.size(-1)))
                    m = torch.full_like(lgt, float('-inf'))
                    m.scatter_(0, tk_i, tk_v)
                    lgt = m
                probs = F.softmax(lgt, dim=-1)
                generated.append(torch.multinomial(probs, 1).item())
        return decode(generated)

    samples = []
    grades = []
    for prompt in prompts:
        gen = generate(prompt, max_gen=15, temp=0.8)
        text = " ".join(gen)
        samples.append(text)
        if live_grade:
            g = llama_grade(text)
            grades.append(g)

    return {
        "name": name, "type": model_type,
        "params": params, "vocab": vocab_size,
        "loss": final_loss, "ppl": ppl,
        "train_time": train_time, "epochs": epochs,
        "samples": samples, "grades": grades,
        "avg_grade": sum(grades) / len(grades) if grades else None,
    }


def run_sweep(sequences, live_grade=False):
    """Run comparison sweep across model configurations."""
    prompts = [
        ["photosynthesis", "is", "a"],
        ["the", "brain", "stores"],
        ["earthquakes", "are", "caused"],
        ["water", "evaporates", "from"],
        ["electricity", "flows", "through"],
        ["plants", "need", "light"],
    ]

    configs = [
        # LSTM variants
        ("lstm", {"embed_dim": 128, "hidden_dim": 256, "num_layers": 2,
                  "epochs": 50, "max_seq_len": 50, "label": "LSTM-base"}),
        ("lstm", {"embed_dim": 128, "hidden_dim": 256, "num_layers": 2,
                  "epochs": 50, "max_seq_len": 100, "label": "LSTM-long"}),
        ("lstm", {"embed_dim": 256, "hidden_dim": 512, "num_layers": 3,
                  "epochs": 80, "max_seq_len": 100, "label": "LSTM-large"}),
        # Transformer variants
        ("transformer", {"d_model": 128, "num_heads": 4, "num_layers": 3,
                          "epochs": 80, "max_seq_len": 64, "label": "TF-base"}),
        ("transformer", {"d_model": 128, "num_heads": 4, "num_layers": 3,
                          "epochs": 80, "max_seq_len": 128, "label": "TF-long"}),
        ("transformer", {"d_model": 256, "num_heads": 8, "num_layers": 4,
                          "epochs": 100, "max_seq_len": 128, "label": "TF-large"}),
    ]

    print(f"\n{'═' * 75}")
    print(f"  TEXTGEN QUALITY SWEEP — {len(sequences)} seqs, "
          f"{sum(len(s) for s in sequences)} tokens")
    print(f"  Live grading: {'YES' if live_grade else 'NO'}")
    print(f"{'═' * 75}\n")

    results = []
    for model_type, cfg in configs:
        label = cfg.pop("label")
        print(f"  Training {label}...", end=" ", flush=True)
        r = train_and_eval(model_type, list(sequences), cfg, prompts, live_grade)
        r["label"] = label
        results.append(r)
        grade_str = f"grade={r['avg_grade']:.1f}" if r['avg_grade'] else "no grade"
        print(f"loss={r['loss']:.3f} ppl={r['ppl']:.0f} "
              f"params={r['params']:,} time={r['train_time']:.0f}s {grade_str}")

    # Summary table
    print(f"\n{'═' * 75}")
    print(f"  {'Model':<15} {'Params':>10} {'Loss':>7} {'PPL':>7} "
          f"{'Time':>6} {'Grade':>6}")
    print(f"  {'─' * 65}")
    for r in results:
        g = f"{r['avg_grade']:.1f}" if r['avg_grade'] else "—"
        print(f"  {r['label']:<15} {r['params']:>10,} {r['loss']:>7.3f} "
              f"{r['ppl']:>7.0f} {r['train_time']:>5.0f}s {g:>6}")

    # Show best samples
    best = min(results, key=lambda r: r['ppl'])
    print(f"\n  Best by PPL: {best['label']} (PPL={best['ppl']:.0f})")
    print(f"  Samples:")
    for i, s in enumerate(best['samples']):
        print(f"    [{i+1}] {s[:80]}")

    if live_grade:
        best_grade = max(results, key=lambda r: r['avg_grade'] or 0)
        print(f"\n  Best by grade: {best_grade['label']} "
              f"(avg={best_grade['avg_grade']:.1f}/5)")
        print(f"  Samples:")
        for i, (s, g) in enumerate(zip(best_grade['samples'], best_grade['grades'])):
            print(f"    [{g}/5] {s[:80]}")

    print(f"{'═' * 75}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=int, default=0,
                        help="Collect N Llama responses first")
    parser.add_argument("--sweep", action="store_true",
                        help="Run architecture sweep")
    parser.add_argument("--live-grade", action="store_true",
                        help="Grade with live Llama")
    args = parser.parse_args()

    if args.collect > 0:
        test = call_llama("Say ok", max_tokens=5)
        if not test:
            print("Llama not available. Start ollama first.")
            sys.exit(1)
        bulk_collect(args.collect)

    if args.sweep:
        corpus = load_corpus()
        sequences = corpus.get("sequences", [])
        if not sequences:
            print("No corpus data.")
            sys.exit(1)
        run_sweep(sequences, live_grade=args.live_grade)

    if not args.collect and not args.sweep:
        print("Specify --collect N and/or --sweep")
        print("Example: python3 -u experiments/textgen_quality.py --collect 100 --sweep")


if __name__ == "__main__":
    main()
