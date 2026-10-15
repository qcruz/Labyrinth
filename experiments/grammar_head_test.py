"""
Grammar Head Test — Transformer-based text generation.

Adds a vocabulary output head to a small Transformer trained on
next-token prediction. Unlike the LSTM approach, the Transformer's
multi-head attention can learn grammar patterns (word order, agreement,
phrase structure) from its attention mechanism.

This is a standalone test — the grammar head is a separate small
Transformer, not the AN itself. If results are promising, the
architecture can be integrated into the AN as an internal tool.

Usage:
    python3 -u -m experiments.grammar_head_test
    python3 -u -m experiments.grammar_head_test --epochs 200
"""

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.request
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tools.text_corpus import load_corpus, corpus_stats


class TransformerLM(nn.Module):
    """Small Transformer language model for text generation."""

    def __init__(self, vocab_size: int, d_model: int = 128,
                 num_heads: int = 4, num_layers: int = 3,
                 max_seq_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_head = nn.Linear(d_model, vocab_size)

        # Causal mask
        self.register_buffer('_causal_mask', None)

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal attention mask (upper triangular = -inf)."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. x: (batch, seq_len) -> logits: (batch, seq_len, vocab)"""
        batch_size, seq_len = x.shape
        device = x.device

        # Token + positional embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        positions = positions.clamp(max=self.max_seq_len - 1)
        h = self.token_embedding(x) * math.sqrt(self.d_model) + self.pos_embedding(positions)
        h = self.dropout(h)

        # Causal self-attention
        mask = self._get_causal_mask(seq_len, device)
        h = self.transformer(h, mask=mask, is_causal=True)

        return self.output_head(h)


class GrammarHead:
    """Transformer-based text generation tool."""

    PAD = "<PAD>"
    UNK = "<UNK>"
    BOS = "<BOS>"

    def __init__(self, d_model: int = 128, num_heads: int = 4,
                 num_layers: int = 3, max_seq_len: int = 64,
                 dropout: float = 0.1):
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.model: TransformerLM | None = None

    def build_vocab(self, sequences: list[list[str]], min_freq: int = 3):
        """Build vocabulary from sequences with frequency cutoff."""
        freq = Counter()
        for seq in sequences:
            freq.update(seq)

        self.token_to_id = {self.PAD: 0, self.UNK: 1, self.BOS: 2}
        for token, count in freq.most_common():
            if count >= min_freq and token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def _encode(self, tokens: list[str]) -> list[int]:
        unk = self.token_to_id[self.UNK]
        return [self.token_to_id.get(t, unk) for t in tokens]

    def _decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token.get(i, self.UNK) for i in ids]

    def train(self, sequences: list[list[str]], epochs: int = 100,
              lr: float = 3e-4, batch_size: int = 32,
              verbose: bool = True) -> dict:
        """Train the Transformer LM on next-token prediction."""
        vocab_size = len(self.token_to_id)
        self.model = TransformerLM(
            vocab_size, self.d_model, self.num_heads,
            self.num_layers, self.max_seq_len, self.dropout)

        # Encode sequences
        pad_id = self.token_to_id[self.PAD]
        encoded = []
        for seq in sequences:
            ids = self._encode(seq)
            if len(ids) >= 3:
                # Truncate to max_seq_len
                encoded.append(ids[:self.max_seq_len])

        if not encoded:
            return {"error": "no valid sequences"}

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                       weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs)

        self.model.train()
        final_loss = 0.0

        for epoch in range(epochs):
            random.shuffle(encoded)
            epoch_loss = 0.0
            epoch_batches = 0

            for i in range(0, len(encoded), batch_size):
                batch = encoded[i:i + batch_size]
                max_len = min(max(len(s) for s in batch), self.max_seq_len)
                padded = [s + [pad_id] * (max_len - len(s)) for s in batch]
                x = torch.tensor(padded, dtype=torch.long)

                inp = x[:, :-1]
                tgt = x[:, 1:]

                logits = self.model(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    tgt.reshape(-1),
                    ignore_index=pad_id)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_batches += 1

            scheduler.step()
            final_loss = epoch_loss / max(epoch_batches, 1)

            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"    Epoch {epoch+1}/{epochs}: loss={final_loss:.4f}",
                      flush=True)

        return {
            "epochs": epochs,
            "sequences": len(encoded),
            "vocab_size": vocab_size,
            "final_loss": final_loss,
        }

    @torch.no_grad()
    def generate(self, prompt_tokens: list[str], max_tokens: int = 20,
                 temperature: float = 0.8, top_k: int = 30,
                 repetition_penalty: float = 1.2) -> list[str]:
        """Autoregressive generation from prompt."""
        if self.model is None:
            return prompt_tokens + ["[untrained]"]

        self.model.eval()
        pad_id = self.token_to_id[self.PAD]
        unk_id = self.token_to_id[self.UNK]

        ids = self._encode(prompt_tokens)
        generated = list(ids)

        for _ in range(max_tokens):
            # Use last max_seq_len-1 tokens as context
            context = generated[-(self.max_seq_len - 1):]
            inp = torch.tensor([context], dtype=torch.long)
            logits = self.model(inp)
            next_logits = logits[0, -1, :]

            # Suppress special tokens
            next_logits[pad_id] = float('-inf')
            next_logits[unk_id] = float('-inf')

            # Repetition penalty
            if repetition_penalty != 1.0:
                for prev_id in set(generated[-10:]):
                    next_logits[prev_id] /= repetition_penalty

            # Temperature
            next_logits = next_logits / temperature

            # Top-k
            if top_k > 0:
                topk_vals, topk_idx = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1)))
                mask = torch.full_like(next_logits, float('-inf'))
                mask.scatter_(0, topk_idx, topk_vals)
                next_logits = mask

            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            generated.append(next_id)

        return self._decode(generated)

    @torch.no_grad()
    def perplexity(self, sequences: list[list[str]]) -> float:
        """Compute perplexity on sequences."""
        if self.model is None:
            return float('inf')
        self.model.eval()
        pad_id = self.token_to_id[self.PAD]
        vocab_size = len(self.token_to_id)
        total_loss = 0.0
        total_tokens = 0

        for seq in sequences:
            ids = self._encode(seq)
            if len(ids) < 3:
                continue
            ids = ids[:self.max_seq_len]
            x = torch.tensor([ids], dtype=torch.long)
            inp = x[:, :-1]
            tgt = x[:, 1:]
            logits = self.model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                tgt.reshape(-1),
                ignore_index=pad_id,
                reduction='sum')
            total_loss += loss.item()
            total_tokens += (tgt != pad_id).sum().item()

        if total_tokens == 0:
            return float('inf')
        return math.exp(total_loss / total_tokens)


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
    print("  GRAMMAR HEAD TEST — TRANSFORMER TEXT GENERATION", flush=True)
    print(f"  d_model={args.d_model} heads={args.heads} layers={args.layers}"
          f" epochs={args.epochs}", flush=True)
    print("=" * 65, flush=True)

    # Load corpus
    corpus = load_corpus()
    stats = corpus_stats(corpus)
    sequences = corpus["sequences"]
    print(f"\n  Corpus: {stats['sequences']} seqs, {stats['total_tokens']} tokens",
          flush=True)

    if not sequences:
        print("  ERROR: No corpus data. Run textgen_tool_test first to build corpus.",
              flush=True)
        return

    # Build grammar head
    print(f"\nBuilding Grammar Head...", flush=True)
    head = GrammarHead(
        d_model=args.d_model, num_heads=args.heads,
        num_layers=args.layers, max_seq_len=args.max_seq_len,
        dropout=0.1)
    head.build_vocab(sequences, min_freq=args.min_freq)
    print(f"  Vocab size: {len(head.token_to_id)} (min_freq={args.min_freq})",
          flush=True)

    # Count params
    total_params = sum(p.numel() for p in head.model.parameters()) if head.model else 0

    # Train
    print(f"\nTraining ({args.epochs} epochs)...", flush=True)
    t0 = time.time()
    train_stats = head.train(sequences, epochs=args.epochs, lr=3e-4,
                              batch_size=32, verbose=True)
    elapsed = time.time() - t0

    total_params = sum(p.numel() for p in head.model.parameters())
    print(f"  Done in {elapsed:.1f}s — loss={train_stats['final_loss']:.4f}"
          f" ({total_params:,} params)", flush=True)

    # Perplexity
    held_out = sequences[-100:]
    ppl = head.perplexity(held_out)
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
            gen = head.generate(prompt, max_tokens=15, temperature=temp,
                                top_k=30, repetition_penalty=1.3)
            text = " ".join(gen)
            print(f"  \"{text}\"", flush=True)

    # Llama grading
    print(f"\n{'─' * 65}", flush=True)
    print("  LLAMA COHERENCE GRADING (temperature=0.8)", flush=True)
    print(f"{'─' * 65}", flush=True)

    scores = []
    for prompt in gen_prompts:
        gen = head.generate(prompt, max_tokens=15, temperature=0.8,
                            top_k=30, repetition_penalty=1.3)
        text = " ".join(gen)
        score = llama_grade_coherence(text)
        scores.append(score)
        prompt_str = " ".join(prompt)
        print(f"  [{score}/5] \"{prompt_str}\" → \"{text}\"", flush=True)

    # Summary
    avg = sum(scores) / len(scores) if scores else 0
    print(f"\n{'=' * 65}", flush=True)
    print("  RESULTS", flush=True)
    print(f"{'=' * 65}", flush=True)
    print(f"  Architecture:     Transformer d={args.d_model} h={args.heads}"
          f" L={args.layers}", flush=True)
    print(f"  Parameters:       {total_params:,}", flush=True)
    print(f"  Corpus:           {stats['sequences']} seqs, "
          f"{stats['total_tokens']} tokens", flush=True)
    print(f"  Vocab size:       {len(head.token_to_id)}", flush=True)
    print(f"  Final loss:       {train_stats['final_loss']:.4f}", flush=True)
    print(f"  Perplexity:       {ppl:.1f}", flush=True)
    print(f"  Training time:    {elapsed:.1f}s", flush=True)
    print(f"  Coherence avg:    {avg:.1f}/5", flush=True)
    print(f"  (LSTM best:       3.2/5)", flush=True)
    print(f"{'=' * 65}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
