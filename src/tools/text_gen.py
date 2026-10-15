"""
TextGen Tool — Internal text generation capability for the AN.

A small LSTM language model trained on token sequences from the WM.
The AN can call this tool to generate text, providing prompt and context.
As the WM grows with more absorbed content, the TextGen tool can be
retrained on the expanded data, improving its output quality.

Architecture:
    Embedding(vocab_size, embed_dim) → LSTM(embed_dim, hidden_dim, 2 layers)
    → Linear(hidden_dim, vocab_size) → Softmax

Training:
    Next-token prediction with cross-entropy on WM-absorbed sequences.

Generation:
    Autoregressive — feed prompt tokens one by one, then sample/argmax
    new tokens from the output distribution.
"""

import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMLanguageModel(nn.Module):
    """Small LSTM language model for text generation."""

    def __init__(self, vocab_size: int, embed_dim: int = 64,
                 hidden_dim: int = 128, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor,
                hidden: Optional[tuple] = None) -> tuple[torch.Tensor, tuple]:
        """Forward pass.

        Args:
            x: Token indices, shape (batch, seq_len)
            hidden: Optional (h, c) tuple for LSTM state

        Returns:
            logits: shape (batch, seq_len, vocab_size)
            hidden: updated (h, c) tuple
        """
        emb = self.embedding(x)
        out, hidden = self.lstm(emb, hidden)
        logits = self.output(out)
        return logits, hidden


class TextGenTool:
    """Internal text generation tool for the action network.

    Trains a small LSTM language model on token sequences from the WM.
    Generates text autoregressively given a prompt and optional context.
    """

    # Special tokens
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.1):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Vocab mapping — built from WM or training sequences
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.model: Optional[LSTMLanguageModel] = None
        self._trained = False

    def build_vocab(self, sequences: list[list[str]]) -> None:
        """Build vocabulary from training sequences."""
        self.token_to_id = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.BOS_TOKEN: 2,
            self.EOS_TOKEN: 3,
        }
        # Collect all unique tokens
        all_tokens = set()
        for seq in sequences:
            all_tokens.update(seq)

        for token in sorted(all_tokens):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def build_vocab_from_wm(self, wm) -> None:
        """Build vocabulary directly from a world model's vocab."""
        self.token_to_id = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.BOS_TOKEN: 2,
            self.EOS_TOKEN: 3,
        }
        for token in sorted(wm.vocab.keys()):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def _encode(self, tokens: list[str]) -> list[int]:
        unk = self.token_to_id[self.UNK_TOKEN]
        return [self.token_to_id.get(t, unk) for t in tokens]

    def _decode(self, ids: list[int]) -> list[str]:
        return [self.id_to_token.get(i, self.UNK_TOKEN) for i in ids]

    def _init_model(self) -> None:
        vocab_size = len(self.token_to_id)
        self.model = LSTMLanguageModel(
            vocab_size, self.embed_dim, self.hidden_dim,
            self.num_layers, self.dropout)

    def train(self, sequences: list[list[str]], epochs: int = 10,
              lr: float = 1e-3, batch_size: int = 32,
              max_seq_len: int = 50, verbose: bool = True) -> dict:
        """Train the language model on token sequences.

        Args:
            sequences: List of token sequences (e.g. from WM absorption)
            epochs: Training epochs
            lr: Learning rate
            batch_size: Batch size
            max_seq_len: Maximum sequence length (longer sequences get windowed)
            verbose: Print progress

        Returns:
            Training stats dict
        """
        if not self.token_to_id:
            self.build_vocab(sequences)

        if self.model is None:
            self._init_model()

        # Prepare training data: sequences with BOS/EOS
        train_seqs = []
        for seq in sequences:
            if len(seq) < 2:
                continue
            encoded = self._encode(seq)
            # Sliding window for long sequences
            if len(encoded) > max_seq_len:
                for start in range(0, len(encoded) - max_seq_len + 1, max_seq_len // 2):
                    window = encoded[start:start + max_seq_len]
                    train_seqs.append(window)
            else:
                train_seqs.append(encoded)

        if not train_seqs:
            return {"error": "no valid sequences"}

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        pad_id = self.token_to_id[self.PAD_TOKEN]

        total_loss = 0.0
        total_batches = 0

        self.model.train()
        for epoch in range(epochs):
            random.shuffle(train_seqs)
            epoch_loss = 0.0
            epoch_batches = 0

            for i in range(0, len(train_seqs), batch_size):
                batch = train_seqs[i:i + batch_size]

                # Pad to same length
                max_len = max(len(s) for s in batch)
                padded = [s + [pad_id] * (max_len - len(s)) for s in batch]
                x = torch.tensor(padded, dtype=torch.long)

                # Input: all but last token, Target: all but first token
                inp = x[:, :-1]
                tgt = x[:, 1:]

                logits, _ = self.model(inp)
                # Flatten for cross-entropy, ignore padding
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=pad_id)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_batches += 1

            avg_loss = epoch_loss / max(epoch_batches, 1)
            total_loss += epoch_loss
            total_batches += epoch_batches

            if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
                print(f"    Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}", flush=True)

        self._trained = True
        avg_total = total_loss / max(total_batches, 1)
        return {
            "epochs": epochs,
            "sequences": len(train_seqs),
            "vocab_size": len(self.token_to_id),
            "final_loss": avg_loss,
            "avg_loss": avg_total,
        }

    def generate(self, prompt_tokens: list[str],
                 max_tokens: int = 20,
                 temperature: float = 0.8,
                 top_k: int = 0,
                 repetition_penalty: float = 1.2) -> list[str]:
        """Generate text autoregressively from a prompt.

        Args:
            prompt_tokens: Starting tokens
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower = more deterministic)
            top_k: If > 0, only sample from top-k tokens
            repetition_penalty: Penalize tokens already generated (1.0 = no penalty)

        Returns:
            Full sequence (prompt + generated tokens)
        """
        if self.model is None or not self._trained:
            return prompt_tokens + ["[untrained]"]

        self.model.eval()
        eos_id = self.token_to_id[self.EOS_TOKEN]
        pad_id = self.token_to_id[self.PAD_TOKEN]
        unk_id = self.token_to_id[self.UNK_TOKEN]

        # Encode prompt
        ids = self._encode(prompt_tokens)
        if not ids:
            ids = [self.token_to_id[self.BOS_TOKEN]]

        generated_ids = list(ids)
        hidden = None

        # Feed prompt through model to build hidden state
        with torch.no_grad():
            prompt_tensor = torch.tensor([ids], dtype=torch.long)
            _, hidden = self.model(prompt_tensor, hidden)

        # Generate new tokens
        current_id = ids[-1]
        for _ in range(max_tokens):
            inp = torch.tensor([[current_id]], dtype=torch.long)
            with torch.no_grad():
                logits, hidden = self.model(inp, hidden)

            logits = logits[0, -1, :]  # (vocab_size,)

            # Suppress special tokens
            logits[pad_id] = float('-inf')
            logits[eos_id] = float('-inf')
            logits[unk_id] = float('-inf')

            # Repetition penalty
            if repetition_penalty != 1.0:
                for prev_id in set(generated_ids[-10:]):
                    logits[prev_id] /= repetition_penalty

            # Temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                topk_vals, topk_idx = torch.topk(logits, min(top_k, logits.size(-1)))
                mask = torch.full_like(logits, float('-inf'))
                mask.scatter_(0, topk_idx, topk_vals)
                logits = mask

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()

            if next_id == eos_id:
                break

            generated_ids.append(next_id)
            current_id = next_id

        return self._decode(generated_ids)

    def perplexity(self, sequences: list[list[str]]) -> float:
        """Compute perplexity on a set of sequences."""
        if self.model is None or not self._trained:
            return float('inf')

        self.model.eval()
        pad_id = self.token_to_id[self.PAD_TOKEN]
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for seq in sequences:
                if len(seq) < 2:
                    continue
                ids = self._encode(seq)
                x = torch.tensor([ids], dtype=torch.long)
                inp = x[:, :-1]
                tgt = x[:, 1:]
                logits, _ = self.model(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=pad_id,
                    reduction='sum')
                total_loss += loss.item()
                total_tokens += (tgt != pad_id).sum().item()

        if total_tokens == 0:
            return float('inf')
        import math
        return math.exp(total_loss / total_tokens)

    def state_dict(self) -> dict:
        """Save tool state for checkpointing."""
        return {
            "token_to_id": self.token_to_id,
            "id_to_token": self.id_to_token,
            "model_state": self.model.state_dict() if self.model else None,
            "config": {
                "embed_dim": self.embed_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
            },
            "trained": self._trained,
        }

    def load_state_dict(self, state: dict) -> None:
        """Load tool state from checkpoint."""
        self.token_to_id = state["token_to_id"]
        self.id_to_token = {int(k): v for k, v in state["id_to_token"].items()}
        cfg = state.get("config", {})
        self.embed_dim = cfg.get("embed_dim", self.embed_dim)
        self.hidden_dim = cfg.get("hidden_dim", self.hidden_dim)
        self.num_layers = cfg.get("num_layers", self.num_layers)
        self.dropout = cfg.get("dropout", self.dropout)
        self._trained = state.get("trained", False)

        if state.get("model_state"):
            self._init_model()
            self.model.load_state_dict(state["model_state"])
