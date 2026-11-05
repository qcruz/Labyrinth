"""
LogiQA 2.0 Loader — Parse and tokenize logic reasoning problems.

Loads the LogiQA 2.0 MRC dataset (15K+ expert-written logic questions)
and converts them into token sequences suitable for ControlEnv environments.

Source: https://github.com/csitfun/LogiQA2.0
License: CC BY-NC-SA 4.0

Data format (JSON lines):
  {"id": 4554, "answer": 0,
   "text": "A college will...",
   "question": "Which of the following...",
   "options": ["opt1", "opt2", "opt3", "opt4"],
   "type": {"Categorical Reasoning": true, ...}}

Tokenization: lowercase, split on whitespace, strip punctuation into
separate tokens. Long options get truncated to max_option_tokens.
"""

import json
import os
import re
import random
from typing import Iterator


DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "data", "logiqa2")


def _tokenize(text: str, max_tokens: int = 0) -> list[str]:
    """Tokenize text: lowercase, split words, separate punctuation."""
    text = text.lower().strip()
    # Split punctuation from words
    text = re.sub(r'([.,;:!?()"\'])', r' \1 ', text)
    # Collapse whitespace
    tokens = text.split()
    if max_tokens > 0:
        tokens = tokens[:max_tokens]
    return tokens


def _load_file(filename: str) -> list[dict]:
    """Load a LogiQA JSON lines file."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return []
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# Cache loaded data
_CACHE: dict[str, list[dict]] = {}


def load_logiqa(
    split: str = "train",
    max_context_tokens: int = 60,
    max_option_tokens: int = 20,
    max_total_tokens: int = 80,
) -> list[tuple[list[str], list[str], int]]:
    """Load and tokenize LogiQA problems.

    Args:
        split: "train", "dev", or "test"
        max_context_tokens: max tokens for passage + question combined
        max_option_tokens: max tokens per option
        max_total_tokens: skip problems exceeding this total

    Returns:
        List of (context_tokens, option_strings, correct_idx).
        context_tokens: tokenized passage + question
        option_strings: list of 4 option strings (space-joined tokens)
        correct_idx: index of correct option (0-3)
    """
    cache_key = f"{split}_{max_context_tokens}_{max_option_tokens}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    filename = {"train": "train.txt", "dev": "dev.txt", "test": "test.txt"}.get(split)
    if not filename:
        return []

    raw = _load_file(filename)
    problems = []

    for item in raw:
        text = item.get("text", "")
        question = item.get("question", "")
        options = item.get("options", [])
        answer = item.get("answer", 0)

        if len(options) != 4 or not text or not question:
            continue

        # Tokenize context (passage + question)
        ctx_tokens = _tokenize(text + " " + question, max_tokens=max_context_tokens)

        # Tokenize options
        opt_tokens = []
        skip = False
        for opt in options:
            tokens = _tokenize(opt, max_tokens=max_option_tokens)
            if not tokens:
                skip = True
                break
            opt_tokens.append(" ".join(tokens))
        if skip:
            continue

        # Check total length
        total = len(ctx_tokens) + sum(len(o.split()) for o in opt_tokens)
        if total > max_total_tokens:
            continue

        problems.append((ctx_tokens, opt_tokens, answer))

    _CACHE[cache_key] = problems
    return problems


def load_logiqa_by_difficulty(
    split: str = "train",
) -> dict[str, list[tuple[list[str], list[str], int]]]:
    """Load problems grouped by reasoning type for difficulty tiers.

    Returns dict with keys:
        "easy": shorter problems with single reasoning type
        "medium": medium-length, mixed reasoning
        "hard": longer problems, multiple reasoning types
    """
    raw = _load_file({"train": "train.txt", "dev": "dev.txt",
                       "test": "test.txt"}.get(split, "train.txt"))

    easy, medium, hard = [], [], []

    for item in raw:
        text = item.get("text", "")
        question = item.get("question", "")
        options = item.get("options", [])
        answer = item.get("answer", 0)
        types = item.get("type", {})

        if len(options) != 4 or not text:
            continue

        n_types = sum(1 for v in types.values() if v)
        text_len = len(text.split())

        # Classify difficulty
        if text_len <= 40 and n_types <= 2:
            tier = easy
            max_ctx, max_opt = 40, 15
        elif text_len <= 70 or n_types <= 3:
            tier = medium
            max_ctx, max_opt = 60, 20
        else:
            tier = hard
            max_ctx, max_opt = 80, 25

        ctx_tokens = _tokenize(text + " " + question, max_tokens=max_ctx)
        opt_tokens = []
        skip = False
        for opt in options:
            tokens = _tokenize(opt, max_tokens=max_opt)
            if not tokens:
                skip = True
                break
            opt_tokens.append(" ".join(tokens))
        if skip:
            continue

        tier.append((ctx_tokens, opt_tokens, answer))

    return {"easy": easy, "medium": medium, "hard": hard}


def logiqa_stream(split: str = "train",
                  max_context_tokens: int = 60,
                  max_option_tokens: int = 20) -> Iterator[tuple[list[str], list[str], int]]:
    """Infinite random stream of LogiQA problems."""
    problems = load_logiqa(split, max_context_tokens, max_option_tokens)
    if not problems:
        return
    while True:
        yield random.choice(problems)


def get_logiqa_stats() -> dict:
    """Return dataset statistics."""
    stats = {}
    for split in ["train", "dev", "test"]:
        raw = _load_file(f"{split}.txt")
        if raw:
            by_diff = load_logiqa_by_difficulty(split)
            stats[split] = {
                "total_raw": len(raw),
                "easy": len(by_diff["easy"]),
                "medium": len(by_diff["medium"]),
                "hard": len(by_diff["hard"]),
            }
    return stats
