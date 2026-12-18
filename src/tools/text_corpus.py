"""Corpus source counts and in-memory sequences for training.

An inventory-only corpus reuses existing GenTrain passages. Persistent sequence
arrays remain supported for projects with older corpus files.
"""
import json
import os
import re
import time
from typing import Optional

CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "text_corpus")
CORPUS_FILE = os.path.join(CORPUS_DIR, "corpus.json")


def _ensure_dir():
    os.makedirs(CORPUS_DIR, exist_ok=True)


def load_corpus() -> dict:
    """Load the persistent corpus from disk."""
    if not os.path.exists(CORPUS_FILE):
        return {"sequences": [], "sources": {}, "total_tokens": 0}
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    if corpus.get("inventory_only"):
        from src.tools.corpus_sources import sequences
        corpus["sequences"] = sequences(corpus)
        corpus["total_tokens"] = sum(map(len, corpus["sequences"]))
    return corpus


def save_corpus(corpus: dict) -> None:
    """Save the corpus to disk."""
    _ensure_dir()
    from src.utils.run_io import atomic_output
    if corpus.get("inventory_only"):
        corpus = dict(corpus, sequences=[], total_tokens=0)
    with atomic_output(CORPUS_FILE) as f:
        json.dump(corpus, f)


def tokenize_paragraph(text: str) -> list[str]:
    """Tokenize a paragraph into clean lowercase tokens."""
    text = text.lower()
    text = re.sub(r'[.!?]', ' . ', text)
    text = re.sub(r'[,;:]', ' ', text)
    text = re.sub(r'[()"\[\]{}]', ' ', text)
    text = re.sub(r"[''`]", '', text)
    text = re.sub(r'[-–—/]', ' ', text)

    keep_short = {"a", "i", ".", "is", "in", "on", "of", "to", "or", "an",
                  "no", "so", "do", "if", "as", "at", "by", "up", "it", "he",
                  "we", "be", "my"}
    tokens = []
    for t in text.split():
        t = re.sub(r'[^a-z0-9.]', '', t)
        if not t:
            continue
        if len(t) == 1 and t not in keep_short:
            continue
        tokens.append(t)
    return tokens


def add_text_to_corpus(text: str, source: str, corpus: Optional[dict] = None,
                       window_size: int = 25, stride: int = 8) -> dict:
    """Add raw text to the corpus using overlapping windows for training.

    Uses sliding windows over tokenized text to create many overlapping
    sequences, maximizing training signal per token of source text.
    """
    if corpus is None:
        corpus = load_corpus()

    # Tokenize entire text as one stream
    tokens = tokenize_paragraph(text)
    if len(tokens) < 5:
        return corpus

    new_seqs = 0

    # Sliding window over the full token stream
    if len(tokens) <= window_size:
        corpus["sequences"].append(tokens)
        corpus["total_tokens"] += len(tokens)
        new_seqs = 1
    else:
        for i in range(0, len(tokens) - window_size + 1, stride):
            window = tokens[i:i + window_size]
            corpus["sequences"].append(window)
            corpus["total_tokens"] += len(window)
            new_seqs += 1
        # Include tail if significant
        tail = tokens[-(window_size):]
        if len(tail) >= 10:
            corpus["sequences"].append(tail)
            corpus["total_tokens"] += len(tail)
            new_seqs += 1

    # Track source contributions
    if source not in corpus["sources"]:
        corpus["sources"][source] = 0
    corpus["sources"][source] += new_seqs

    return corpus


def add_llama_batch(num_samples: int = 50, corpus: Optional[dict] = None,
                    verbose: bool = True) -> dict:
    """Generate training text from Llama and add to corpus."""
    import urllib.request

    if corpus is None:
        corpus = load_corpus()

    topics = [
        "Explain how photosynthesis converts sunlight into energy for plants.",
        "Describe the structure and function of DNA in living organisms.",
        "Explain how gravity works according to Einstein's general relativity.",
        "Describe the process of evolution by natural selection.",
        "Explain the structure of an atom and its subatomic particles.",
        "Describe how the water cycle works on Earth.",
        "Explain how computers process and store information.",
        "Describe the planets and structure of our solar system.",
        "Explain how the human immune system fights disease.",
        "Describe the causes and events of the French Revolution.",
        "Explain how electricity is generated and transmitted to homes.",
        "Describe the biodiversity and ecology of ocean ecosystems.",
        "Explain the discovery and structure of DNA by Watson and Crick.",
        "Describe the main ideas of ancient Greek philosophy.",
        "Explain the causes and effects of climate change.",
        "Describe how different types of bridges are designed and built.",
        "Explain the life cycle of stars from birth to death.",
        "Describe the invention of the printing press and its impact.",
        "Explain how vaccines train the immune system to fight diseases.",
        "Describe the ecosystems and biodiversity of the Amazon rainforest.",
        "Explain the basic principles of quantum mechanics.",
        "Describe the cultural achievements of the Renaissance period.",
        "Explain how birds navigate during long distance migration.",
        "Describe the development of mathematics from ancient times to today.",
        "Explain how volcanoes form and how plate tectonics works.",
        "Describe the current state and future of artificial intelligence.",
        "Explain the structure and functions of the human brain.",
        "Describe the origins and principles of democracy.",
        "Explain how different musical instruments produce sound.",
        "Describe the organization of the periodic table of elements.",
        "Explain the history and future of space exploration.",
        "Describe how human languages change and evolve over time.",
        "Explain the key developments of the Industrial Revolution.",
        "Describe how different animals communicate with each other.",
        "Explain Charles Darwin's theory of evolution in detail.",
        "Describe how memory formation and retrieval works in the brain.",
        "Explain why biodiversity is important for ecosystem health.",
        "Describe the physics of sound waves and how we hear.",
        "Explain the achievements of ancient Egyptian civilization.",
        "Describe how the internet transmits data around the world.",
        "Explain the nitrogen cycle and its importance for life.",
        "Describe the history of medicine from ancient times to modern day.",
        "Explain how earthquakes occur and how they are measured.",
        "Describe the characteristics and habitats of different biomes.",
        "Explain how the human digestive system processes food.",
        "Describe the major events and impact of World War Two.",
        "Explain how telescopes work and what they have revealed.",
        "Describe the physics of light including reflection and refraction.",
        "Explain how rivers shape landscapes through erosion and deposition.",
        "Describe the development of writing systems throughout history.",
        "Explain the principles of thermodynamics and entropy.",
        "Describe how forests function as ecosystems.",
        "Explain the chemistry of chemical reactions and catalysts.",
        "Describe the social structure of ancient Rome.",
        "Explain how the moon affects tides on Earth.",
        "Describe the process of cellular respiration in living cells.",
        "Explain how weather patterns and storms form.",
        "Describe the major world religions and their core beliefs.",
        "Explain how nuclear energy works including fission and fusion.",
        "Describe the history and development of the English language.",
        "Explain how soil forms and why it is important for life.",
        "Describe the principles of aerodynamics and how planes fly.",
        "Explain the structure and function of the human heart.",
        "Describe the major philosophical traditions East and West.",
        "Explain how batteries store and release electrical energy.",
        "Describe the formation and types of rocks and minerals.",
        "Explain the concept of natural selection with examples.",
        "Describe the history of astronomy from ancient times to today.",
        "Explain how trade routes shaped the development of civilizations.",
        "Describe the structure and function of human cells.",
        "Explain the physics of magnetism and electromagnetic fields.",
        "Describe the causes and consequences of deforestation.",
        "Explain how the scientific method works with examples.",
        "Describe the achievements of the ancient Greek civilization.",
        "Explain how photovoltaic cells convert sunlight into electricity.",
        "Describe the structure and function of the human eye.",
        "Explain the concept of entropy and the arrow of time.",
        "Describe the history and impact of the printing revolution.",
        "Explain how coral reefs form and why they matter.",
        "Describe the development of transportation from horses to rockets.",
    ]

    samples = topics[:num_samples]
    added = 0

    for i, topic in enumerate(samples):
        try:
            data = json.dumps({
                'model': 'llama3.1',
                'prompt': topic,
                'stream': False,
                'options': {'temperature': 0.7, 'num_predict': 200}
            }).encode()
            req = urllib.request.Request('http://localhost:11434/api/generate',
                                         data=data,
                                         headers={'Content-Type': 'application/json'})
            resp = urllib.request.urlopen(req, timeout=120)
            text = json.loads(resp.read())['response'].strip()
            corpus = add_text_to_corpus(text, "llama", corpus)
            added += 1
        except Exception as e:
            if verbose:
                print(f"    [{i+1}] Failed: {e}", flush=True)

        if verbose and (i + 1) % 10 == 0:
            print(f"    [{i+1}/{len(samples)}] {added} generated", flush=True)

    return corpus


def add_wiki_batch(titles: list[str], corpus: Optional[dict] = None,
                   verbose: bool = True) -> dict:
    """Fetch Wikipedia articles and add to corpus."""
    from src.data_generators.wiki_crawler import fetch_article

    if corpus is None:
        corpus = load_corpus()

    fetched = 0
    for i, title in enumerate(titles):
        text = fetch_article(title, max_chars=15000)
        if text:
            corpus = add_text_to_corpus(text, "wikipedia", corpus)
            fetched += 1

        if verbose and (i + 1) % 20 == 0:
            print(f"    [{i+1}/{len(titles)}] {fetched} fetched", flush=True)

        time.sleep(0.2)

    return corpus


def add_math_batch(num_samples: int = 500, corpus: Optional[dict] = None,
                   verbose: bool = True) -> dict:
    """Generate algebraic and arithmetic sequences for the corpus.

    Produces pre-tokenized math sequences covering:
    - Basic arithmetic with solutions (7 + 3 = 10)
    - Two-step expressions (5 + 3 * 2 = 11)
    - Solve-for-x (x + 3 = 7 solve x = 4)
    - Quadratic factors ((x - 2)(x + 3) = x^2 + x - 6)
    - Percentage/fraction (25 percent of 80 = 20)
    - Systems of equations (x + y = 10 x - y = 4 x = 7 y = 3)
    - Expression simplification (3x + 2x = 5x)
    """
    import random

    if corpus is None:
        corpus = load_corpus()

    rng = random.Random(54321)
    generated = 0

    for _ in range(num_samples):
        ptype = rng.choice([
            "arithmetic", "two_step", "solve_x_add", "solve_x_mul",
            "quadratic", "percentage", "fraction", "system",
            "simplify", "distribute", "word_algebra",
        ])

        seq = _generate_math_sequence(ptype, rng)
        if seq and len(seq) >= 5:
            corpus["sequences"].append(seq)
            corpus["total_tokens"] += len(seq)
            generated += 1

    if "math_generated" not in corpus["sources"]:
        corpus["sources"]["math_generated"] = 0
    corpus["sources"]["math_generated"] += generated

    if verbose:
        print(f"  Math corpus: {generated} sequences generated", flush=True)

    return corpus


def _generate_math_sequence(ptype: str, rng) -> list[str]:
    """Generate a single math training sequence."""

    if ptype == "arithmetic":
        a = rng.randint(0, 50)
        b = rng.randint(0, 50)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        else:
            b = rng.randint(0, 12)
            r = a * b
        return [str(a), op, str(b), "=", str(r)]

    elif ptype == "two_step":
        a = rng.randint(1, 20)
        b = rng.randint(1, 15)
        c = rng.randint(1, 10)
        op1 = rng.choice(["+", "-", "*"])
        op2 = rng.choice(["+", "-"])
        if op1 == "+":
            mid = a + b
        elif op1 == "-":
            mid = a - b
        else:
            mid = a * b
        r = mid + c if op2 == "+" else mid - c
        return [str(a), op1, str(b), op2, str(c), "=", str(r)]

    elif ptype == "solve_x_add":
        x = rng.randint(1, 30)
        b = rng.randint(1, 20)
        op = rng.choice(["+", "-"])
        if op == "+":
            r = x + b
        else:
            r = x - b
        return ["x", op, str(b), "=", str(r), "solve", "x", "=", str(x)]

    elif ptype == "solve_x_mul":
        x = rng.randint(1, 15)
        b = rng.randint(2, 10)
        r = x * b
        return [str(b), "*", "x", "=", str(r), "solve", "x", "=", str(x)]

    elif ptype == "quadratic":
        # (x + a)(x + b) = x^2 + (a+b)x + ab
        a = rng.randint(-8, 8)
        b = rng.randint(-8, 8)
        s = a + b  # coefficient of x
        p = a * b  # constant term
        # Represent as factored → expanded
        a_sign = "+" if a >= 0 else "-"
        b_sign = "+" if b >= 0 else "-"
        s_sign = "+" if s >= 0 else "-"
        p_sign = "+" if p >= 0 else "-"
        return ["x", a_sign, str(abs(a)), "times", "x", b_sign, str(abs(b)),
                "=", "x^2", s_sign, str(abs(s)), "x", p_sign, str(abs(p))]

    elif ptype == "percentage":
        whole = rng.choice([10, 20, 25, 40, 50, 80, 100, 200, 500])
        pct = rng.choice([10, 20, 25, 30, 40, 50, 75, 100])
        answer = whole * pct // 100
        return [str(pct), "percent", "of", str(whole), "=", str(answer)]

    elif ptype == "fraction":
        num = rng.randint(1, 5)
        den = rng.choice([2, 3, 4, 5, 6, 8, 10])
        whole = den * rng.randint(2, 10)
        answer = whole * num // den
        return [str(num), "/", str(den), "of", str(whole), "=", str(answer)]

    elif ptype == "system":
        # x + y = s, x - y = d → x = (s+d)/2, y = (s-d)/2
        x = rng.randint(1, 15)
        y = rng.randint(1, 15)
        s = x + y
        d = x - y
        return ["x", "+", "y", "=", str(s), "x", "-", "y", "=", str(d),
                "solve", "x", "=", str(x), "y", "=", str(y)]

    elif ptype == "simplify":
        # ax + bx = (a+b)x
        a = rng.randint(1, 10)
        b = rng.randint(1, 10)
        r = a + b
        return [str(a), "x", "+", str(b), "x", "=", str(r), "x"]

    elif ptype == "distribute":
        # a(x + b) = ax + ab
        a = rng.randint(2, 8)
        b = rng.randint(1, 10)
        ab = a * b
        return [str(a), "times", "x", "+", str(b), "=", str(a), "x", "+", str(ab)]

    elif ptype == "word_algebra":
        x = rng.randint(2, 20)
        b = rng.randint(1, 10)
        total = x + b
        templates = [
            ["a", "number", "plus", str(b), "equals", str(total),
             "the", "number", "is", str(x)],
            ["twice", "a", "number", "is", str(x * 2),
             "the", "number", "is", str(x)],
            [str(b), "less", "than", "a", "number", "is", str(x - b),
             "the", "number", "is", str(x)],
        ]
        return rng.choice(templates)

    return []


def corpus_stats(corpus: Optional[dict] = None) -> dict:
    """Get statistics about the corpus."""
    if corpus is None:
        corpus = load_corpus()

    seqs = corpus["sequences"]
    total_tokens = sum(len(s) for s in seqs)
    all_tokens = set()
    for s in seqs:
        all_tokens.update(s)

    return {
        "sequences": len(seqs),
        "total_tokens": total_tokens,
        "unique_tokens": len(all_tokens),
        "avg_seq_len": total_tokens / max(len(seqs), 1),
        "sources": corpus.get("sources", {}),
    }
