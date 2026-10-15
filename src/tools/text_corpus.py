"""
Text Corpus — Persistent, growing training data for the TextGen tool.

Accumulates text data from multiple sources (Llama, Wikipedia, etc.)
and saves to disk. Each session can add more data. The corpus grows
over time, improving TextGen quality with each training run.

Storage: data/text_corpus/corpus.json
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
        return json.load(f)


def save_corpus(corpus: dict) -> None:
    """Save the corpus to disk."""
    _ensure_dir()
    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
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
