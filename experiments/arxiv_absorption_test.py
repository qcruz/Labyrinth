"""
arXiv Abstract Absorption — P5 Training Data Pipeline.

Fetches open-access arXiv abstracts via the public API, tokenizes them,
absorbs into WM via observe_sequence(), and tests knowledge retention.

This is the first step toward scientific paper absorption — testing whether
domain-specific vocabulary and complex relational structures survive in
the token co-occurrence graph.

Protocol:
  1. Fetch N abstracts from a topic category
  2. Absorb into WM via sliding-window observe_sequence()
  3. Test retrieval: can the WM retrieve key terms from absorbed papers?
  4. Test dilution: does absorbing papers degrade factual knowledge?

Usage:
    python3 -m experiments.arxiv_absorption_test
    python3 -m experiments.arxiv_absorption_test --category cs.AI --max-papers 20
"""

import argparse
import os
import random
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library
from src.environments.facts_qa import FactsQAEnv


def fetch_arxiv_abstracts(category: str = "cs.AI", max_results: int = 10,
                          cache_dir: str = "/tmp") -> list[dict]:
    """Fetch abstracts from arXiv API.

    Returns list of {title, abstract, authors, id}.
    """
    cache_file = os.path.join(cache_dir, f"arxiv_{category}_{max_results}.xml")

    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            xml_data = f.read()
    else:
        url = (f"http://export.arxiv.org/api/query?"
               f"search_query=cat:{category}&start=0&max_results={max_results}"
               f"&sortBy=submittedDate&sortOrder=descending")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                xml_data = resp.read().decode("utf-8")
        except Exception as e:
            print(f"  arXiv fetch failed: {e}")
            # Try curl fallback
            import subprocess
            result = subprocess.run(
                ["curl", "-s", "-L", url],
                capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                print(f"  curl fallback also failed")
                return []
            xml_data = result.stdout

        with open(cache_file, "w") as f:
            f.write(xml_data)

    # Parse Atom XML
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_data)
    papers = []

    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        abstract_el = entry.find("atom:summary", ns)
        id_el = entry.find("atom:id", ns)

        if title_el is None or abstract_el is None:
            continue

        title = " ".join(title_el.text.strip().split())
        abstract = " ".join(abstract_el.text.strip().split())
        paper_id = id_el.text.strip() if id_el is not None else ""

        authors = []
        for author in entry.findall("atom:author", ns):
            name_el = author.find("atom:name", ns)
            if name_el is not None:
                authors.append(name_el.text.strip())

        papers.append({
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "id": paper_id,
        })

    return papers


def tokenize_text(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return [t for t in text.split() if t and len(t) > 1]


def build_absorption_sequences(papers: list[dict],
                                max_seq_len: int = 10) -> list[list[str]]:
    """Build WM absorption sequences from paper abstracts."""
    sequences = []

    for paper in papers:
        # Tokenize abstract
        tokens = tokenize_text(paper["abstract"])
        title_tokens = tokenize_text(paper["title"])

        # Sliding windows over abstract
        for i in range(0, len(tokens) - 2, max_seq_len // 2):
            window = tokens[i:i + max_seq_len]
            if len(window) >= 3:
                sequences.append(window)

        # Title as standalone sequence
        if len(title_tokens) >= 2:
            sequences.append(title_tokens[:max_seq_len])

        # Source-tagged: [arxiv, first_title_word, ...abstract_tokens...]
        if title_tokens:
            tag = ["arxiv", title_tokens[0]]
            sequences.append(tag + tokens[:max_seq_len - 2])

    return sequences


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript = []
    def log(msg=""):
        print(msg, flush=True)
        transcript.append(msg)

    log("=" * 65)
    log("  ARXIV ABSTRACT ABSORPTION — P5 Training Data Pipeline")
    log("=" * 65)

    # ── Fetch papers ──
    log(f"\n  Fetching {args.max_papers} papers from {args.category}...")
    papers = fetch_arxiv_abstracts(args.category, args.max_papers)
    if not papers:
        log("  No papers fetched. Exiting.")
        return

    log(f"  Fetched {len(papers)} papers")
    for i, p in enumerate(papers[:5]):
        log(f"    {i+1}. {p['title'][:60]}...")

    # Tokenize and build sequences
    sequences = build_absorption_sequences(papers)
    all_tokens = set()
    for seq in sequences:
        all_tokens.update(seq)

    total_abstract_tokens = sum(len(tokenize_text(p["abstract"])) for p in papers)
    log(f"\n  Corpus stats:")
    log(f"    Papers: {len(papers)}")
    log(f"    Total abstract tokens: {total_abstract_tokens}")
    log(f"    Unique tokens: {len(all_tokens)}")
    log(f"    Absorption sequences: {len(sequences)}")

    # ── Baseline: facts-only WM ──
    log(f"\n{'─' * 65}")
    log("  BASELINE: Facts-only WM")
    log(f"{'─' * 65}")

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)
    diag_pre = wm.get_diagnostics()
    log(f"  WM: {diag_pre['total_nodes']} nodes, {diag_pre['total_edges']} edges")

    # Train and eval on FactsQA (baseline)
    env = FactsQAEnv(difficulty=1)
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    opt = torch.optim.Adam(an.parameters(), lr=3e-4)

    for _ in range(args.train // 5):
        all_s, all_a, all_lp, all_adv, all_ret = [], [], [], [], []
        for _ in range(5):
            env.reset(); wm.reset_memory()
            states, actions, lps, vals, rews = [], [], [], [], []
            done = False
            while not done:
                tk = env.get_problem_tokens()
                wm.observe_tokens(tk, read_only=True)
                s = wm.get_compact_state_tensor(
                    env.get_option_tokens(),
                    context_tokens=env.get_context_tokens())
                with torch.no_grad():
                    lo, v = an(s)
                    p = F.softmax(lo, -1)
                    d = torch.distributions.Categorical(p)
                    a = d.sample()
                states.append(s.clone()); actions.append(a.item())
                lps.append(d.log_prob(a).item()); vals.append(v.item())
                _, r, done, info = env.step(a.item()); rews.append(r)
            if not rews: continue
            gae, nv = 0.0, 0.0; advs, rets = [], []
            for t in reversed(range(len(rews))):
                delta = rews[t] + 0.99*nv - vals[t]
                gae = delta + 0.99*0.95*gae
                advs.insert(0, gae); rets.insert(0, gae + vals[t]); nv = vals[t]
            all_s.extend(states); all_a.extend(actions); all_lp.extend(lps)
            all_adv.extend(advs); all_ret.extend(rets)
        if not all_s: continue
        st = torch.stack(all_s); at = torch.tensor(all_a, dtype=torch.long)
        olp = torch.tensor(all_lp); advt = torch.tensor(all_adv); rt = torch.tensor(all_ret)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)
        for _ in range(4):
            lo, v = an(st); p = F.softmax(lo, -1); d = torch.distributions.Categorical(p)
            nlp = d.log_prob(at); ent = d.entropy().mean(); ratio = torch.exp(nlp - olp)
            loss = (-torch.min(ratio*advt, torch.clamp(ratio,0.8,1.2)*advt).mean()
                    + 0.5*F.smooth_l1_loss(v,rt) - 0.05*ent)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5); opt.step()

    # Eval baseline
    correct = total = 0
    for _ in range(args.eval):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tk = env.get_problem_tokens()
            wm.observe_tokens(tk, read_only=True)
            s = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                lo, _ = an(s); a = lo.argmax().item()
            _, _, done, info = env.step(a); total += 1
            if info.get("correct"): correct += 1
    facts_pre = correct / max(total, 1)
    log(f"  FactsQA baseline: {facts_pre:.1%}")

    # ── Absorb arXiv papers ──
    log(f"\n{'─' * 65}")
    log("  ABSORBING arXiv PAPERS")
    log(f"{'─' * 65}")

    for rep in range(3):
        batch = list(sequences)
        random.shuffle(batch)
        for seq in batch:
            wm.observe_sequence(seq)

    diag_post = wm.get_diagnostics()
    log(f"  WM after absorption: {diag_post['total_nodes']} nodes, "
        f"{diag_post['total_edges']} edges")
    log(f"  Growth: +{diag_post['total_nodes'] - diag_pre['total_nodes']} nodes, "
        f"+{diag_post['total_edges'] - diag_pre['total_edges']} edges")

    # ── Dilution check ──
    log(f"\n{'─' * 65}")
    log("  DILUTION CHECK (FactsQA after absorption)")
    log(f"{'─' * 65}")

    correct = total = 0
    for _ in range(args.eval):
        env.reset(); wm.reset_memory(); done = False
        while not done:
            tk = env.get_problem_tokens()
            wm.observe_tokens(tk, read_only=True)
            s = wm.get_compact_state_tensor(
                env.get_option_tokens(),
                context_tokens=env.get_context_tokens())
            with torch.no_grad():
                lo, _ = an(s); a = lo.argmax().item()
            _, _, done, info = env.step(a); total += 1
            if info.get("correct"): correct += 1
    facts_post = correct / max(total, 1)
    dilution = facts_pre - facts_post
    log(f"  FactsQA after absorption: {facts_post:.1%} (was {facts_pre:.1%}, "
        f"dilution {dilution:+.1%})")

    # ── Retrieval check ──
    log(f"\n{'─' * 65}")
    log("  RETRIEVAL CHECK (arXiv knowledge)")
    log(f"{'─' * 65}")

    # Pick some key terms from absorbed papers and check pivot retrieval
    test_queries = []
    for p in papers[:5]:
        tokens = tokenize_text(p["title"])
        if len(tokens) >= 2:
            test_queries.append((tokens[:2], p["title"][:50]))

    retrieval_count = 0
    for query, desc in test_queries:
        wm.reset_memory()
        wm.observe_tokens(query + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(query, k=5)
        count = len(pivots)
        retrieval_count += min(count, 1)
        pivot_str = ", ".join(f"{t}" for t, _ in pivots[:3]) if pivots else "(none)"
        log(f"  {desc}: {pivot_str}")

    log(f"\n  Retrieval: {retrieval_count}/{len(test_queries)} queries returned pivots")

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  ARXIV ABSORPTION SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Papers absorbed':<30} {len(papers):>10}")
    log(f"  {'Unique tokens':<30} {len(all_tokens):>10}")
    log(f"  {'Sequences':<30} {len(sequences):>10}")
    log(f"  {'WM nodes (pre)':<30} {diag_pre['total_nodes']:>10}")
    log(f"  {'WM nodes (post)':<30} {diag_post['total_nodes']:>10}")
    log(f"  {'Node growth':<30} {diag_post['total_nodes']-diag_pre['total_nodes']:>+10}")
    log(f"  {'FactsQA (pre)':<30} {facts_pre:>9.1%}")
    log(f"  {'FactsQA (post)':<30} {facts_post:>9.1%}")
    log(f"  {'Dilution':<30} {dilution:>+9.1%}")
    log(f"  {'Retrieval rate':<30} {retrieval_count}/{len(test_queries):>8}")

    if dilution <= 0.05:
        log(f"\n  Zero/minimal dilution — arXiv absorption is safe")
    else:
        log(f"\n  Dilution detected: {dilution:+.1%}")

    log(f"\n{'=' * 65}")

    # Save transcript
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)
    text = "\n".join(transcript)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(transcript_dir, "latest_arxiv.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(transcript_dir, f"arxiv_{ts}.txt"), "w") as f:
        f.write(text)
    log(f"  Transcript saved to experiments/transcripts/latest_arxiv.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default="cs.AI")
    parser.add_argument("--max-papers", type=int, default=10)
    parser.add_argument("--train", type=int, default=200)
    parser.add_argument("--eval", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
