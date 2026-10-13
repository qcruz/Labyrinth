"""
Shakespeare Corpus Absorption — P5 Training Data Expansion.

Downloads a Shakespeare play from Project Gutenberg, tokenizes it into
sequences suitable for observe_sequence(), absorbs into the WM, and
measures graph growth and style preservation.

Tests:
  1. WM graph growth from literary text absorption
  2. Style signal preservation — can the AN distinguish Shakespeare
     from general knowledge responses?
  3. Vocabulary and structural metrics post-absorption

Usage:
    python3 -m experiments.shakespeare_absorption
    python3 -m experiments.shakespeare_absorption --reps 3 --play hamlet
"""

import argparse
import os
import re
import random
import sys
import urllib.request
import torch
import torch.nn.functional as F
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators.facts_generator import facts_starter_library


# ── Play catalog ──

PLAYS = {
    "romeo": ("Romeo and Juliet", "https://www.gutenberg.org/cache/epub/1513/pg1513.txt"),
    "hamlet": ("Hamlet", "https://www.gutenberg.org/cache/epub/1524/pg1524.txt"),
    "macbeth": ("Macbeth", "https://www.gutenberg.org/cache/epub/1533/pg1533.txt"),
    "midsummer": ("A Midsummer Night's Dream", "https://www.gutenberg.org/cache/epub/1514/pg1514.txt"),
}


def download_play(play_key: str, cache_dir: str = "/tmp") -> str:
    """Download play text, cache locally. Falls back to curl on SSL errors."""
    title, url = PLAYS[play_key]
    cache_path = os.path.join(cache_dir, f"gutenberg_{play_key}.txt")

    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return f.read()

    print(f"  Downloading {title} from Project Gutenberg...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Labyrinth/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        # Fallback: use curl (handles SSL certs better on some systems)
        import subprocess
        result = subprocess.run(
            ["curl", "-s", "-L", url],
            capture_output=True, text=True, timeout=30)
        text = result.stdout

    with open(cache_path, "w") as f:
        f.write(text)

    return text


def extract_play_body(raw_text: str) -> str:
    """Strip Gutenberg header/footer, return just the play text."""
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    start = raw_text.find(start_marker)
    if start != -1:
        start = raw_text.index("\n", start) + 1
    else:
        start = 0

    end = raw_text.find(end_marker)
    if end == -1:
        end = len(raw_text)

    return raw_text[start:end].strip()


def tokenize_simple(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for WM absorption."""
    # Lowercase, split on whitespace, strip punctuation but keep apostrophes
    text = text.lower()
    # Replace common punctuation with spaces (keep apostrophes for contractions)
    text = re.sub(r"[^\w\s']", " ", text)
    # Split and filter
    tokens = [t.strip("'") for t in text.split() if t.strip("'")]
    return tokens


def parse_dialogue(play_text: str) -> list[dict]:
    """Parse play into dialogue entries: speaker + lines.

    Returns list of {speaker, text, tokens}.
    """
    lines = play_text.split("\n")
    dialogues = []
    current_speaker = None
    current_lines = []

    # Speaker pattern: ALL CAPS name followed by period at start of line
    speaker_re = re.compile(r"^([A-Z][A-Z\s]+)\.\s*$")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Skip stage directions
        if line.startswith("[") or line.startswith("_["):
            continue
        if line.startswith("Enter ") or line.startswith("Exeunt") or line.startswith("Exit"):
            continue
        # Skip act/scene headers
        if line.startswith("ACT ") or line.startswith("SCENE "):
            continue

        match = speaker_re.match(line)
        if match:
            # Save previous speaker's dialogue
            if current_speaker and current_lines:
                text = " ".join(current_lines)
                tokens = tokenize_simple(text)
                if len(tokens) >= 3:
                    dialogues.append({
                        "speaker": current_speaker.strip().lower(),
                        "text": text,
                        "tokens": tokens,
                    })
            current_speaker = match.group(1)
            current_lines = []
        else:
            # Continuation of current speaker's lines
            if current_speaker:
                current_lines.append(line)

    # Don't forget last speaker
    if current_speaker and current_lines:
        text = " ".join(current_lines)
        tokens = tokenize_simple(text)
        if len(tokens) >= 3:
            dialogues.append({
                "speaker": current_speaker.strip().lower(),
                "text": text,
                "tokens": tokens,
            })

    return dialogues


def build_absorption_sequences(dialogues: list[dict],
                               max_seq_len: int = 12,
                               source_tag: str = "shakespeare") -> list[list[str]]:
    """Convert dialogue into WM-compatible sequences.

    Creates multiple sequence types:
    1. Raw sliding windows over dialogue tokens
    2. Speaker-tagged sequences: [source_tag, speaker, ...tokens...]
    3. REPLY-format for retrieval: [query_tokens, REPLY, response_tokens]
    """
    sequences = []

    for d in dialogues:
        tokens = d["tokens"]
        speaker = d["speaker"].replace(" ", "_")

        # Sliding windows over raw tokens
        for i in range(0, len(tokens) - 2, max_seq_len // 2):
            window = tokens[i:i + max_seq_len]
            if len(window) >= 3:
                sequences.append(window)

        # Source-tagged: [shakespeare, speaker, ...first N tokens...]
        tagged = [source_tag, speaker] + tokens[:max_seq_len - 2]
        sequences.append(tagged)

        # REPLY format for retrieval (first few tokens as query, rest as response)
        if len(tokens) >= 6:
            split = min(3, len(tokens) // 3)
            query = tokens[:split]
            response = tokens[split:split + max_seq_len]
            sequences.append(query + ["REPLY"] + response)

    return sequences


def make_wm_with_facts():
    """Create WM pre-loaded with general facts for comparison."""
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(facts_starter_library("standard"), verbose=False)
    return wm


def make_an(wm, num_actions=5):
    input_size = wm.compact_output_size(num_options=num_actions)
    splits = wm.compact_component_splits(num_options=num_actions)
    return TransformerActionNetwork(
        input_size=input_size, num_actions=num_actions,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)


def style_discrimination_test(wm, an, shakespeare_seqs, fact_seqs):
    """Test whether the AN can distinguish Shakespeare from factual text.

    Present pairs: one Shakespeare sequence, one factual sequence.
    See if WM signals differ systematically.
    """
    shak_scores = []
    fact_scores = []

    test_shak = random.sample(shakespeare_seqs, min(50, len(shakespeare_seqs)))
    test_fact = random.sample(fact_seqs, min(50, len(fact_seqs)))

    for seq in test_shak:
        if len(seq) < 3:
            continue
        wm.reset_memory()
        context = seq[:2]
        options = [seq[min(2, len(seq)-1)]]
        # Pad with random tokens for 5 options
        while len(options) < 5:
            options.append(f"pad_{len(options)}")
        option_tokens = [[t] for t in options]
        wm.observe_tokens(context + ["?"], read_only=True)
        state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
        # Measure blend signal (channel 0) for the correct option
        blend = state[0].item() if state.numel() > 0 else 0
        shak_scores.append(blend)

    for seq in test_fact:
        if len(seq) < 3:
            continue
        wm.reset_memory()
        context = seq[:2]
        options = [seq[min(2, len(seq)-1)]]
        while len(options) < 5:
            options.append(f"pad_{len(options)}")
        option_tokens = [[t] for t in options]
        wm.observe_tokens(context + ["?"], read_only=True)
        state = wm.get_compact_state_tensor(option_tokens, context_tokens=context)
        blend = state[0].item() if state.numel() > 0 else 0
        fact_scores.append(blend)

    avg_shak = sum(shak_scores) / max(len(shak_scores), 1)
    avg_fact = sum(fact_scores) / max(len(fact_scores), 1)

    return avg_shak, avg_fact


def main(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    transcript_lines = []
    def log(msg=""):
        print(msg)
        transcript_lines.append(msg)

    log("=" * 65)
    log("  SHAKESPEARE CORPUS ABSORPTION — P5 TRAINING DATA")
    log("=" * 65)

    # Download and parse
    raw = download_play(args.play)
    body = extract_play_body(raw)
    dialogues = parse_dialogue(body)

    log(f"\n  Play: {PLAYS[args.play][0]}")
    log(f"  Total dialogue entries: {len(dialogues)}")
    total_tokens = sum(len(d["tokens"]) for d in dialogues)
    log(f"  Total tokens: {total_tokens}")
    unique_tokens = len(set(t for d in dialogues for t in d["tokens"]))
    log(f"  Unique tokens: {unique_tokens}")

    # Speaker stats
    speakers = {}
    for d in dialogues:
        s = d["speaker"]
        speakers[s] = speakers.get(s, 0) + len(d["tokens"])
    top_speakers = sorted(speakers.items(), key=lambda x: -x[1])[:10]
    log(f"\n  Top speakers by token count:")
    for name, count in top_speakers:
        log(f"    {name:<20} {count:>5} tokens")

    # Build absorption sequences
    sequences = build_absorption_sequences(dialogues, source_tag="shakespeare")
    log(f"\n  Absorption sequences: {len(sequences)}")
    log(f"  Avg sequence length: {sum(len(s) for s in sequences) / len(sequences):.1f}")

    # ── Phase 1: Baseline WM (facts only) ──
    log(f"\n{'─' * 65}")
    log("  PHASE 1: BASELINE WM (facts only)")
    log(f"{'─' * 65}")

    wm = make_wm_with_facts()
    diag_pre = wm.get_diagnostics()
    log(f"  Nodes: {diag_pre['total_nodes']}")
    log(f"  Edges: {diag_pre['total_edges']}")
    log(f"  Vocab: {diag_pre.get('vocab_size', len(wm.vocab))}")

    # ── Phase 2: Absorb Shakespeare ──
    log(f"\n{'─' * 65}")
    log(f"  PHASE 2: ABSORB SHAKESPEARE ({args.reps}x repetitions)")
    log(f"{'─' * 65}")

    for rep in range(args.reps):
        batch = list(sequences)
        random.shuffle(batch)
        for seq in batch:
            wm.observe_sequence(seq)

    diag_post = wm.get_diagnostics()
    log(f"  Nodes: {diag_pre['total_nodes']} -> {diag_post['total_nodes']} "
        f"(+{diag_post['total_nodes'] - diag_pre['total_nodes']})")
    log(f"  Edges: {diag_pre['total_edges']} -> {diag_post['total_edges']} "
        f"(+{diag_post['total_edges'] - diag_pre['total_edges']})")
    vocab_pre = diag_pre.get('vocab_size', len(wm.vocab))
    vocab_post = diag_post.get('vocab_size', len(wm.vocab))
    log(f"  Vocab: {vocab_pre} -> {vocab_post} (+{vocab_post - vocab_pre})")

    # ── Phase 3: Retrieval test ──
    log(f"\n{'─' * 65}")
    log("  PHASE 3: RETRIEVAL TEST")
    log(f"{'─' * 65}")

    # Can we retrieve Shakespeare-specific content?
    test_queries = [
        (["romeo", "REPLY"], "Test: 'romeo REPLY' — retrieves Romeo's lines"),
        (["juliet", "REPLY"], "Test: 'juliet REPLY' — retrieves Juliet's lines"),
        (["shakespeare", "romeo"], "Test: 'shakespeare romeo' — source-tagged"),
        (["love", "REPLY"], "Test: 'love REPLY' — thematic retrieval"),
        (["death", "REPLY"], "Test: 'death REPLY' — thematic retrieval"),
    ]

    for query_tokens, description in test_queries:
        wm.reset_memory()
        wm.observe_tokens(query_tokens + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(query_tokens, k=8)
        pivot_str = ", ".join(f"{t}({s:.2f})" for t, s in pivots[:5])
        log(f"  {description}")
        log(f"    Pivots: {pivot_str if pivot_str else '(none)'}")

    # ── Phase 4: Style signal test ──
    log(f"\n{'─' * 65}")
    log("  PHASE 4: STYLE SIGNAL DISCRIMINATION")
    log(f"{'─' * 65}")

    fact_seqs = facts_starter_library("standard")
    shak_avg, fact_avg = style_discrimination_test(wm, make_an(wm), sequences, fact_seqs)
    log(f"  Avg blend signal (Shakespeare): {shak_avg:.4f}")
    log(f"  Avg blend signal (Facts):       {fact_avg:.4f}")
    log(f"  Signal difference:              {shak_avg - fact_avg:+.4f}")
    if abs(shak_avg - fact_avg) > 0.01:
        log(f"  -> Distinguishable signal — style patterns preserved in WM")
    else:
        log(f"  -> Signals similar — WM may not preserve style distinctly")

    # ── Phase 5: Cross-contamination check ──
    log(f"\n{'─' * 65}")
    log("  PHASE 5: CROSS-CONTAMINATION CHECK")
    log(f"{'─' * 65}")

    # Do facts still work after Shakespeare absorption?
    fact_queries = [
        (["France", "has_capital"], "Paris"),
        (["Japan", "is_in"], "Asia"),
        (["cat", "is_a"], "mammal"),
        (["oxygen", "has_symbol"], "O"),
    ]

    correct = 0
    for context, expected in fact_queries:
        wm.reset_memory()
        wm.observe_tokens(context + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(context, k=5)
        top = pivots[0][0] if pivots else "(none)"
        is_correct = top == expected
        correct += int(is_correct)
        mark = "ok" if is_correct else "WRONG"
        log(f"  {' '.join(context)} ? -> {top} (expected {expected}) [{mark}]")

    log(f"  Fact retrieval: {correct}/{len(fact_queries)} correct")
    if correct == len(fact_queries):
        log(f"  -> Zero dilution — facts intact after Shakespeare absorption")
    else:
        log(f"  -> Some dilution detected")

    # ── Phase 6: Sample Shakespeare retrieval ──
    log(f"\n{'─' * 65}")
    log("  PHASE 6: SAMPLE SHAKESPEARE RETRIEVALS")
    log(f"{'─' * 65}")

    # Pick random Shakespeare dialogue entries and see what the WM retrieves
    sample_dialogues = random.sample(dialogues, min(10, len(dialogues)))
    for d in sample_dialogues:
        tokens = d["tokens"]
        if len(tokens) < 4:
            continue
        # Use first 2 tokens as query, see if rest is retrievable
        query = tokens[:2]
        wm.reset_memory()
        wm.observe_tokens(query + ["?"], read_only=True)
        pivots = wm.find_pivot_candidates(query, k=5)
        pivot_tokens = [t for t, _ in pivots]
        # Check how many of the actual next tokens appear in pivots
        actual_next = set(tokens[2:6])
        overlap = actual_next & set(pivot_tokens)
        log(f"  [{d['speaker']}] \"{' '.join(tokens[:6])}...\"")
        log(f"    Query: {query} -> Pivots: {pivot_tokens[:5]}")
        log(f"    Overlap with actual: {len(overlap)}/{len(actual_next)}")

    # ── Summary ──
    log(f"\n{'=' * 65}")
    log("  ABSORPTION SUMMARY")
    log(f"{'=' * 65}")
    log(f"  {'Metric':<32} {'Value':>10}")
    log(f"  {'─' * 44}")
    log(f"  {'Play':<32} {PLAYS[args.play][0]:>10}")
    log(f"  {'Dialogue entries':<32} {len(dialogues):>10}")
    log(f"  {'Total tokens absorbed':<32} {total_tokens:>10}")
    log(f"  {'Unique tokens':<32} {unique_tokens:>10}")
    log(f"  {'Sequences created':<32} {len(sequences):>10}")
    log(f"  {'WM nodes added':<32} {'+' + str(diag_post['total_nodes'] - diag_pre['total_nodes']):>10}")
    log(f"  {'WM edges added':<32} {'+' + str(diag_post['total_edges'] - diag_pre['total_edges']):>10}")
    log(f"  {'Fact dilution':<32} {correct}/{len(fact_queries):>9}")
    log(f"  {'Style signal gap':<32} {shak_avg - fact_avg:>+10.4f}")
    log(f"\n{'=' * 65}")

    # Save transcript
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_dir = os.path.join(os.path.dirname(__file__), "transcripts")
    os.makedirs(transcript_dir, exist_ok=True)

    transcript = "\n".join(transcript_lines)
    with open(os.path.join(transcript_dir, "latest_shakespeare.txt"), "w") as f:
        f.write(transcript)
    with open(os.path.join(transcript_dir, f"shakespeare_{ts}.txt"), "w") as f:
        f.write(transcript)
    print(f"\n  Transcript saved to experiments/transcripts/latest_shakespeare.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--play", type=str, default="romeo",
                        choices=list(PLAYS.keys()),
                        help="Which play to absorb")
    parser.add_argument("--reps", type=int, default=3,
                        help="Absorption repetitions")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
