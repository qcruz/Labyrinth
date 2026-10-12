"""
Chat unknown-topic diagnostic — P3 investigation.

Tests how the chat system handles known vs unknown queries.
Prints match scores and response quality to identify where
unknown detection fails.

Usage:
    python3 -m experiments.chat_unknown_diagnostic
"""

import random
import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.conversation_generator import conversation_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library
from collections import Counter


def build_wm():
    random.seed(42)
    torch.manual_seed(42)
    math_data = list(starter_library("standard"))
    facts_data = list(facts_starter_library("standard"))
    text_data = list(text_starter_library("standard"))
    conv_data = list(conversation_starter_library("standard"))
    topic_data = list(topic_continuation_starter_library("standard"))
    gen_data = list(text_generation_starter_library("comprehensive"))
    all_data = math_data + facts_data + text_data + conv_data + topic_data + gen_data
    random.shuffle(all_data)
    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    return wm


def tokenize(text: str) -> list[str]:
    tokens = text.strip().split()
    result = []
    for t in tokens:
        clean = t.strip(".,!?;:'\"")
        if not clean:
            continue
        if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
            result.append(clean[:-1])
        else:
            result.append(clean)
    return result


def diagnose_query(wm, query_text: str):
    """Detailed diagnostic for a single query."""
    query_tokens = tokenize(query_text)
    query_ids = [wm.vocab[t] for t in query_tokens if t in wm.vocab]
    unknown_tokens = [t for t in query_tokens if t not in wm.vocab]

    print(f"\n  Query: \"{query_text}\"")
    print(f"    Tokens: {query_tokens}")
    print(f"    In vocab: {[t for t in query_tokens if t in wm.vocab]}")
    print(f"    Unknown: {unknown_tokens}")

    # Find REPLY sequences
    reply_id = wm.vocab.get("REPLY")
    if reply_id is None:
        print(f"    No REPLY token in WM!")
        return

    reply_seqs = set()
    for (tid, pos), seq_set in wm._token_pos_sequences.items():
        if tid == reply_id:
            reply_seqs |= seq_set

    print(f"    Total REPLY sequences in WM: {len(reply_seqs)}")

    # Noise filter
    noise_words = {"what", "is", "the", "a", "an", "are", "of", "to", "in",
                   "and", "or", "how", "does", "do", "who", "where", "which",
                   "can", "you", "me", "it", "that", "this", "my", "your",
                   "tell", "about", "explain", "describe", "give", "show",
                   "please", "could", "would", "should", "have", "has", "had",
                   "been", "being", "was", "were", "will", "shall", "may",
                   "might", "must", "need", "want", "like", "know", "think",
                   "say", "said", "get", "got", "make", "made", "go", "went",
                   "for", "with", "from", "by", "at", "on", "up", "out",
                   "not", "no", "yes", "so", "but", "if", "then", "than",
                   "just", "also", "very", "much", "more", "most", "some",
                   "any", "all", "each", "every", "both", "few", "many"}
    noise_ids = set()
    for nw in noise_words:
        nid = wm.vocab.get(nw)
        if nid is not None:
            noise_ids.add(nid)

    content_ids = [qid for qid in query_ids if qid not in noise_ids]
    content_tokens = [t for t in query_tokens if t in wm.vocab and t not in noise_words]
    print(f"    Content tokens: {content_tokens} ({len(content_ids)} ids)")

    if not content_ids:
        print(f"    -> No content tokens in vocab. Would return empty.")
        return

    # Score sequences
    seq_scores = Counter()
    for qid in query_ids:
        weight = 3 if qid in content_ids else 1
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if tid == qid:
                matching = seq_set & reply_seqs
                for sid in matching:
                    seq_scores[sid] += weight

    if not seq_scores:
        print(f"    -> No matching REPLY sequences.")
        return

    best_score = seq_scores.most_common(1)[0][1]
    min_score = max(3, len(content_ids) * 3)
    print(f"    Best score: {best_score}, min required: {min_score}")
    passes_filter = best_score >= min_score
    print(f"    Passes filter: {passes_filter}")

    # Show top matches
    id_to_token = {v: k for k, v in wm.vocab.items()}
    print(f"    Top matches:")
    for seq_id, score in seq_scores.most_common(5):
        seq_tokens_list = []
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if seq_id in seq_set:
                seq_tokens_list.append((pos, tid))
        seq_tokens_list.sort()
        full_seq = [id_to_token.get(tid, "?") for _, tid in seq_tokens_list]
        seq_str = " ".join(full_seq)
        if len(seq_str) > 80:
            seq_str = seq_str[:77] + "..."
        print(f"      score={score:>3}: {seq_str}")

    # What would the chat return?
    if passes_filter:
        for seq_id, score in seq_scores.most_common(1):
            seq_tokens_list = []
            for (tid, pos), seq_set in wm._token_pos_sequences.items():
                if seq_id in seq_set:
                    seq_tokens_list.append((pos, tid))
            seq_tokens_list.sort()
            full_seq = [id_to_token.get(tid, "?") for _, tid in seq_tokens_list]
            if "REPLY" in full_seq:
                reply_idx = full_seq.index("REPLY")
                response = full_seq[reply_idx + 1:]
                print(f"    -> Would respond: \"{' '.join(response)}\"")
    else:
        print(f"    -> Would fall through to token retrieval or 'I don't know'")


def main():
    print("=" * 65)
    print("  CHAT UNKNOWN-TOPIC DIAGNOSTIC")
    print("=" * 65)

    wm = build_wm()
    diag = wm.get_diagnostics()
    print(f"\n  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")

    # Known topics (should match well)
    known_queries = [
        "what is the capital of France",
        "tell me about Japan",
        "cat is_a",
        "what is the largest planet",
        "hello",
    ]

    # Unknown topics (should NOT match)
    unknown_queries = [
        "what is quantum entanglement",
        "tell me about cryptocurrency",
        "how does a nuclear reactor work",
        "what is the population of Mars",
        "explain machine learning",
        "who invented the telephone",
        "what is dark matter",
        "tell me about blockchain",
    ]

    print("\n  === KNOWN TOPICS (should match) ===")
    for q in known_queries:
        diagnose_query(wm, q)

    print(f"\n\n  === UNKNOWN TOPICS (should NOT match) ===")
    for q in unknown_queries:
        diagnose_query(wm, q)

    print(f"\n{'=' * 65}")


if __name__ == "__main__":
    main()
