"""
Labyrinth Chat — Interactive conversational prototype.

A retrieval-based REPL demonstrating the WM+AN architecture in conversation.
User messages are tokenized and matched against WM knowledge. The system
retrieves full-sentence responses from REPLY-delimited teaching sequences.

This is NOT generative chat — it retrieves responses from the WM's stored
conversational knowledge, demonstrating the architecture's ability to find
and present relevant information interactively.

Usage:
    python3 chat.py
    python3 chat.py --train 1000
"""

import argparse
import json
import random
import sys
import os
import torch
import torch.nn.functional as F
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import TransformerActionNetwork
from src.data_generators import starter_library
from src.data_generators.facts_generator import facts_starter_library
from src.data_generators.text_generator import text_starter_library
from src.data_generators.conversation_generator import conversation_starter_library
from src.environments.topic_continuation import topic_continuation_starter_library
from src.environments.text_generation import text_generation_starter_library
from src.environments.facts_qa import FactsQAEnv


def train_an(wm, train_episodes=500):
    """Train the AN on facts QA (retrieval task)."""
    env = FactsQAEnv(difficulty=2)
    input_size = wm.compact_output_size(num_options=5)
    splits = wm.compact_component_splits()
    an = TransformerActionNetwork(
        input_size=input_size, num_actions=5,
        hidden_size=64, num_layers=2, num_heads=4,
        component_splits=splits)
    optimizer = torch.optim.Adam(an.parameters(), lr=3e-4)

    batch_size = 5
    updates = train_episodes // batch_size

    for update_i in range(updates):
        all_states, all_actions, all_log_probs = [], [], []
        all_advantages, all_returns = [], []

        for _ in range(batch_size):
            obs = env.reset()
            wm.reset_memory()
            states, actions, log_probs_old, values, rewards = [], [], [], [], []
            done = False

            while not done:
                tokens = env.get_problem_tokens()
                wm.observe_tokens(tokens, read_only=True)
                option_tokens = env.get_option_tokens()
                context = env.get_context_tokens()
                state = wm.get_compact_state_tensor(
                    option_tokens, context_tokens=context)

                with torch.no_grad():
                    logits, value = an(state)
                    probs = F.softmax(logits, dim=-1)
                    dist = torch.distributions.Categorical(probs)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)

                states.append(state.clone())
                actions.append(action.item())
                log_probs_old.append(log_prob.item())
                values.append(value.item())
                obs, reward, done, info = env.step(action.item())
                rewards.append(reward)

            advantages, returns = [], []
            gae, next_val = 0.0, 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + 0.99 * next_val - values[t]
                gae = delta + 0.99 * 0.95 * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[t])
                next_val = values[t]

            all_states.extend(states)
            all_actions.extend(actions)
            all_log_probs.extend(log_probs_old)
            all_advantages.extend(advantages)
            all_returns.extend(returns)

        if not all_states:
            continue

        states_t = torch.stack(all_states)
        actions_t = torch.tensor(all_actions, dtype=torch.long)
        old_lp_t = torch.tensor(all_log_probs)
        adv_t = torch.tensor(all_advantages)
        ret_t = torch.tensor(all_returns)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        for _ in range(4):
            logits, vals = an(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()
            ratio = torch.exp(new_lp - old_lp_t)
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            loss = (-torch.min(s1, s2).mean()
                    + 0.5 * F.smooth_l1_loss(vals, ret_t)
                    - 0.05 * entropy)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(an.parameters(), 0.5)
            optimizer.step()

        if (update_i + 1) % 20 == 0:
            pct = (update_i + 1) / updates * 100
            print(f"\r  Training: {pct:.0f}%", end="", flush=True)

    print(f"\r  Training: done ({train_episodes} episodes)")
    return an


def find_reply_sequences(wm, query_tokens: list[str]) -> list[list[str]]:
    """Find REPLY-delimited sequences matching the query.

    Returns response portions (tokens after REPLY) from sequences that
    share the most tokens with the query.
    """
    reply_id = wm.vocab.get("REPLY")
    if reply_id is None:
        return []

    query_ids = [wm.vocab[t] for t in query_tokens if t in wm.vocab]
    if not query_ids:
        return []

    # Find sequences containing REPLY
    reply_seqs: set[int] = set()
    for (tid, pos), seq_set in wm._token_pos_sequences.items():
        if tid == reply_id:
            reply_seqs |= seq_set

    if not reply_seqs:
        return []

    # Filter out noise tokens from query — only count content words
    noise_ids = set()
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
    for nw in noise_words:
        nid = wm.vocab.get(nw)
        if nid is not None:
            noise_ids.add(nid)

    content_ids = [qid for qid in query_ids if qid not in noise_ids]

    # If no content tokens are in the WM vocab, can't match meaningfully
    if not content_ids:
        return []

    # Score each REPLY sequence by how many query tokens it contains
    seq_scores: Counter = Counter()
    # Weight content tokens higher than noise tokens
    for qid in query_ids:
        weight = 3 if qid in content_ids else 1
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if tid == qid:
                matching = seq_set & reply_seqs
                for sid in matching:
                    seq_scores[sid] += weight

    if not seq_scores:
        return []

    # Require minimum content token match — reject weak matches
    # that only overlap on noise words like "what", "is", "the"
    best_score = seq_scores.most_common(1)[0][1]
    # Need at least 1 content token match (score=3) per content word
    min_score = max(3, len(content_ids) * 3) if content_ids else 3
    if best_score < min_score:
        return []

    # For the top-scoring sequences, extract the response portion
    id_to_token = {v: k for k, v in wm.vocab.items()}
    responses = []

    for seq_id, score in seq_scores.most_common(5):
        # Reconstruct the sequence by finding all (token, position) entries
        seq_tokens: list[tuple[int, int]] = []  # (position, token_id)
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if seq_id in seq_set:
                seq_tokens.append((pos, tid))

        seq_tokens.sort()
        full_seq = [id_to_token.get(tid, "") for _, tid in seq_tokens]

        # Split at REPLY
        if "REPLY" in full_seq:
            reply_idx = full_seq.index("REPLY")
            response = full_seq[reply_idx + 1:]
            if response:
                responses.append(response)

    return responses


def find_relevant_tokens(wm, query_tokens: list[str], n: int = 10) -> list[tuple[str, float]]:
    """Find tokens most relevant to the query using WM triangulation."""
    noise_words = {"?", ".", ",", "!", ":", ";", "the", "a", "an", "is", "are",
                   "of", "to", "in", "and", "or", "has", "was", "be", "REPLY",
                   "what", "who", "where", "which", "how", "does", "do",
                   "can", "you", "me", "it", "that", "this", "my", "your",
                   "tell", "about", "explain", "describe", "give", "show",
                   "please", "could", "would", "should", "have", "had",
                   "been", "being", "were", "will", "shall", "may",
                   "might", "must", "need", "want", "like", "know", "think",
                   "say", "said", "get", "got", "make", "made", "go", "went",
                   "for", "with", "from", "by", "at", "on", "up", "out",
                   "not", "no", "yes", "so", "but", "if", "then", "than",
                   "just", "also", "very", "much", "more", "most", "some",
                   "any", "all", "each", "every", "both", "few", "many"}

    # Only search from content tokens (not noise)
    content_ids = [wm.vocab[t] for t in query_tokens
                   if t in wm.vocab and t not in noise_words]
    if not content_ids:
        return []

    all_query_ids = set(wm.vocab[t] for t in query_tokens if t in wm.vocab)

    candidate_counts: Counter = Counter()
    for qid in content_ids:
        for (tid, pos), seq_set in wm._token_pos_sequences.items():
            if tid == qid:
                for (other_tid, other_pos), other_seqs in wm._token_pos_sequences.items():
                    if other_tid not in all_query_ids:
                        shared = seq_set & other_seqs
                        if shared:
                            candidate_counts[other_tid] += len(shared)

    if not candidate_counts:
        return []

    id_to_token = {v: k for k, v in wm.vocab.items()}
    results = []
    for tid, count in candidate_counts.most_common(n * 3):
        token = id_to_token.get(tid, "")
        if token and token not in query_tokens and token not in noise_words:
            results.append((token, float(count)))

    return results[:n]


def respond(wm, an, query_tokens: list[str]) -> str:
    """Generate a response to the user query.

    Strategy:
    1. Try REPLY-delimited sequences first (full-sentence responses)
    2. Fall back to single-token retrieval if no REPLY matches
    """
    wm.reset_memory()
    wm.observe_tokens(query_tokens, read_only=True)

    # Strategy 1: Find REPLY-delimited response sequences
    reply_responses = find_reply_sequences(wm, query_tokens)

    if reply_responses:
        # Build candidates from the top reply sequences
        candidates = []
        for resp_tokens in reply_responses[:4]:
            candidates.append(" ".join(resp_tokens))
        candidates.append("I'm not sure about that.")

        while len(candidates) < 5:
            candidates.append("I'm not sure about that.")

        # Use AN to pick the best candidate
        option_tokens = [c.split() for c in candidates]
        if an is not None:
            state = wm.get_compact_state_tensor(
                option_tokens, context_tokens=query_tokens)
            with torch.no_grad():
                logits, _ = an(state)
                action = logits.argmax().item()
            return candidates[action]
        else:
            return candidates[0]

    # Strategy 2: Fall back to single-token retrieval
    relevant = find_relevant_tokens(wm, query_tokens, n=10)
    if not relevant:
        return "I don't have information about that."

    # Only use token fallback if the top result has strong signal
    top_token, top_score = relevant[0]
    if top_score < 5:
        return "I don't have information about that."

    return top_token


def tokenize(text: str) -> list[str]:
    """Simple whitespace tokenizer with basic normalization."""
    tokens = text.strip().split()
    result = []
    for t in tokens:
        clean = t.strip(".,!?;:'\"")
        if not clean:
            continue
        # Strip common plural 's' suffix for WM matching
        # (mammals→mammal, elements→element, etc.)
        if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
            result.append(clean[:-1])
        else:
            result.append(clean)
    return result


def main():
    parser = argparse.ArgumentParser(description="Labyrinth Chat")
    parser.add_argument("--train", type=int, default=500,
                        help="Training episodes for AN")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--collect", type=str, default=None,
                        help="Save conversation data to JSON file for training")
    parser.add_argument("--load", type=str, nargs="*", default=[],
                        help="Load conversation data JSON files as extra teaching")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 55)
    print("  LABYRINTH CHAT (retrieval prototype)")
    print("=" * 55)

    # Build WM
    print("\n  Loading knowledge...")
    math_data = list(starter_library("standard"))
    facts_data = list(facts_starter_library("standard"))
    text_data = list(text_starter_library("standard"))
    conv_data = list(conversation_starter_library("standard"))
    topic_data = list(topic_continuation_starter_library("standard"))
    gen_data = list(text_generation_starter_library("comprehensive"))
    # Load any previously collected conversation data
    loaded_conv = []
    for load_path in args.load:
        if os.path.exists(load_path):
            with open(load_path) as f:
                data = json.load(f)
            seqs = data.get("sequences", [])
            loaded_conv.extend(seqs)
            print(f"  Loaded {len(seqs)} sequences from {load_path}")

    all_data = math_data + facts_data + text_data + conv_data + topic_data + gen_data + loaded_conv
    random.shuffle(all_data)

    wm = TokenGraphWorldModel(node_dim=32, max_window_nodes=64)
    wm.pre_teach(all_data, verbose=False)
    diag = wm.get_diagnostics()
    print(f"  WM: {diag['total_nodes']} nodes, {diag['total_edges']} edges")
    print(f"  Conversation sequences: {len(conv_data)}")

    # Train AN
    print(f"\n  Training AN ({args.train} episodes)...")
    an = train_an(wm, args.train)

    # Data collection mode
    collected: list[dict] = []
    if args.collect:
        print(f"\n  DATA COLLECTION MODE — saving to {args.collect}")
        print(f"  Commands: /correct <response>  — save corrected response")
        print(f"            /good               — mark last response as good")
        print(f"            /skip               — discard last exchange")

    print(f"\n  Ready. Type a message or 'quit' to exit.")
    print(f"  Try: 'what capital France', 'tell about Japan', 'cat is_a'")
    print("=" * 55)

    history: list[list[str]] = []
    last_query: list[str] = []
    last_response: str = ""

    while True:
        try:
            user_input = input("\n  you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("  Goodbye.")
            break
        if user_input == "/wm":
            d = wm.get_diagnostics()
            print(f"  WM: {d['total_nodes']} nodes, {d['total_edges']} edges")
            continue
        if user_input == "/history":
            for i, h in enumerate(history[-5:]):
                print(f"  [{i}] {' '.join(h)}")
            continue
        if args.collect and user_input == "/good" and last_query:
            resp_tokens = tokenize(last_response)
            seq = last_query + ["REPLY"] + resp_tokens
            collected.append({"query": last_query, "response": resp_tokens,
                              "sequence": seq, "source": "approved"})
            print(f"  [saved] {' '.join(seq)}")
            last_query = []
            continue
        if args.collect and user_input.startswith("/correct ") and last_query:
            corrected = tokenize(user_input[9:])
            seq = last_query + ["REPLY"] + corrected
            collected.append({"query": last_query, "response": corrected,
                              "sequence": seq, "source": "corrected"})
            print(f"  [saved] {' '.join(seq)}")
            # Also teach the WM immediately
            wm.observe_sequence(seq)
            last_query = []
            continue
        if args.collect and user_input == "/skip":
            last_query = []
            print(f"  [skipped]")
            continue

        tokens = tokenize(user_input)
        response = respond(wm, an, tokens)

        print(f"  bot> {response}")

        # Track for data collection
        last_query = tokens
        last_response = response

        # Track history
        history.append(tokens)
        response_tokens = tokenize(response)
        if response_tokens:
            history.append(response_tokens)
            # Write the exchange back to WM for multi-turn context
            wm.observe_sequence(tokens + ["REPLY"] + response_tokens)

    # Save collected data
    if args.collect and collected:
        save_data = {
            "timestamp": datetime.now().isoformat(),
            "exchanges": collected,
            "sequences": [item["sequence"] for item in collected],
        }
        with open(args.collect, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"\n  Saved {len(collected)} exchanges to {args.collect}")


if __name__ == "__main__":
    main()
